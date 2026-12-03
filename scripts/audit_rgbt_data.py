"""Piloto reproducible de auditoría RGB–T. Los derivados requieren evidencia independiente."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts.harmonization_inference import CACHE, MODELS, ONNX_MODELS, detect_onnx
from scripts.harmonize_datasets import TEMPLATE, add_to_review, dump
from scripts.review_harmonized import confirmed_boxes, load_review, partial_supervision, serialize_yolo
from src.harmonization_sources import (
    PROTOCOL, REFERENCE, TRAIN_VIDEOS, area, bbox, clipped, image_signature, iou, original_rgb_boxes, reference_sources,
)
from src.harmonization_temporal import frame_compatible, read_frame, timeline, trace, tracks_for_interval
from src.rgbt_data_audit import candidates, compare_boxes, estimate, gate_registration, time_alignment
from src.transfer_data import DATA_ROOT, PROJECT_DIR, digest, json_digest


AUTO = PROJECT_DIR/'artifacts/harmonization_auto_v2/pilot.json'
CONFIG = REFERENCE/'C.yaml'


def read(path):
    return json.loads(path.read_text())


def gray(path):
    image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def stratify(rows,count):
    indices=np.rint(np.linspace(0,len(rows)-1,min(count,len(rows)))).astype(int)
    return [rows[i] for i in indices]


def project_box(box,matrix,shape):
    h,w=shape
    a,b,c,d=box
    pts=np.float32([[a*w,b*h],[c*w,b*h],[c*w,d*h],[a*w,d*h]])
    corners=cv2.transform(pts[None],np.asarray(matrix,dtype=np.float64))[0]
    return clipped(np.concatenate((corners.min(0),corners.max(0)))/[w,h,w,h])


def panel(rgb,ir,registration,path):
    corrected=cv2.warpAffine(ir,np.asarray(registration['matrix_ir_to_rgb']),rgb.shape[::-1])
    def combined(thermal):
        return np.dstack((thermal,rgb,thermal))
    tiles=[combined(ir),combined(corrected)]
    for tile,title in zip(tiles,('Original RGB+T','Candidato validado' if registration['approved'] else 'Candidato de auditoria')):
        cv2.putText(tile,title,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.62,(250,250,250),2,cv2.LINE_AA)
    cv2.imwrite(str(path),cv2.resize(np.hstack(tiles),(800,300)))


def originals(item):
    return [{**b,'xyxy':clipped(bbox(b))} for boxes in item['originals'].values()
            for b in boxes if b['id'] in item['primary_ids']]


def authorized_offset(authority,sequence):
    record=authority.get('temporal',{}).get(sequence,{})
    observations=record.get('independent_landmarks_seconds',[])
    if not record.get('reviewer','').strip() or len(observations)<3:
        return False
    pts=np.asarray(observations,dtype=float)
    # La fase B/D corrige registro espacial del par existente. Un desfase real exige reconstruir el pareo primero.
    return bool(pts.shape[1:]==(2,) and np.isfinite(pts).all() and np.ptp(pts[:,0])>=5
                and np.max(np.abs(pts[:,1]-pts[:,0]))<=.05)


def audit_one(item, authority, detections):
    start=perf_counter()
    rgb,thermal=(gray(item['paths'][key]) for key in ('rgb','thermal'))
    result=estimate(rgb,thermal)
    seq=item['sequence'] if item['dataset']=='rgbt3m' else item['dataset']+'/'+str(item['sequence'])
    approved,reason=gate_registration(result,authorized_offset(authority,seq),
                                      authority.get('spatial',{}).get(item['id']),rgb.shape)
    result.update(approved=approved,reason=reason)
    dn=None
    if item['dataset']=='ignite':
        with Image.open(item['paths']['tiff']) as source:
            dn=np.asarray(source)
        if dn.shape!=thermal.shape or dn.dtype.kind!='u' or dn.dtype.itemsize!=2:
            raise ValueError(f'TIFF incompatible: {item["id"]}')
    regions=candidates(thermal,item['dataset'],dn)
    if approved:
        for box in regions:
            projected=project_box(box['xyxy'],result['matrix_ir_to_rgb'],rgb.shape)
            if area(projected)>0:
                box['projected_xyxy']=projected
    metrics=compare_boxes(regions,originals(item),detections)
    shortlist=sorted(regions,key=lambda box:(bool(box['rgb_detector_evidence']),
                     box['method']=='ignite_80c',box['geometry']['low_iou'],box['pixels']),reverse=True)[:6]
    shortlist_ids={box['id'] for box in shortlist}
    for box in regions:
        box['audit_priority']=box['id'] in shortlist_ids
    metrics['shortlist']=len(shortlist)
    priority=(metrics['rgb_evidence_regions']*2 + min(8,metrics['possible_uncovered_thermal_regions'])*.3 +
              min(6,metrics['possible_displacement_or_size_disagreement']) + len(metrics['duplicates'])*2 +
              min(12,result['max_method_translation_disagreement_preview_px'])*.3)
    return {'id':item['id'],'dataset':item['dataset'],'sequence':item['sequence'],'frame':item['frame'],
            'registration':result,'annotations':metrics,'thermal_proposals':regions,'rank':round(priority,3),
            'comparison_geometry':'anchor_validated' if approved else 'nominal_grid_only',
            'external_rgb_detections':detections,'wall_seconds':round(perf_counter()-start,5)}


def representative(rows,count):
    ordered=sorted(rows,key=lambda row:row['frame'])
    # Cobertura temporal y, dentro de cada bloque, primero los desacuerdos.
    bins=np.array_split(np.arange(len(ordered)),min(len(ordered),count))
    return [max((ordered[int(i)] for i in block),key=lambda row:row['rank']) for block in bins]


def neighbor_timeline(source_rows):
    groups=defaultdict(dict)
    for row in source_rows:
        groups[row.sequence][row.frame]=row
    return groups


def proxy_temporal(rows, selected, limit=2):
    index=neighbor_timeline(rows)
    results=[]
    for seq,by_frame in index.items():
        starts=[a['frame'] for a in selected if a['sequence']==seq]
        taken=0
        for start in starts:
            step=next((s for s in (2,1,3) if all(n in by_frame for n in range(start,start+s+1))),None)
            if step is None:
                continue
            first,last=(by_frame[n] for n in (start,start+step))
            if not original_rgb_boxes(first) or not original_rgb_boxes(last):
                continue
            frames=[read_frame(by_frame[n].rgb) for n in range(start,start+step+1)]
            reasons=[why for a,b in zip(frames,frames[1:]) for ok,why in [frame_compatible(a,b)] if not ok]
            result={'sequence':seq,'start':start,'end':start+step,'evidence':'original_annotations_proxy',
                    'tracks':[],'status':'interrupted_scene' if reasons else 'evaluated','stops':reasons}
            if not reasons:
                endpoint=lambda row:{'suggested':[{**b,'xyxy':clipped(bbox(b))} for b in original_rgb_boxes(row)]}
                tracks,errors,events=tracks_for_interval(endpoint(first),endpoint(last),frames)
                result.update(tracks=tracks,errors=errors,**events)
                result['topology']=lk_topology(endpoint(first)['suggested'],endpoint(last)['suggested'],frames)
            results.append(result)
            taken+=1
            if taken>=limit:
                break
    return results


def topology(predicted, destination, minimum=.30):
    links=np.array([[x['class']==y['class'] and iou(x['xyxy'],y['xyxy'])>=minimum
                     for y in destination] for x in predicted],dtype=int).reshape(len(predicted),len(destination))
    return {'possible_divisions':int((links.sum(1)>1).sum()),'possible_unions':int((links.sum(0)>1).sum()),
            'destination_without_match':int((links.sum(0)==0).sum()),'source_without_match':int((links.sum(1)==0).sum())}


def lk_topology(initial,destination,frames):
    arrived=[]
    for box in initial:
        path,stop=trace(box['xyxy'],frames)
        if stop is None:
            arrived.append({**box,'xyxy':path[-1]})
    return {**topology(arrived,destination),'lost_before_comparison':len(initial)-len(arrived)}


def pilot(args):
    start=perf_counter()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True)
    for name in ('media','visuals'):
        (args.output/name).mkdir()
    authority=read(args.anchors) if args.anchors else {}
    files={name.name.lower():name for name in (DATA_ROOT/'videos').iterdir() if name.is_file()}
    sync={}
    for video in TRAIN_VIDEOS:
        keyword=f'video{video}'
        started=perf_counter()
        sync[keyword]=time_alignment(files[keyword+'_rgb.mp4'],files[keyword+'_t.mp4'])
        sync[keyword]['reviewed_zero_lag']=authorized_offset(authority,keyword)
        sync[keyword]['wall_seconds']=round(perf_counter()-started,3)
        print(keyword,sync[keyword]['status'],flush=True)
    dump(args.output/'sync.json',sync)
    sources=reference_sources()
    by_sequence=defaultdict(list)
    for row in sources:
        by_sequence[row.sequence].append(row)
    pool=[row for rows in by_sequence.values() for row in stratify(rows,args.per_video+args.reserve)]
    rgb_items=[add_to_review(row,image_signature(cv2.imread(str(row.rgb))),args.output,{}) for row in pool]
    aux,legacy=load_review(args.aux)
    groups=defaultdict(list)
    for item in aux.values():
        if item['dataset']=='ignite' or (item['dataset']=='flame2_dt' and item['source_split']=='train'):
            groups[item['dataset'],item['sequence']].append(item)
    aux_items=[item for rows in groups.values() for item in stratify(sorted(rows,key=lambda item:item['frame']),args.per_aux_sequence)]
    for item in aux_items:
        for key,name in item['viewer'].items():
            (args.output/name).symlink_to(Path(item['paths'][key]).resolve(strict=True))
    detect_start=perf_counter()
    external=defaultdict(list)
    cache=read(CACHE)
    parent=read(args.aux).get('parent_pilot_fingerprint',legacy['pilot_fingerprint'])
    if cache['pilot_fingerprint']==parent:
        for method in cache['detections'].values():
            for item in aux_items:
                external[item['id']].extend(method.get(item['id'],[]))
    model_stats={}
    if args.rgb_detector:
        predictions,model_stats=detect_onnx(rgb_items,ONNX_MODELS['r3e6'],'r3e6',MODELS)
        external.update(predictions)
    detector_seconds=perf_counter()-detect_start
    records={}
    for item in [*rgb_items,*aux_items]:
        reports=records.setdefault((item['dataset'],item['sequence']),[])
        reports.append(audit_one(item,authority,external[item['id']]))
    picked=[row for (domain,_),rows in records.items()
            for row in (representative(rows,args.per_video) if domain=='rgbt3m' else rows)]
    picked_id={row['id']:row for row in picked}
    review_items=[item for item in [*rgb_items,*aux_items] if item['id'] in picked_id]
    for item in review_items:
        row=picked_id[item['id']]
        item['audit']={k:v for k,v in row.items() if k!='thermal_proposals'}
        item['proposals']=[*item['proposals'],
                           *[{**box,'status':'ambigua','sources':[],'confidence':None} for box in row['thermal_proposals']]]
        flags=['registration_disagreement'] if not row['registration']['approved'] else []
        if row['annotations']['possible_uncovered_thermal_regions']:
            flags.append('uncovered_thermal')
        priority=round(row['rank']*10)
        item['auto_review']={'priority':priority,'flags':flags,'confidence':'baja_confianza',
                             'first_pass':bool(flags)}
        item['temporal_groups']=[]
        item['previous']=item['next']=None
    review_groups=defaultdict(list)
    for item in review_items:
        review_groups[item['dataset'],item['sequence']].append(item)
    for items in review_groups.values():
        ordered=sorted(items,key=lambda i:i['frame'])
        for left,right in zip(ordered,ordered[1:]):
            left['next'],right['previous']=right['id'],left['id']
    content={'protocol':PROTOCOL,'kind':'rgbt_data_audit','items':review_items,'groups':[],
             'risk_labels':{'registration_disagreement':'Registro sin validar','uncovered_thermal':'Región térmica por revisar'}}
    dump(args.output/'pilot.json',{**content,'fingerprint':json_digest(content)})
    (args.output/'review.html').write_bytes(TEMPLATE.read_bytes())
    tempo_start=perf_counter()
    temporal=proxy_temporal(sources,[r for r in picked if r['dataset']=='rgbt3m'])
    dump(args.output/'temporal_proxy.json',temporal)
    details={}
    for (domain,seq),rows in records.items():
        accepted=sum(row['registration']['approved'] for row in rows)
        p=np.array([row['registration']['parameters_preview'] for row in rows])
        spread=np.percentile(p,90,axis=0)-np.percentile(p,10,axis=0)
        varying=bool((spread > [3,3,2,.035]).any())
        details[f'{domain}/{seq}']={'pairs_audited':len(rows),'selected':sum(row['id'] in picked_id for row in rows),
            'approved':accepted,'candidate_p90_minus_p10_dx_dy_angle_scale':spread.tolist(),
            'stability':'variable_or_ambiguous' if varying else 'candidate_stable_requires_confirmation',
            'thermal_counts':dict(sum((Counter({k:v for k,v in row['annotations'].items() if isinstance(v,int)})
                                      for row in rows),Counter()))}
        interesting=max(rows,key=lambda r:r['rank'])
        item=next(i for i in [*rgb_items,*aux_items] if i['id']==interesting['id'])
        panel(gray(item['paths']['rgb']),gray(item['paths']['thermal']),interesting['registration'],
              args.output/'visuals'/f'{domain}_{seq}.jpg')
    dump(args.output/'audit.json',{row['id']:row for rows in records.values() for row in rows})
    with (args.output/'queue.csv').open('x',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['id','dataset','sequence','frame','priority','registration_approved'])
        writer.writerows((r['id'],r['dataset'],r['sequence'],r['frame'],r['rank'],r['registration']['approved'])
                         for r in sorted(picked,key=lambda r:-r['rank']))
    tracks=[track for row in temporal for track in row['tracks']]
    stats={'sequences':details,'pairs_audited':sum(map(len,records.values())),'review_queue':len(picked),
           'approved':sum(s['approved'] for s in details.values()),
           'timing_seconds':{'total':round(perf_counter()-start,2),'rgb_detectors':round(detector_seconds,2),
                             'spatial_and_annotation_per_pair_median':median(r['wall_seconds'] for rs in records.values() for r in rs),
                             'temporal_and_reporting':round(perf_counter()-tempo_start,2)},
           'rgb_model':model_stats,'external_rgb_images':len(external),
           'temporal_proxy':{'intervals':len(temporal),'tracks':len(tracks),
                             'rejected_or_unconfirmed':sum(not row['tracks'] for row in temporal),
                             'roundtrip_iou_median':median(t['roundtrip_iou'] for t in tracks) if tracks else None,
                             'destination_iou_median':median(t['destination_iou'] for t in tracks) if tracks else None}}
    dump(args.output/'summary.json',stats)
    print(json.dumps({k:v for k,v in stats.items() if k!='sequences'},ensure_ascii=False),flush=True)


def tracked_frames(left,right,raw_offset,output):
    gap=right['frame']-left['frame']
    if not 1<=gap<=8:
        raise ValueError('El intervalo debe tener entre 1 y 8 saltos')
    if raw_offset is not None:
        if left['dataset']!='rgbt3m':
            raise ValueError('El índice MP4 solo se usa con RGBT-3M')
        source=DATA_ROOT/'videos'/f'{left["sequence"]}_RGB.MP4'
        cap=cv2.VideoCapture(str(source))
        cap.set(cv2.CAP_PROP_POS_FRAMES,left['frame']+raw_offset)
        paths=[]
        try:
            for offset in range(gap+1):
                ok,frame=cap.read()
                if not ok:
                    raise ValueError('Intervalo MP4 incompleto')
                frame=cv2.resize(frame,(left['width'],left['height']),interpolation=cv2.INTER_AREA)
                path=output/'raw_rgb'/f'{offset:04}.png'
                path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(path),frame)
                paths.append(path)
        finally:
            cap.release()
        for packed,raw in ((left,paths[0]),(right,paths[-1])):
            a,b=read_frame(packed['paths']['rgb']),read_frame(raw)
            similarity=float(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0])
            if similarity<.95:
                raise ValueError(f'El fotograma MP4 no corresponde al extremo {packed["id"]}: {similarity:.3f}')
        return paths,'original_rgb_mp4_verified_at_endpoints'
    if left['dataset']=='rgbt3m':
        by_frame=neighbor_timeline(reference_sources())[left['sequence']]
        return [by_frame[n].rgb for n in range(left['frame'],right['frame']+1)],'paired_rgb_frames'
    raw=timeline()[left['dataset'],left['sequence']]
    paths=[raw[n].path for n in range(left['frame'],right['frame']+1)]
    if left['dataset']=='flame2_dt' and any(path.parent.name!='train' for path in paths):
        raise ValueError('El intervalo cruza la validación original de FLAME2-DT')
    return paths,'source_rgb_frames'


def sam2_track(paths, boxes, checkpoint, device):
    import tempfile
    import torch
    from scripts.harmonization_inference import Resources
    from sam2.build_sam import build_sam2_video_predictor

    with tempfile.TemporaryDirectory() as temp, Resources(device) as measure, torch.inference_mode():
        # Tiny, clips breves, estado y fotogramas en CPU para una GPU de 4 GB.
        device_name='cpu' if device=='cpu' else f'cuda:{device}'
        predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',str(checkpoint),
                                             device=device_name,apply_postprocessing=False)
        for index,path in enumerate(paths):
            image=cv2.imread(str(path))
            if image is None or not cv2.imwrite(str(Path(temp)/f'{index:04}.jpg'),image):
                raise OSError(path)
        h,w=image.shape[:2]
        state=predictor.init_state(video_path=temp,offload_video_to_cpu=True,offload_state_to_cpu=True)
        results={k:[] for k in range(len(boxes))}
        for index,box in enumerate(boxes):
            predictor.add_new_points_or_box(state,frame_idx=0,obj_id=index,
                                           box=np.array(box['xyxy'],dtype=np.float32)*[w,h,w,h])
        for number,ids,masks in predictor.propagate_in_video(state,max_frame_num_to_track=len(paths)-1):
            for obj,mask in zip(ids,masks,strict=True):
                yy,xx=np.where((mask.squeeze(0)>0).cpu().numpy())
                results[obj].append({'frame':number,'xyxy':[xx.min()/w,yy.min()/h,(xx.max()+1)/w,(yy.max()+1)/h]
                                     if len(xx) else None})
        predictor.reset_state(state)
        del state,predictor
        return results,measure.stats()


def track(args):
    from scripts.automate_harmonization import track_groups
    items,review=load_review(args.pilot,args.review)
    data=[items[x] for x in (args.left,args.right)]
    left,right=data
    if (left['dataset']!=right['dataset'] or left['sequence']!=right['sequence'] or
        left['dataset'] not in ('rgbt3m','flame2_dt','ignite') or
        (left['dataset']=='rgbt3m' and left['sequence'] not in {f'video{v}' for v in TRAIN_VIDEOS})):
        raise ValueError('Los dos extremos deben pertenecer a la misma secuencia de desarrollo')
    for item in data:
        entry=review['edits'].get(item['id'],{})
        if entry.get('decision')!='verified':
            raise ValueError('Los dos extremos necesitan anotaciones humanas verificadas')
        confirmed=confirmed_boxes(entry)
        if not confirmed:
            raise ValueError('Los dos extremos necesitan al menos una caja confirmada')
        item['suggested']=[{**b,'id':f'verified-seed:{j}', 'status':'requiere_revision','confidence':None,
                            'method':'human_endpoint','drawn_on':'rgb','sources':[]}
                           for j,b in enumerate(confirmed,1)]
        item['proposals'].extend(item['suggested'])
        item['auto_review']={'flags':[],'priority':0,'confidence':'baja_confianza','first_pass':True}
        item['temporal_groups']=[]
    args.output.mkdir(parents=True)
    (args.output/'media').mkdir()
    for item in data:
        for name in item['viewer'].values():
            (args.output/name).symlink_to((args.pilot.parent/name).resolve(strict=True))
    paths,geometry=tracked_frames(left,right,args.raw_offset,args.output)
    frames=[read_frame(p) for p in paths]
    t=perf_counter()
    stops=[why for a,b in zip(frames,frames[1:]) for ok,why in [frame_compatible(a,b)] if not ok]
    tracks,errors,events=tracks_for_interval(left,right,frames) if not stops else ([],{}, {})
    result={'left':left['id'],'right':right['id'],'id':'track_verified','tracks':tracks,'errors':errors,
            'distance':right['frame']-left['frame'],'context':list(map(str,paths)),
            'status':'interrupted_scene' if stops else 'tracked' if tracks else 'no_corroborated_track',
            'scene_stops':stops,'source':geometry,'lk_seconds':round(perf_counter()-t,4),**events}
    if not stops:
        result['lk_topology']=lk_topology(left['suggested'],right['suggested'],frames)
    if args.sam2 and not stops:
        found,times=sam2_track(paths,left['suggested'],args.sam2,args.device)
        end=[]
        for key,cells in found.items():
            if cells and cells[-1]['frame']==len(paths)-1 and cells[-1]['xyxy']:
                end.append({'class':left['suggested'][key]['class'],'xyxy':cells[-1]['xyxy']})
        result['sam2']={'masks_to_boxes':found,'cost':times,
                        'destination_iou_best':[max((iou(a['xyxy'],b['xyxy']) for b in right['suggested']
                                                     if a['class']==b['class']),default=0.) for a in end],
                        'topology_candidates':topology(end,right['suggested'])}
    groups=track_groups(args.output,data,[result])
    packet={'protocol':PROTOCOL,'kind':'reviewed_endpoints_track_packet','items':data,'groups':groups,
            'risk_labels':{'temporal_inconsistent':'Inconsistencia temporal'}}
    dump(args.output/'pilot.json',{**packet,'fingerprint':json_digest(packet)})
    dump(args.output/'tracks.json',result)
    (args.output/'review.html').write_bytes(TEMPLATE.read_bytes())


def clip(args):
    """Preparar un extremo independiente cercano sin recorrer toda la secuencia."""
    items,review=load_review(args.pilot,args.review)
    anchor=deepcopy(items[args.left])
    entry=deepcopy(review['edits'].get(args.left,{}))
    if anchor['dataset']!='rgbt3m' or anchor['sequence'] not in {f'video{v}' for v in TRAIN_VIDEOS}:
        raise ValueError('La selección asistida de clips usa RGBT-3M de entrenamiento')
    if entry.get('decision')!='verified' or not confirmed_boxes(entry):
        raise ValueError('El extremo inicial requiere al menos una caja verificada')
    index=neighbor_timeline(reference_sources())[anchor['sequence']]
    numbers=range(anchor['frame']+1,anchor['frame']+args.horizon+1)
    if any(n not in index for n in numbers):
        raise ValueError('La ventana contiene huecos; prueba una ventana más corta u otro fotograma')
    args.output.mkdir(parents=True)
    (args.output/'media').mkdir()
    for name in anchor['viewer'].values():
        (args.output/name).symlink_to((args.pilot.parent/name).resolve(strict=True))
    trailing=[add_to_review(index[n],image_signature(cv2.imread(str(index[n].rgb))),args.output,{}) for n in numbers]
    frames=[anchor,*trailing]
    for i,frame in enumerate(frames):
        frame.update(temporal_groups=[],previous=frames[i-1]['id'] if i else None,
                     next=frames[i+1]['id'] if i+1<len(frames) else None)
    for box in entry['boxes']:
        box.pop('temporal_group',None)
    content={'protocol':PROTOCOL,'kind':'temporal_endpoint_review','items':frames,'groups':[]}
    fingerprint=json_digest(content)
    dump(args.output/'pilot.json',{**content,'fingerprint':fingerprint})
    dump(args.output/'reviews.seed.json',{'protocol':PROTOCOL,'pilot_fingerprint':fingerprint,
                                          'edits':{anchor['id']:entry},'reference':{}})
    (args.output/'review.html').write_bytes(TEMPLATE.read_bytes())
    print(f'Extremo independiente para revisar: {trailing[-1]["id"]}',flush=True)


def variants(args):
    from experiments.multidomain import source, write_view
    from src.partial_detection import validate_entry
    from src.transfer_data import parse_boxes

    _,cfg,rows=source(CONFIG)
    items,review=load_review(args.pilot,args.review)
    evidence=read(args.audit)
    corrected={}
    for sid,entry in review['edits'].items():
        if entry['decision'] not in ('verified','partial') or items[sid]['dataset']!='rgbt3m':
            continue
        item=items[sid]
        key=item['stem']
        row=rows.get(key)
        if row is None or row['split']!='train' or Path(row['rgb'])!=Path(item['paths']['rgb']):
            raise ValueError(f'Corrección fuera del entrenamiento o de la misma rejilla: {sid}')
        if any(digest(path)!=value for path,value in item['hashes'].items()):
            raise ValueError(f'Cambió un archivo de origen: {sid}')
        corrected[key]=entry
    registered={}
    for item in items.values():
        key=item['stem']
        row=rows.get(key)
        report=evidence.get(item['id'],{})
        if item['dataset']!='rgbt3m' or not report.get('registration',{}).get('approved'):
            continue
        if (row is None or row['split']!='train' or Path(row['ir'])!=Path(item['paths']['thermal']) or
            digest(row['ir'])!=item['hashes'][row['ir']]):
            raise ValueError(f'Registro fuera de entrenamiento o del archivo auditado: {item["id"]}')
        reg=report['registration']
        check=reg.get('independent_landmarks',{})
        if not (reg['reason']=='apta_en_este_fotograma' and check.get('points',0)>=4 and
                check.get('after_median_px',100)<=4 and check.get('after_max_px',100)<=10):
            raise ValueError(f'Registro sin validación independiente: {item["id"]}')
        if key in corrected and any(box.get('drawn_on')=='thermal' for box in confirmed_boxes(corrected[key])):
            raise ValueError(f'Verifica y dibuja las cajas de D en la rejilla RGB: {key}')
        registered[key]=reg['matrix_ir_to_rgb']
    summary={'A':'original','B':'registro corregido','C':'etiquetas corregidas','D':'ambos',
             'train':sum(r['split']=='train' for r in rows.values()),'validation_unchanged':sum(r['split']=='val' for r in rows.values()),
             'registerable':len(registered),'reviewed_label_corrections':len(corrected),'partial_loss_for_all_four':True}
    if args.plan:
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        return
    if not registered or not corrected:
        raise ValueError('Completa la validación del registro y al menos una revisión de etiquetas antes de crear A–D')
    args.output.mkdir(parents=True)
    labels=args.output/'label_derivatives'
    thermals=args.output/'thermal_derivatives'
    labels.mkdir()
    thermals.mkdir()
    # Conservar la validación histórica intacta y usar TXT originales en entrenamiento A/B.
    for row in rows.values():
        if row['split']=='train':
            row['label']=row['label_source']
    table={key:{'states':['exhaustive']*len(cfg['names']),'ignore':[]}
           for key,row in rows.items() if row['split']=='train'}
    provenance={}
    for key,entry in corrected.items():
        new=labels/f'{key}.txt'
        boxes=confirmed_boxes(entry)
        new.write_text(serialize_yolo(boxes))
        states=partial_supervision(entry)
        old_ids={int(record[0]) for _,record in parse_boxes(Path(rows[key]['label']),cfg['names'])}
        new_ids={int(line.split()[0]) for line in new.read_text().splitlines()}
        # Mismo soporte negativo en el diseño factorial, incluso si C añade o quita la última caja.
        unstable=old_ids^new_ids
        supervision={'states':[('unknown' if i in unstable and state in ('positive_only','absent') else state)
                               for i,state in enumerate(states['states'])],'ignore':states['ignore']}
        validate_entry(supervision,len(cfg['names']),old_ids)
        validate_entry(supervision,len(cfg['names']),new_ids)
        table[key]=supervision
        provenance.setdefault(key,{})['labels']={'before_sha256':digest(rows[key]['label']),'after_sha256':digest(new),
                                                  'reviewer':entry['reviewer']}
    for item in items.values():
        key=item['stem']
        if item['dataset']!='rgbt3m' or key not in table:
            continue
        entry=review['edits'].get(item['id'],{})
        if entry.get('decision')=='verified':
            continue
        resolved=set(entry.get('box_rejections',[])) | {source_id for box in entry.get('boxes',[])
                                                        if box['kind'] not in ('uncertain','indeterminate')
                                                        for source_id in box['sources']}
        report=evidence.get(item['id'],{})
        for proposal in report.get('thermal_proposals',[]):
            if not proposal.get('audit_priority') or proposal['id'] in resolved:
                continue
            if key in registered and proposal.get('projected_xyxy'):
                region={'xyxy':proposal['projected_xyxy'],'classes':[1]}
                if region not in table[key]['ignore']:
                    table[key]['ignore'].append(region)
            else:
                table[key]['states'][1]='unknown'
    for key,matrix in registered.items():
        src=gray(rows[key]['ir'])
        transformed=cv2.warpAffine(src,np.asarray(matrix,dtype=float),src.shape[::-1])
        target=thermals/f'{key}.png'
        if not cv2.imwrite(str(target),transformed):
            raise OSError(target)
        provenance.setdefault(key,{})['registration']={'matrix':matrix,'before_sha256':digest(rows[key]['ir']),
                                                       'after_sha256':digest(target)}
    import yaml
    for name in 'ABCD':
        selected={k:{**row} for k,row in rows.items()}
        for key in registered if name in 'BD' else ():
            selected[key]['ir']=str((thermals/f'{key}.png').resolve())
        for key in corrected if name in 'CD' else ():
            selected[key]['label']=str((labels/f'{key}.txt').resolve())
        dataset=write_view(args.output/name,cfg,selected)
        data=yaml.safe_load(dataset.read_text())
        data['partial_annotations']=True
        dataset.write_text(yaml.safe_dump(data))
    dump(args.output/'partial_supervision.json',table)
    dump(args.output/'factorial.json',{**summary,'provenance':provenance,'review_hash':digest(args.review),
                                      'audit_hash':digest(args.audit)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('pilot')
    run.add_argument('--output',type=Path,required=True)
    run.add_argument('--aux',type=Path,default=AUTO)
    run.add_argument('--anchors',type=Path)
    run.add_argument('--per-video',type=int,default=20)
    run.add_argument('--reserve',type=int,default=6)
    run.add_argument('--per-aux-sequence',type=int,default=4)
    run.add_argument('--rgb-detector',action='store_true')
    run.set_defaults(action=pilot)
    propagation=sub.add_parser('track')
    propagation.add_argument('--pilot',type=Path,required=True)
    propagation.add_argument('--review',type=Path,required=True)
    propagation.add_argument('--left',required=True)
    propagation.add_argument('--right',required=True)
    propagation.add_argument('--output',type=Path,required=True)
    propagation.add_argument('--raw-offset',type=int)
    propagation.add_argument('--sam2',type=Path)
    propagation.add_argument('--device',default='0')
    propagation.set_defaults(action=track)
    context=sub.add_parser('clip')
    context.add_argument('--pilot',type=Path,required=True)
    context.add_argument('--review',type=Path,required=True)
    context.add_argument('--left',required=True)
    context.add_argument('--horizon',type=int,choices=range(1,9),default=4)
    context.add_argument('--output',type=Path,required=True)
    context.set_defaults(action=clip)
    ablation=sub.add_parser('variants')
    ablation.add_argument('--pilot',type=Path,required=True)
    ablation.add_argument('--review',type=Path)
    ablation.add_argument('--audit',type=Path,required=True)
    ablation.add_argument('--output',type=Path,required=True)
    ablation.add_argument('--plan',action='store_true')
    ablation.set_defaults(action=variants)
    args=parser.parse_args()
    if args.command=='pilot' and min(args.per_video,args.per_aux_sequence)<1:
        parser.error('Los límites de muestra deben ser positivos')
    if args.command=='variants' and not args.plan and args.review is None:
        parser.error('Crear A–D requiere --review')
    args.action(args)


if __name__=='__main__':
    main()

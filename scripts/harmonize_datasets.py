"""Generar el piloto local de homogeneización sin editar ninguna fuente."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
import ultralytics
from ultralytics import YOLO

from scripts.prepare_ignite import thermal_normalizations, write_csv
from src.harmonization_sources import (
    AUXILIARY, DATA_ROOT, PROJECT_DIR, PROTOCOL, TRAIN_VIDEOS, area, bbox, choose, clipped,
    inventory, iou, original_rgb_boxes, overlap, sampling_group,
)
from src.transfer_data import digest, json_digest

TEMPLATE = Path(__file__).with_name('harmonization_review.html')
COLORS = {'fire':(65,112,249),'smoke':(239,213,91),'person':(127,215,123),'hot_region':(209,105,230)}


def dump(path, value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def persons(selected, weights, device):
    model = YOLO(weights)
    if model.names.get(0)!='person' or len(model.names)!=80:
        raise ValueError('Se requieren pesos locales YOLO de COCO para la propuesta de persona')
    found = {}
    for offset in range(0,len(selected),8):
        batch = selected[offset:offset+8]
        images = [cv2.imread(str(row.rgb),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for row in batch]
        if any(image is None for image in images):
            raise ValueError('Una imagen de la propuesta de personas no se puede leer')
        results = model.predict(source=images, classes=[0], conf=.12, iou=.55, max_det=100,
                                imgsz=640,batch=8,device=device,stream=True,verbose=False,save=False)
        for row,image,result in zip(batch,images,results,strict=True):
            if tuple(result.orig_shape)!=image.shape[:2]:
                raise ValueError(f'Referencia espacial incompatible: {row.sid}')
            found[row.sid] = [
                {'id':f'person:{i}', 'class':'person', 'xyxy':clipped(box), 'sources':[],
                 'confidence':round(float(conf),5), 'status':'alta_confianza' if conf>=.55 else 'requiere_revision',
                 'method':'yolo11n_coco_rgb'}
                for i,(box,conf) in enumerate(zip(result.boxes.xyxyn.tolist(),result.boxes.conf.tolist()),1)
            ]
        if len(found)%80==0:
            print(f'Propuestas de persona: {len(found)}/{len(selected)}',flush=True)
    return found


def source_proposals(row):
    proposals = []
    groups = []
    candidates = list(original_rgb_boxes(row)) + row.labels.get('ir',[]) + row.labels.get('thermal_candidates',[])
    for raw in candidates:
        xyxy = clipped(bbox(raw))
        thermal = raw['sensor'] in ('ir','mask80')
        if not area(xyxy):
            status = 'rechazada'
        elif thermal:
            status = 'ambigua'
        else:
            status = 'requiere_revision'
        proposal = {'id':'prop:'+raw['id'], 'class':'hot_region' if thermal else raw['class'],
                    'xyxy':xyxy, 'sources':[raw['id']], 'confidence':None, 'status':status,
                    'method':{'ir':'label_ir_in_shared_grid','mask80':'close5_min16'}.get(raw['sensor'],'original_rgb_or_registered')}
        if max(abs(a-b) for a,b in zip(xyxy,bbox(raw)))>1e-8:
            proposal['geometry_adjusted_for_display'] = True
        proposals.append(proposal)
    if row.dataset=='flame2_dt':
        for raw in row.labels['rgb']:
            a = clipped(bbox(raw))
            if raw['class']!='fire' or not area(a):
                continue
            hits=[]
            for thermal in row.labels['ir']:
                b = clipped(bbox(thermal))
                intersection,_=overlap(a,b)
                if area(b)>0 and intersection/min(area(a),area(b))>=.90:
                    hits.append(thermal['id'])
            if hits:
                groups.append({'rgb':raw['id'],'ir':hits,'note':'Coincidencia geométrica; comprobar frente y registro'})
    return proposals, groups


def add_to_review(row, signature, directory, auto):
    with Image.open(row.rgb) as rgb:
        width,height = rgb.size
        orientation = int(rgb.getexif().get(274,1))
    if not row.rgb.is_file():
        raise FileNotFoundError(row.rgb)
    paths = {'rgb':row.rgb,'thermal':row.thermal,'thermal_original':row.thermal_original}
    if row.dataset=='ignite':
        paths['tiff'] = Path(row.cues['tiff'])
        paths['mask'] = Path(row.cues['label_sources'][0])
        for name, expected in row.cues['expected_hashes'].items():
            if digest(name)!=expected:
                raise ValueError(f'Cambió un archivo de IGNITE: {name}')
        if row.thermal is None:
            with Image.open(paths['tiff']) as tiff:
                dn = np.asarray(tiff)
            if dn.dtype!=np.uint16 or dn.shape!=(height,width):
                raise ValueError(f'TIFF incompatible: {row.sid}')
            paths['thermal'] = directory/'converted_ignite'/f'{row.stem}.png'
            paths['thermal'].parent.mkdir(exist_ok=True)
            maps,_ = thermal_normalizations(dn,(dn>>8).astype(np.uint8),(0,1))
            if not cv2.imwrite(str(paths['thermal']),maps['fixed_10_190']):
                raise OSError(f'Error al exportar {row.sid}')
    if paths['thermal']:
        thermal = cv2.imread(str(paths['thermal']),cv2.IMREAD_UNCHANGED)
        if thermal is None or thermal.dtype!=np.uint8 or thermal.shape[:2]!=(height,width):
            raise ValueError(f'Cuarto canal incompatible: {row.sid}')
    viewer = {}
    for key,path in paths.items():
        if path is None or key=='tiff':
            continue
        link = directory/'media'/f'{row.sid}.{key}{path.suffix.lower()}'
        link.symlink_to(path.resolve(strict=True))
        viewer[key] = str(link.relative_to(directory))
    proposals, geometry_links = source_proposals(row)
    proposals.extend(auto.get(row.sid,[]))
    primary = original_rgb_boxes(row)
    sources = set(row.cues['label_sources'])
    sources.update(box['file'] for boxes in row.labels.values() for box in boxes)
    hashes = {str(p):digest(p) for p in sorted(set(paths.values())-{None})}
    hashes.update({path:digest(path) for path in sorted(sources)})
    return {'id':row.sid, 'stem':row.stem, 'dataset':row.dataset, 'sequence':row.sequence,
            'event':row.event, 'group':row.group,'source_split':row.split,'frame':row.frame,
            'width':width,'height':height,'orientation':orientation,'phash':f'{signature:016x}',
            'paths':{k:str(p) if p else None for k,p in paths.items()},'viewer':viewer,
            'source_label_files':sorted(sources),'primary_ids':[x['id'] for x in primary],
            'originals':row.labels,'proposals':proposals,'geometric_links':geometry_links,
            'sampling_stratum':sampling_group(row),'cues':row.cues,'hashes':hashes}


def draw_overlay(image, boxes, status=False):
    canvas = image.copy()
    h,w = canvas.shape[:2]
    for b in boxes:
        coords = b['xyxy'] if 'xyxy' in b else clipped(bbox(b))
        if not area(coords) or (status and b.get('status')=='rechazada'):
            continue
        x1,y1,x2,y2 = (int(v*s) for v,s in zip(coords,(w,h,w,h)))
        color = COLORS[b['class']]
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
        if b['class']!='hot_region':
            cv2.putText(canvas,b['class'],(x1,max(12,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
    return canvas


def make_sheets(report, items):
    report.mkdir(parents=True,exist_ok=True)
    for domain in ('rgbt3m',*AUXILIARY):
        by_group = defaultdict(list)
        for item in items:
            if item['dataset']==domain:
                by_group[item['sequence'] or item['sampling_stratum']].append(item)
        selected = []
        for key, group in sorted(by_group.items()):
            if domain=='rgbt3m':
                chosen = group
            else:
                chosen = sorted(group,key=lambda x:(not any(b['status']=='alta_confianza' for b in x['proposals']),x['id']))[:3]
            selected.extend(chosen)
        pages = []
        for item in selected:
            rgb = cv2.imread(item['paths']['rgb'],cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            original = [b for boxes in item['originals'].values() for b in boxes if b['id'] in item['primary_ids']]
            if item['dataset']=='flame2_dt':
                original = item['originals']['fused']
            t = cv2.imread(item['paths']['thermal_original']) if item['paths']['thermal_original'] else np.full_like(rgb,245)
            panels = [draw_overlay(rgb,original), t, draw_overlay(rgb,item['proposals'],status=True)]
            thumbnails=[]
            for panel,title in zip(panels,('RGB original + cajas','Termica original' if item['paths']['thermal_original'] else 'RGB solamente','RGB + propuestas')):
                thumb = cv2.resize(panel,(320,210),interpolation=cv2.INTER_AREA)
                header = cv2.copyMakeBorder(thumb,42,0,0,0,cv2.BORDER_CONSTANT,value=(31,31,31))
                for line,dy in [(item['stem'],16),(title,34)]:
                    cv2.putText(header,line,(5,dy),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
                thumbnails.append(header)
            pages.append(np.hstack(thumbnails))
        for index in range(0,len(pages),6):
            tile = np.vstack(pages[index:index+6])
            if not cv2.imwrite(str(report/f'{domain}_{index//6+1:02d}.jpg'),tile):
                raise OSError('No se pudo escribir la comparación visual')


def geometry(rows):
    values = defaultdict(list)
    outside = zero = duplicates = overlapping = 0
    counts = []
    for boxes in rows:
        seen = set()
        valid = defaultdict(list)
        for box in boxes:
            corners = box['xyxy'] if 'xyxy' in box else bbox(box)
            cid = box['class']
            key = (cid,*corners)
            duplicates += key in seen
            seen.add(key)
            outside += any(x<0 or x>1 for x in corners)
            x1,y1,x2,y2=clipped(corners)
            a = area((x1,y1,x2,y2))
            if a<=0:
                zero+=1
                continue
            overlapping += sum(iou((x1,y1,x2,y2),other)>=.5 for other in valid[cid])
            valid[cid].append((x1,y1,x2,y2))
            values[cid].append([a,x2-x1,y2-y1])
        counts.append(len(boxes))
    def quantile(x):
        return dict(zip(('p10','p50','p90'),(float(v) for v in np.percentile(x,(10,50,90)))))
    return {'images':len(counts),'boxes':sum(counts),'empty':counts.count(0),
            'boxes_per_image':quantile(counts) if counts else {},
            'out_of_bounds_including_rounding':outside,'zero_area':zero,'duplicates_exact':duplicates,
            'same_class_iou_ge_05':overlapping,
            'classes':{name:{'boxes':len(areas),'small':sum(a<.001 for a,*_ in areas),
                             'medium':sum(.001<=a<.01 for a,*_ in areas),'large':sum(a>=.01 for a,*_ in areas),
                             **{name:quantile(array) for name,array in zip(('area','width','height'),zip(*areas))}}
                       for name,areas in sorted(values.items())}}


def pilot(args):
    random = Random(args.seed)
    if any((args.report/name).exists() for name in ('pilot_summary.json','pilot_selection.csv','examples')):
        raise FileExistsError('Indica un directorio de informes nuevo para este piloto')
    if args.output.exists() or args.per_aux<100:
        raise ValueError('Indica un destino nuevo y al menos 100 muestras por fuente auxiliar')
    if not args.weights.is_file():
        raise FileNotFoundError('Se requieren pesos COCO locales con --weights')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    sources = inventory(args.root,args.flame_thermal,args.ignite_derived,args.ignite_supplement)
    print('Inventario', {k:len(v) for k,v in sources.items()},flush=True)
    worked = []
    chosen = {}
    for domain in ('rgbt3m',*AUXILIARY):
        count = args.per_aux if domain!='rgbt3m' else 48
        group = choose(sources[domain],count,random,already=worked)
        worked.extend(signature for _,signature in group)
        chosen[domain]=group
    aux = [row for name in AUXILIARY for row,_ in chosen[name]]
    started = perf_counter()
    auto = persons(aux,args.weights,args.device)
    infer_seconds = perf_counter()-started
    print(f'Propuestas de persona en {len(aux)} imágenes en {infer_seconds:.1f} s',flush=True)
    args.output.mkdir(parents=True)
    (args.output/'media').mkdir()
    items = [add_to_review(row,signature,args.output,auto) for domain in chosen for row,signature in chosen[domain]]
    reference_set = set()
    for domain in AUXILIARY:
        # La muestra ciega alterna categorías y secuencias, elegidas antes de observar propuestas.
        groups = defaultdict(list)
        for item in items:
            if item['dataset']==domain:
                groups[item['sequence'] or item['sampling_stratum']].append(item['id'])
        ordered = [iter(rows) for _,rows in sorted(groups.items())]
        while sum(sid.startswith(domain+'__') for sid in reference_set)<12:
            for group in ordered:
                if sum(sid.startswith(domain+'__') for sid in reference_set)==12:
                    break
                if (sid:=next(group,None)) is not None:
                    reference_set.add(sid)
    for item in items:
        item['blind_sample'] = item['id'] in reference_set
    # Los vecinos mantienen la separación por secuencia y sirven para inspección, sin propagar etiquetas.
    for item in items:
        candidates = [sample for sample in items if sample['dataset']==item['dataset']
                      and sample['sequence']==item['sequence'] and sample['frame'] is not None]
        item['previous'] = max((p for p in candidates if p['frame']<item['frame']),
                               key=lambda v:v['frame'],default={'id':None})['id'] if item['frame'] is not None else None
        item['next'] = min((p for p in candidates if p['frame']>item['frame']),
                           key=lambda v:v['frame'],default={'id':None})['id'] if item['frame'] is not None else None
    model = {'weights':str(args.weights),'sha256':digest(args.weights),'confidence_min':.12,'high_confidence':.55,'iou_nms':.55,
             'imgsz':640,'batch':8,'device':args.device,'seconds':round(infer_seconds,2),'ultralytics':ultralytics.__version__,
             'torch':str(torch.__version__)}
    manifest = {'protocol':PROTOCOL,'seed':args.seed,'person_model':model,'items':items}
    manifest['fingerprint'] = json_digest(manifest)
    dump(args.output/'pilot.json',manifest)
    (args.output/'review.html').write_text(TEMPLATE.read_text(encoding='utf-8'),encoding='utf-8')
    stats = {}
    for domain,selected in chosen.items():
        subset = [item for item in items if item['dataset']==domain]
        variant = {name:geometry([r.labels.get(name,[]) for r,_ in selected])
                   for name in sorted(set().union(*(r.labels.keys() for r,_ in selected)))}
        stats[domain] = {
            'available':len(sources[domain]),'selected':len(subset),
            'sequences':Counter(i['sequence'] or 'unknown' for i in subset),
            'source_split':Counter(i['source_split'] for i in subset),
            'source_groups':Counter(i['group'] for i in subset),
            'blind_sample':sum(i['blind_sample'] for i in subset),
            'strata':Counter(i['sampling_stratum'] for i in subset),
            'original_or_thermal_baseline':variant,
            'proposals':geometry([[p for p in i['proposals'] if p['status']!='rechazada'] for i in subset]),
            'status_counts':Counter(p['status'] for i in subset for p in i['proposals']),
            'with_person_proposal':sum(any(p['class']=='person' and p['method']=='yolo11n_coco_rgb'
                                          for p in i['proposals']) for i in subset),
            'geom_linked_flame_frames':sum(bool(i['geometric_links']) for i in subset),
            'nonstandard_exif':sum(i['orientation'] not in (0,1) for i in subset),
            'available_registration_px':sum(i['cues'].get('registration_px_estimate') is not None for i in subset),
            'verified':0,
        }
    refs = {}
    for video in TRAIN_VIDEOS:
        group = [r for r in sources['rgbt3m'] if r.sequence==f'video{video}']
        prim = [original_rgb_boxes(r) for r in group]
        refs[str(video)] = {**geometry(prim), 'multiple_fire_frames':sum(sum(b['class']=='fire' for b in row)>1 for row in prim),
                           'smoke_frames':sum(any(b['class']=='smoke' for b in row) for row in prim),
                           'person_frames':sum(any(b['class']=='person' for b in row) for row in prim)}
    args.report.mkdir(parents=True,exist_ok=True)
    dump(args.report/'pilot_summary.json',{'protocol':PROTOCOL,'fingerprint':manifest['fingerprint'],
                                           'person_model':model,'datasets':stats,'reference_train':refs})
    write_csv(args.report/'pilot_selection.csv',[
        {key:item[key] for key in ('id','dataset','sequence','event','group','source_split','frame','sampling_stratum','phash','orientation','blind_sample')}
        for item in items])
    make_sheets(args.report/'examples',items)
    print(args.output/'review.html',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DATA_ROOT)
    parser.add_argument('--flame-thermal',type=Path,help='Raíz de los PNG recuperados por secuencia')
    parser.add_argument('--ignite-derived',type=Path,help='Cajas candidatas y térmica fija ya preparadas')
    parser.add_argument('--ignite-supplement',type=Path,help='Pares auxiliares de IGNITE')
    parser.add_argument('--weights',type=Path,default=Path.home()/'yolo11n.pt')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--per-aux',type=int,default=120)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,default=PROJECT_DIR/'artifacts/harmonization_pilot_v1')
    parser.add_argument('--report',type=Path,default=PROJECT_DIR/'reports/dataset_harmonization')
    args=parser.parse_args()
    for field in ('root','weights','output','report','flame_thermal','ignite_derived','ignite_supplement'):
        if (value:=getattr(args,field)) is not None:
            setattr(args,field,value.expanduser().resolve())
    pilot(args)


if __name__=='__main__':
    main()

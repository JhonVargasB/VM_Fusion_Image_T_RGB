"""Preparar el visor priorizado del piloto y documentar propuestas no verificadas."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from random import Random

import cv2
import numpy as np

from scripts.harmonization_inference import CACHE, PILOT, Resources, check_scope, load_rgb
from scripts.harmonize_datasets import TEMPLATE, draw_overlay, dump, geometry
from scripts.prepare_ignite import write_csv
from scripts.review_harmonized import load_review, original, read
from src.harmonization_automation import CLASSES, RISK_LABELS, assemble, prioritize
from src.harmonization_sources import AUXILIARY, DATA_ROOT, PROJECT_DIR, PROTOCOL, area, bbox, clipped
from src.harmonization_temporal import MAX_GAP, matches, propagate, timeline
from src.transfer_data import digest, json_digest

OUTPUT=PROJECT_DIR/'artifacts/harmonization_auto_v2'
REPORT=PROJECT_DIR/'reports/dataset_harmonization_automation'


def verify_input(item):
    for key in ('thermal','mask'):
        if (path:=item['paths'].get(key)) and digest(path)!=item['hashes'][path]:
            raise ValueError(f'Cambió una modalidad desde el piloto: {path}')


def keys_for_review(items, count=12, seed=42):
    """Intercalar confianza y problemas en orden determinista, con cobertura de secuencias."""
    rng=Random(seed)
    selection=set()
    for domain in AUXILIARY:
        pool=[row for row in items if row['dataset']==domain]
        rng.shuffle(pool)
        seen_seq,seen_category=Counter(),Counter()
        for idx in range(count):
            def score(item):
                q=item['auto_review']
                seq=item['sequence'] or item['group']
                coverage=[q['confidence'], *q['flags'], *[b['class'] for b in item['suggested']]]
                return (sum(1/(1+seen_category[k]) for k in set(coverage))
                        + 3/(1+seen_seq[seq]) + .35*(q['first_pass']==bool(idx%2)))
            chosen=max(pool,key=score)
            pool.remove(chosen)
            selection.add(chosen['id'])
            q=chosen['auto_review']
            seen_seq[chosen['sequence'] or chosen['group']]+=1
            seen_category.update(set([q['confidence'],*q['flags'],*[b['class'] for b in chosen['suggested']]]))
    return selection


def thumbnail(path, width=218):
    image=cv2.imread(path,cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(path)
    h,w=image.shape[:2]
    return cv2.resize(image,(width,round(width*h/w)),interpolation=cv2.INTER_AREA)


def caption(image,title):
    out=cv2.copyMakeBorder(image,22,0,0,0,cv2.BORDER_CONSTANT,value=(38,40,44))
    cv2.putText(out,title[:55],(5,15),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA)
    return out


def track_groups(output,items,intervals):
    indexed={i['id']:i for i in items}
    groups=[]
    for edge in intervals:
        a,b=(indexed[edge[k]] for k in ('left','right'))
        status=edge['status']
        if (status in ('frame_missing','interrupted_scene','no_corroborated_track') or
            (status=='tracked' and (edge['errors'] or edge['possible_appearances'] or
                                   edge['possible_disappearances_or_lost_tracks']))):
            if 'temporal_inconsistent' not in b['auto_review']['flags']:
                b['auto_review']['flags'].append('temporal_inconsistent')
        for idx,track in enumerate(edge['tracks'],1):
            label=track['class']
            group_id=f'{edge["id"]}_{idx}'
            image_path=Path('tracks')/f'{group_id}.jpg'
            frames=[]
            points=track['xyxy_by_frame']
            for j,(source,box) in enumerate(zip(edge['context'],points,strict=True)):
                panel=draw_overlay(thumbnail(source),[{'class':label,'xyxy':box}])
                frames.append(caption(panel,f'Fotograma {a["frame"]+j}'))
            cells=[]
            for i in range(0,len(frames),4):
                row=frames[i:i+4]
                row += [np.zeros_like(frames[0])]*(4-len(row))
                cells.append(np.hstack(row))
            (output/'tracks').mkdir(exist_ok=True)
            if not cv2.imwrite(str(output/image_path),np.vstack(cells)):
                raise OSError(image_path)
            members=[
                {'item_id':a['id'],'proposal_id':track['left_proposal'],'xyxy':points[0]},
                {'item_id':b['id'],'proposal_id':track['right_proposal'],'xyxy':points[-1]},
            ]
            groups.append({'id':group_id,'class':label,'dataset':a['dataset'],'sequence':a['sequence'],
                           'members':members,'strip':str(image_path),'context_length':len(points),
                           'destination_iou':round(track['destination_iou'],4),
                           'roundtrip_iou':round(track['roundtrip_iou'],4),
                           'destination_detection':[p['xyxy'] for p in b['suggested']
                                                    if p['id']==track['right_proposal']][0]})
            a['temporal_groups'].append(group_id)
            b['temporal_groups'].append(group_id)
    return groups


def model_agreement(subset,inference):
    table={}
    for name,meta in inference['models'].items():
        table[name]={}
        for cls in meta['names']:
            stat=Counter()
            for item in subset:
                preds=[p for p in inference['detections'][name][item['id']] if p['class']==cls]
                stat['proposals']+=len(preds)
                stat['images_with_proposal']+=bool(preds)
                if cls=='person' or item['dataset']=='ignite':
                    continue
                targets=[{**b,'xyxy':clipped(bbox(b))} for b in original(item)
                         if b['class']==cls and area(clipped(bbox(b)))>0]
                matched,_,_=matches(targets,preds)
                stat.update(original_boxes=len(targets),original_matches=len(matched),
                            proposals_unmatched=len(preds)-len(matched),original_unmatched=len(targets)-len(matched))
            table[name][cls]=dict(stat)
    return table


def counts(items,inference,intervals,groups,cost):
    out={'samples':len(items),'models':inference['models'],'pipeline_resources':cost,
         'manual_verified':0,'max_gap_frames':MAX_GAP,'datasets':{}}
    for domain in AUXILIARY:
        subset=[i for i in items if i['dataset']==domain]
        edges=[e for e in intervals if e['dataset']==domain]
        tracks=[g for g in groups if g['dataset']==domain]
        smoke_ious=list(chain.from_iterable(i['comparison']['smoke_matches'] for i in subset))
        sums={}
        for name in ('morphology','geometry_changes','edits'):
            combined=Counter()
            for i in subset:
                combined.update(i['comparison'][name])
            sums[name]=dict(combined)
        offsets=[i['comparison']['alignment']['registration_px'] for i in subset
                 if i['comparison']['alignment'] and i['comparison']['alignment']['registration_px'] is not None]
        diffs={cls:dict(sum_dict(i['comparison']['diff'][cls] for i in subset)) for cls in CLASSES}
        out['datasets'][domain]={
            'samples':len(subset),'blind_sample':sum(i['blind_sample'] for i in subset),
            'first_pass_review_candidates':sum(i['auto_review']['first_pass'] for i in subset),
            'frames_with_track_candidate':sum(bool(i['temporal_groups']) for i in subset),
            'confidence':Counter(i['auto_review']['confidence'] for i in subset),
            'flags':Counter(chain.from_iterable(i['auto_review']['flags'] for i in subset)),
            'temporal_intervals_by_status':Counter(e['status'] for e in edges),
            'temporal_keyframes':sum(i['keyframe'] for i in subset),
            'temporal_errors':dict(sum_dict(e.get('errors',{}) for e in edges)),
            'temporal_scene_stop_reasons':Counter(e['stop_reason'] for e in edges if 'stop_reason' in e),
            'possible_appearances':sum(e.get('possible_appearances',0) for e in edges),
            'possible_disappearances_or_lost_tracks':sum(e.get('possible_disappearances_or_lost_tracks',0) for e in edges),
            'track_groups_by_class':Counter(g['class'] for g in tracks),
            'track_destination_median_iou':float(np.median([g['destination_iou'] for g in tracks])) if tracks else None,
            'track_roundtrip_median_iou':float(np.median([g['roundtrip_iou'] for g in tracks])) if tracks else None,
            'model_original_comparison':model_agreement(subset,inference),
            'smoke_model_agreement':{
                'r3e6_boxes':sum(i['comparison']['smoke_r3e6'] for i in subset),
                'v6a_boxes':sum(i['comparison']['smoke_v6a'] for i in subset),
                'matched_at_iou05':len(smoke_ious),
                'median_iou_matches':float(np.median(smoke_ious)) if smoke_ious else None,
            },
            'suggestions_geometry':geometry([i['suggested'] for i in subset]),'differences_by_class':diffs,
            'registration_estimates_with_evidence':len(offsets),
            'registration_median_offset_px':float(np.median(offsets)) if offsets else None,
            **sums,
        }
    return out


def sum_dict(rows):
    total=Counter()
    for row in rows:
        total.update({key:value for key,value in row.items() if value is not None})
    return total


def showcase(report,items):
    directory=report/'examples'
    directory.mkdir()
    for domain in AUXILIARY:
        rows=[i for i in items if i['dataset']==domain and i['blind_sample']]
        panels=[]
        for item in rows:
            rgb=thumbnail(item['paths']['rgb'],width=304)
            a=draw_overlay(rgb,original(item))
            thermal=thumbnail(item['paths']['thermal_original'],width=304) if item['paths']['thermal_original'] else np.full_like(rgb,244)
            auto=draw_overlay(rgb,item['suggested'])
            editors=draw_overlay(rgb,[b for b in item['proposals'] if b.get('kind') or b['class']=='hot_region'],status=True)
            panels.append(np.hstack([caption(a,item['stem']+' RGB original'),caption(thermal,'T original / vacio en RGB'),
                                     caption(auto,'Propuestas | prioridad '+str(item['auto_review']['priority'])),
                                     caption(editors,'Candidatos termicos / revision geometrica')]))
        for n in range(0,len(panels),4):
            # Las resoluciones RGB de D-Fire varían. El relleno afecta solo las vistas de trabajo.
            width=max(p.shape[1] for p in panels[n:n+4])
            stacked=np.vstack([cv2.copyMakeBorder(p,0,0,0,width-p.shape[1],cv2.BORDER_CONSTANT)
                               for p in panels[n:n+4]])
            if not cv2.imwrite(str(directory/f'{domain}_{n//4+1}.jpg'),stacked):
                raise OSError('No se pudo escribir la lámina')


    for item in items:
        edits=[box for box in item['proposals'] if box.get('kind') in ('merge','split')]
        if not edits:
            continue
        rgb=thumbnail(item['paths']['rgb'],width=410)
        a=caption(draw_overlay(rgb,original(item)),item['stem']+' · cajas originales')
        b=caption(draw_overlay(rgb,edits),'Cambio sugerido pendiente de revision')
        if not cv2.imwrite(str(directory/f"{item['stem']}_fire_edit.jpg"),np.hstack([a,b])):
            raise OSError('No se pudo guardar la sugerencia de fuego')


def run(args):
    if args.output.exists() or args.report.exists():
        raise FileExistsError('La salida del piloto automatizado y del informe deben ser nuevas')
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    selected,_=load_review(args.pilot)
    manifest=read(args.pilot)
    inference=read(args.detections)
    ids={sid for sid,item in selected.items() if item['dataset'] in AUXILIARY}
    methods=set(inference['detections'])
    if (manifest['fingerprint']!=inference['pilot_fingerprint'] or len(ids)!=360 or
        methods!={'r3e6','v6a','person'} or any(set(d)!=ids for d in inference['detections'].values())):
        raise ValueError('La caché de inferencia no corresponde a las 360 muestras')
    args.output.mkdir(parents=True)
    (args.output/'media').mkdir()
    with Resources('cpu') as measures:
        items=[]
        for sid,item in selected.items():
            if sid not in ids:
                continue
            check_scope(item)
            verify_input(item)
            for link in item['viewer'].values():
                if Path(link).parent!=Path('media'):
                    raise ValueError(f'Referencia de visor inválida: {link}')
                (args.output/link).symlink_to((args.pilot.parent/link).resolve(strict=True))
            items.append(assemble(item,load_rgb(item),{k:d[sid] for k,d in inference['detections'].items()}))
    print('Propuestas y geometría calculadas',flush=True)
    with Resources('cpu') as temporal_resources:
        intervals=propagate(items,timeline(args.root,args.ignite_supplement))
        groups=track_groups(args.output,items,intervals)
    for item in items:
        prioritize(item)
    blind=keys_for_review(items)
    for item in items:
        item['blind_sample']=item['id'] in blind
    new={'protocol':PROTOCOL,'kind':'automated_pilot','parent_pilot_fingerprint':manifest['fingerprint'],
         'inference_sha256':digest(args.detections),'risk_labels':RISK_LABELS,'groups':groups,
         'models':inference['models'],'items':items}
    new['fingerprint']=json_digest(new)
    dump(args.output/'pilot.json',new)
    dump(args.output/'temporal.json',intervals)
    (args.output/'review.html').write_text(TEMPLATE.read_text(encoding='utf-8'),encoding='utf-8')
    args.report.mkdir(parents=True)
    cost={'assembly':measures.stats(),'tracking_and_strips':temporal_resources.stats()}
    dump(args.report/'summary.json',counts(items,inference,intervals,groups,cost))
    write_csv(args.report/'review_queue.csv',[
        {'id':i['id'],'dataset':i['dataset'],'sequence':i['sequence'],'confidence':i['auto_review']['confidence'],
         'priority':i['auto_review']['priority'],'first_pass':i['auto_review']['first_pass'],
         'flags':'|'.join(i['auto_review']['flags']),'review_subset':i['blind_sample'],
         'keyframe':i['keyframe'],'track_groups':len(i['temporal_groups']),
         **{name:sum(p['class']==name for p in i['suggested']) for name in CLASSES}}
        for i in sorted(items,key=lambda r:(-r['auto_review']['priority'],r['id']))])
    write_csv(args.report/'temporal_intervals.csv',[
        {**{k:e[k] for k in ('id','dataset','sequence','left','right','distance','status')},
          'tracks':len(e['tracks']),'stop_reason':e.get('stop_reason'),'errors':str(e.get('errors',{})),
          'possible_appearances':e.get('possible_appearances'),
          'possible_disappearances_or_lost_tracks':e.get('possible_disappearances_or_lost_tracks')}
        for e in intervals])
    showcase(args.report,items)
    print(args.output/'review.html',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,default=PILOT/'pilot.json')
    parser.add_argument('--detections',type=Path,default=CACHE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--report',type=Path,default=REPORT)
    parser.add_argument('--root',type=Path,default=DATA_ROOT)
    parser.add_argument('--ignite-supplement',type=Path,default=PROJECT_DIR/'artifacts/ignite_fuentes')
    run(parser.parse_args())


if __name__=='__main__':
    main()

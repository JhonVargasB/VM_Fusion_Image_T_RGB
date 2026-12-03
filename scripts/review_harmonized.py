"""Medir la revisión manual y construir una versión separada de los datos aprobados."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import re
import shutil
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import yaml

from datos import NAMES, build_dataset
from scripts.harmonize_datasets import dump, geometry
from src.harmonization_sources import (
    AUXILIARY, PROJECT_DIR, PROTOCOL, PROTOCOL_FILE, REFERENCE, TRAIN_VIDEOS,
    area, bbox, clipped, image_signature, iou,
)
from src.partial_detection import validate_entry as validate_partial_entry
from src.transfer_data import digest, json_digest


KINDS = {
    'smoke': {'dense','thin','diffuse','partly_visible'},
    'fire': {'visible_flame','thermal_focus','microfocus','hidden_combustion','active_embers',
             'confirmed_thermal_fire','front','small_focus'},
    'person': {'visible','partly_occluded'},
}
CLASS_IDS = {name:key for key,name in NAMES.items()}
REGEX_ID = re.compile(r'^[\w.-]+$')
ANNOTATION_REVISION = '0.2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_review(pilot, reviewed=None, blind=None):
    manifest = read(pilot)
    stored = manifest.pop('fingerprint')
    if manifest['protocol']!=PROTOCOL or stored!=json_digest(manifest):
        raise ValueError('El manifiesto del piloto cambió o usa otro protocolo')
    items = {i['id']:i for i in manifest['items']}
    if len(items)!=len(manifest['items']):
        raise ValueError('IDs duplicados en el piloto')
    if any(not REGEX_ID.fullmatch(i) for i in items):
        raise ValueError('ID inválido')
    review = read(reviewed) if reviewed else {'protocol':PROTOCOL,'pilot_fingerprint':stored,'edits':{},'reference':{}}
    if (review['protocol']!=PROTOCOL or review['pilot_fingerprint']!=stored
        or any(not set(review[part])<=items.keys() for part in ('edits','reference'))):
        raise ValueError('La revisión no corresponde al piloto')
    if blind is not None:
        source = read(blind)
        if (source['pilot_fingerprint']!=stored or source['protocol']!=PROTOCOL
            or not set(source['reference'])<=items.keys()):
            raise ValueError('La revisión ciega no corresponde a este piloto')
        if set(source['reference']) & set(review['reference']):
            raise ValueError('La muestra ciega contiene casos ya registrados')
        review['reference'].update(source['reference'])
    groups = {row['id']:row for row in manifest.get('groups',[])}
    group_reviews = review.get('group_reviews',{})
    if not set(group_reviews)<=groups.keys():
        raise ValueError('Una trayectoria revisada no corresponde a este piloto')
    for gid,entry in group_reviews.items():
        group=groups[gid]
        if (entry.get('decision')!='reviewed' or not entry.get('reviewer','').strip() or not entry.get('reviewed_at')
            or entry.get('kind') not in KINDS[group['class']] or entry.get('checked_frames')!=group['context_length']):
            raise ValueError(f'Revisión de trayectoria incompleta: {gid}')
    for part in ('edits','reference'):
        for sid, entry in review[part].items():
            validate_entry(items[sid],entry,part)
            for box in entry.get('boxes',[]):
                if gid:=box.get('temporal_group'):
                    if part!='edits' or gid not in group_reviews or not any(
                        member['item_id']==sid and member['proposal_id'] in box['sources']
                        for member in groups[gid]['members']
                    ):
                        raise ValueError(f'Procedencia temporal inválida: {sid} {gid}')
    return items,review


def validate_entry(item, entry, part):
    decision = entry['decision']
    if decision not in ('pending','verified','partial','ambiguous','rejected'):
        raise ValueError(f'Estado no reconocido en {item["id"]}')
    if decision not in ('verified','partial'):
        return
    full = decision=='verified'
    if (entry.get('annotation_complete') is not full or not entry.get('reviewer','').strip()
        or not entry.get('reviewed_at') or (not full and part=='reference')):
        raise ValueError(f'Revisión incompleta: {item["id"]}')
    flag = 'ok' if item['paths']['thermal'] else 'na'
    if entry.get('alignment')!=flag or item['orientation'] not in (0,1):
        raise ValueError(f'Referencia espacial pendiente: {item["id"]}')
    source_ids = {b['id'] for b in item['proposals']} | {
        b['id'] for group in item['originals'].values() for b in group
    }
    seen = set()
    thermal = entry.get('thermal_reviews',{})
    for box in entry['boxes']:
        name, coords = box['class'], box['xyxy']
        indeterminate = name=='fire' and box['kind']=='indeterminate' and not full
        if (name not in KINDS or (box['kind'] not in KINDS[name] and not indeterminate) or len(coords)!=4
            or not all(type(x) in (int,float) and 0<=x<=1 for x in coords) or area(coords)<=0
            or not set(box['sources'])<=source_ids):
            raise ValueError(f'Etiqueta verificada inválida: {item["id"]} {box}')
        thermal_ids = box.get('thermal_ids',[])
        if thermal_ids and (item['dataset']!='ignite' or part=='reference' or name!='fire' or indeterminate
                            or any(thermal.get(k,{}).get('decision') not in ('accepted','modified','grouped')
                                   for k in thermal_ids)
                            or (len(thermal_ids)>1 and not box.get('front_evidence','').strip())):
            raise ValueError(f'Procedencia térmica inválida: {item["id"]}')
        key = (name,*coords)
        if key in seen or (part=='reference' and box['sources']):
            raise ValueError(f'Duplicado o referencia dependiente de propuestas: {item["id"]}')
        seen.add(key)
    if entry.get('original_compatible') and (not full or part=='reference' or item['dataset']=='ignite'):
        raise ValueError(f'El original no puede usarse en el control de {item["id"]}')
    if not full and 'supervision' not in entry:
        raise ValueError(f'Falta la supervisión por clase: {item["id"]}')
    if 'supervision' in entry or thermal:
        supervision = partial_supervision(entry)
        if full and (set(supervision['states'])-{'exhaustive','absent'} or supervision['ignore']):
            raise ValueError(f'La revisión exhaustiva contiene clases o regiones sin resolver: {item["id"]}')
        if not full and not confirmed_boxes(entry) and not set(supervision['states']) & {'exhaustive','absent'}:
            raise ValueError(f'La revisión parcial carece de supervisión confirmada: {item["id"]}')


def confirmed_boxes(entry):
    return [b for b in entry['boxes'] if b['kind']!='indeterminate']


def partial_supervision(entry):
    present = {CLASS_IDS[b['class']] for b in confirmed_boxes(entry)}
    supplied = entry.get('supervision',{})
    regions = [*supplied.get('ignore',[]), *(
        {'xyxy':b['xyxy'],'classes':[CLASS_IDS['fire']]} for b in entry['boxes'] if b['kind']=='indeterminate'
    ), *(
        {'xyxy':proposal['xyxy'],'classes':[CLASS_IDS['fire']]}
        for proposal in entry.get('thermal_reviews',{}).values() if proposal['decision']=='indeterminate'
    )]
    result = {'states':supplied.get('states',['exhaustive' if c in present else 'absent' for c in NAMES]),
              'ignore':regions}
    validate_partial_entry(result,len(NAMES),present)
    return result


def original(item):
    ids = set(item['primary_ids'])
    return [b for group in item['originals'].values() for b in group if b['id'] in ids]


def measure_matches(candidates, reference, min_iou=.5):
    """Emparejamiento por IoU de mayor a menor, restringido por clase."""
    pairs = sorted(((iou(x['xyxy'],y['xyxy']),a,b)
                    for a,x in enumerate(candidates) for b,y in enumerate(reference) if x['class']==y['class']),
                   reverse=True)
    used_a,used_b = set(),set()
    result = defaultdict(Counter)
    for val,a,b in pairs:
        if val<min_iou:
            break
        if a not in used_a and b not in used_b:
            used_a.add(a)
            used_b.add(b)
            cid = candidates[a]['class']
            result[cid].update({'matched':1,'sum_iou':val})
    for a,box in enumerate(candidates):
        if a not in used_a:
            result[box['class']]['extra']+=1
    for b,box in enumerate(reference):
        if b not in used_b:
            result[box['class']]['missed']+=1
    return result


def finalize_scores(result):
    output = {}
    for label in NAMES.values():
        tp,fp,fn,total = (result[label][k] for k in ('matched','extra','missed','sum_iou'))
        output[label] = {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,
                         'recall':tp/(tp+fn) if tp+fn else None,'mean_iou_of_matches':total/tp if tp else None}
    return output


def qa(items,review):
    results = {}
    for name in ('rgbt3m',*AUXILIARY):
        rows=[i for i in items.values() if i['dataset']==name]
        if not rows:
            continue
        approved = [(r,review['edits'][r['id']]) for r in rows
                    if review['edits'].get(r['id'],{}).get('decision')=='verified']
        refs = [(r,review['reference'][r['id']]) for r in rows
                if review['reference'].get(r['id'],{}).get('decision')=='verified']
        models = {'r3e6':{'fire','smoke'},'v6a':{'smoke'},'yolo11n_coco_rgb':{'person'}} if any('suggested' in r for r in rows) else {}
        scores = {phase:defaultdict(Counter) for phase in ('original_rgb','proposal','reviewed',*models)}
        concordance = Counter()
        common = 0
        paired_times = []
        changes = Counter()
        kinds = Counter()
        for row,entry in approved:
            ids = set(row['primary_ids'])
            prop_map = {p['id']:p['sources'] for p in row['proposals']}
            linked = [set(k for sid in b['sources'] for k in prop_map.get(sid,[sid])) for b in entry['boxes']]
            retained = set().union(*linked)
            changes.update({'added_without_original':sum(not ids & b for b in linked),
                            'removed_original':len(ids-retained),
                            'combined_from_multiple_sources':sum(len(b)>1 for b in linked)})
            kinds.update(b['kind'] for b in entry['boxes'])
        for row,ref in refs:
            raw = [{**b, 'xyxy':clipped(bbox(b))} for b in original(row) if area(clipped(bbox(b)))>0]
            proposals = [b for b in row['proposals'] if b['class'] in CLASS_IDS and b['status']!='rechazada']
            versions = {'original_rgb':raw,'proposal':row.get('suggested',proposals)}
            versions.update({method:[box for box in proposals if box['method']==method] for method in models})
            disposition = review['edits'].get(row['id'],{})
            if disposition.get('decision')=='verified':
                common+=1
                concordance['same_reviewer'] += disposition['reviewer']==ref['reviewer']
                seconds = (ref.get('seconds'),disposition.get('seconds'))
                if all(type(n) in (int,float) and n>0 for n in seconds):
                    paired_times.append(seconds)
                versions['reviewed']=disposition['boxes']
            for version,boxes in versions.items():
                reference = [box for box in ref['boxes'] if version not in models or box['class'] in models[version]]
                for label,counts in measure_matches(boxes,reference).items():
                    scores[version][label].update(counts)
        times = [e['seconds'] for _,e in approved if type(e.get('seconds')) in (int,float) and e['seconds']>0]
        paired_effort = None
        if paired_times:
            blind_seconds,assist_seconds = map(sum,zip(*paired_times))
            paired_effort = {'images':len(paired_times),'blind_seconds':blind_seconds,
                             'assisted_seconds':assist_seconds,
                             'elapsed_time_reduction':1-assist_seconds/blind_seconds}
        groups = {g for row in rows for g in row.get('temporal_groups',[])}
        approves = set(review.get('group_reviews',{})) & groups
        results[name] = {'pilot_images':len(rows),
                         'human_reviewed_track_groups':len(approves),
                         'images_with_reviewed_track':sum(bool(approves.intersection(row.get('temporal_groups',[]))) for row in rows),
                         'review_states':Counter(review['edits'].get(r['id'],{}).get('decision','pending') for r in rows),
                         'verified':len(approved),'reference_verified':len(refs),'paired_reference_and_edit':common,
                         'reference_overlap_same_reviewer':concordance['same_reviewer'],
                         'changes_with_provenance':changes,'instance_appearance':kinds,
                         'median_review_seconds':median(times) if times else None,
                         'paired_elapsed_effort':paired_effort,
                         'registration_decisions':Counter(e['alignment'] for r in rows if (e:=review['edits'].get(r['id']))),
                          'before_on_verified':geometry([original(r) for r,_ in approved]) if approved else None,
                         'after_on_verified':geometry([e['boxes'] for _,e in approved]) if approved else None,
                         'against_blind_reference_iou_05':{
                             k:{cls:v for cls,v in finalize_scores(s).items() if k not in models or cls in models[k]}
                             if (common if k=='reviewed' else refs) else None
                             for k,s in scores.items()}}
    return results


def inherited():
    """Enlazar el reparto existente. Las etiquetas de V1 se conservan byte a byte."""
    rows=[]
    pairs=read(REFERENCE/'pairs.json')
    for sid,row in sorted(pairs.items()):
        split=row['split']
        video=row['video_id']
        allowed=TRAIN_VIDEOS if split=='train' else (1,) if split=='val' else ()
        if video not in allowed or not re.fullmatch(rf'video{video}_frame_\d+',sid):
            raise ValueError(f'El reparto RGBT-3M cambió en {sid}')
        rgb = Path(row['rgb'])
        thermal = Path(row['ir'])
        original_label = Path(row['label_source'])
        if any(p.stem!=sid for p in (rgb,thermal,original_label)):
            raise ValueError(f'Rutas incoherentes en {sid}')
        rows.append({'id':f'rgbt3m__{sid}','dataset':'rgbt3m','split':split,'sequence':f'video{video}','event':None,
                     'group':f'rgbt3m:video{video}','rgb':rgb,'thermal':thermal,
                     'raw_label_paths':[str(original_label)],'label_path':REFERENCE/'labels'/split/f'{sid}.txt',
                     'original_paths':{'rgb':str(rgb),'thermal_original':str(thermal)},
                     'boxes':None,'method':'existing_rgbt3m_snapshot','reviewer':None,'hashes':{},
                     'notes':'Conservación del reparto y las etiquetas preparadas'})
    counts=Counter(r['split'] for r in rows)
    if counts != {'train':8837,'val':1623}:
        raise ValueError(f'El reparto original cambió: {counts}')
    return rows


def serialize_yolo(boxes):
    return ''.join(f'{CLASS_IDS[b["class"]]} {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} {x2-x1:.9f} {y2-y1:.9f}\n'
                   for b in boxes for x1,y1,x2,y2 in (b['xyxy'],))


def auxiliary_rows(items,review,mode,include_partial=False):
    for sid,entry in review['edits'].items():
        row=items[sid]
        if (entry['decision']!='verified' and not (include_partial and entry['decision']=='partial')
            or row['dataset'] not in AUXILIARY):
            continue
        if mode!='all' and not entry.get('original_compatible'):
            continue
        for path,checksum in row['hashes'].items():
            if digest(path)!=checksum:
                raise ValueError(f'Archivo cambiado desde el piloto: {path}')
        raw = original(row)
        if mode!='all':
            raw = [{**b,'xyxy':clipped(bbox(b))} for b in raw]
            original_names = {b['id']:b['class'] for b in raw}
            proposal_links = {p['id']:p['sources'] for p in row['proposals']}
            missing_original = any(
                not any(original_names.get(origin)==b['class']
                        for sid in b['sources'] for origin in proposal_links.get(sid,[sid])) for b in entry['boxes']
            )
            if (any(area(b['xyxy'])<=0 or max(abs(a-c) for a,c in zip(b['xyxy'],bbox(b)))>1.e-5 for b in raw)
                or {b['class'] for b in raw} != {b['class'] for b in entry['boxes']} or missing_original):
                raise ValueError(f'Original insuficiente para supervisión de tres clases: {sid}')
        paths=row['paths']
        yield {'id':sid,'dataset':row['dataset'],'split':'train','sequence':row['sequence'],'event':row['event'],
               'group':row['group'],'rgb':Path(paths['rgb']),'thermal':Path(paths['thermal']) if paths['thermal'] else None,
               'raw_label_paths':row['source_label_files'],'label_path':None,'phash':row['phash'],
               'original_paths':paths,'geometry_review':entry['alignment'],'orientation':row['orientation'],
               'boxes':raw if mode=='original' else confirmed_boxes(entry),
               'method':'original_rgb_reviewed_compatible' if mode=='original' else 'human_verified',
               'reviewer':entry['reviewer'],'reviewed_at':entry['reviewed_at'],'hashes':row['hashes'],'notes':entry['notes'],
               'annotation_revision':entry.get('annotation_revision','0.1'),
               'thermal_reviews':entry.get('thermal_reviews',{}),
               'supervision':partial_supervision(entry) if include_partial else entry.get('supervision')}


def phash(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(f'Imagen ilegible durante el cotejo de duplicados: {path}')
    return image_signature(image)


def bands(n):
    return [(shift,(n>>shift)&((1<<width)-1)) for shift,width in [(0,13),(13,13),(26,13),(39,13),(52,12)]]


def audit_boundaries(rows, extra):
    """Copias idénticas, candidatos perceptuales y grupos indivisibles."""
    source_groups = defaultdict(set)
    for row in (*rows,*extra):
        source_groups[row['group']].add(row['split'])
    if any(len(v)>1 for v in source_groups.values()):
        raise ValueError('Un grupo de origen aparece en más de una partición')
    val = defaultdict(list)
    seen_val = {}
    for row in rows:
        if row['split']=='val':
            signature = phash(row['rgb'])
            for key in bands(signature):
                val[key].append((row['id'],signature))
            seen_val[digest(row['rgb'])]=row['id']
    excluded = []
    seen = {}
    train = defaultdict(list)
    for row in (*rows,*extra):
        row['rgb_sha256'] = row['hashes'].get(str(row['rgb'])) or digest(row['rgb'])
        if row['split']!='train':
            continue
        rgb_sha = row['rgb_sha256']
        if rgb_sha in seen_val:
            raise ValueError(f'Duplicado exacto entre conjuntos: {row["id"]} y {seen_val[rgb_sha]}')
        if rgb_sha in seen:
            former = seen[rgb_sha]
            excluded.append({'id':row['id'],'related':former['id'],'reason':'identical_rgb_training_excluded'})
            row['excluded']=True
            continue
        signature = int(row['phash'],16) if 'phash' in row else phash(row['rgb'])
        keys = bands(signature)
        if row['dataset']!='rgbt3m':
            candidates = {name for key in keys for name,number in val[key]
                          if (signature^number).bit_count()<=4}
            if candidates:
                excluded.append({'id':row['id'],'related':sorted(candidates),'reason':'near_duplicate_val_under_review'})
                row['excluded']=True
                continue
            candidates = {name for key in keys for name,domain,number in train[key]
                          if domain!=row['dataset'] and (signature^number).bit_count()<=4}
            if candidates:
                excluded.append({'id':row['id'],'related':sorted(candidates),'reason':'near_duplicate_cross_domain_under_review'})
                row['excluded']=True
                continue
        else:
            candidates = {name for key in keys for name,number in val[key]
                          if (signature^number).bit_count()<=4}
            if candidates:
                excluded.append({'id':row['id'],'related':sorted(candidates),'reason':'preserved_rgbt3m_near_candidate'})
        seen[rgb_sha]=row
        for key in keys:
            train[key].append((row['id'],row['dataset'],signature))
    return excluded


def write_plan(path, rows):
    group_counts = Counter((r['dataset'],r['group']) for r in rows if r['split']=='train')
    domain_counts = Counter(dataset for dataset,_ in group_counts)
    with path.open('x', newline='', encoding='utf-8') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('sample_id','dataset','source_group','suggested_weight'))
        for r in rows:
            if r['split']=='train':
                dataset,group=r['dataset'],r['group']
                writer.writerow((r['id'],dataset,group,
                                 1/(len(domain_counts)*domain_counts[dataset]*group_counts[dataset,group])))


def write_release(out, rows, channels, final=None, include_partial=False):
    final = final or out
    out.mkdir(parents=True)
    pairs, records = {}, []
    for row in rows:
        sid,split=row['id'],row['split']
        rgb,thermal=row['rgb'],row['thermal']
        stem = out/'images'/split/f'{sid}{rgb.suffix.lower()}'
        label = out/'labels'/split/f'{sid}.txt'
        for d in (stem.parent,label.parent):
            d.mkdir(parents=True,exist_ok=True)
        stem.symlink_to(rgb.resolve(strict=True))
        if thermal:
            target=out/'thermal'/split/f'{sid}{thermal.suffix.lower()}'
            target.parent.mkdir(parents=True,exist_ok=True)
            target.symlink_to(thermal.resolve(strict=True))
        else:
            target=None
        if row['label_path']:
            if split=='val':
                label.symlink_to(row['label_path'].resolve(strict=True))
            else:
                shutil.copyfile(row['label_path'],label)
        else:
            label.write_text(serialize_yolo(row['boxes']),encoding='utf-8')
        pairs[sid]={'rgb':str(rgb.resolve()),'ir':str(thermal.resolve()) if thermal else None,'split':split,
                    'video_id':row['sequence'],'dataset':row['dataset'],'event':row['event'],
                    'label_source':str(final/label.relative_to(out))}
        record={k:v for k,v in row.items() if k not in ('rgb','thermal','label_path','boxes')}
        records.append({**record,'derived_label':str(label.relative_to(out)),'derived_label_sha256':digest(label),
                        'thermal_sha256':digest(thermal) if thermal else None,'protocol':PROTOCOL,'label_provenance':row['boxes']})
    dump(out/'pairs.json',pairs)
    (out/'annotation_protocol.md').write_text(PROTOCOL_FILE.read_text(encoding='utf-8'),encoding='utf-8')
    with (out/'manifest.jsonl').open('x',encoding='utf-8') as f:
        for item in records:
            f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
    with (out/'manifest.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=('id','dataset','split','sequence','event','group','method','reviewer',
                                           'rgb_sha256','thermal_sha256','derived_label','derived_label_sha256','protocol'),
                              extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    cfg = {'path':str(out),'channels':channels,'names':NAMES,'rgbt_pairs':str(out/'pairs.json'),
           'experiment':'C' if channels==4 else 'A'}
    cfg.update({split:f'images/{split}' for split in sorted({r['split'] for r in rows})})
    data = out/('dataset_partial.yaml' if include_partial else 'dataset.yaml')
    if include_partial:
        cfg['partial_annotations'] = True
        dump(out/'partial_supervision.json',{
            row['id']:row.get('supervision') or {'states':['exhaustive']*len(NAMES),'ignore':[]}
            for row in rows if row['split']=='train'
        })
    data.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    groups = defaultdict(Counter)
    for row in rows:
        groups[row['dataset']].update((row['split'],))
    counts = {'samples':len(rows),'domains_and_split':dict(groups),'manifest_sha256':digest(out/'manifest.jsonl'),
              'reviewed_box_geometry':geometry([r['boxes'] for r in rows if r['boxes'] is not None])}
    write_plan(out/'sampling_weights.csv',rows)
    dataset=build_dataset(data,split='train',imgsz=640,batch=2,augment=False)
    probes = {}
    for idx,filename in enumerate(dataset.im_files):
        sample = pairs[Path(filename).stem]
        if sample['dataset'] not in probes:
            probes[sample['dataset']] = tuple(dataset[idx]['img'].shape)
    if len(dataset)!=sum(r['split']=='train' for r in rows) or any(shape!=(channels,640,640) for shape in probes.values()):
        raise RuntimeError('La versión derivada no cumple el contrato del cargador')
    counts['loader_shapes_by_training_domain'] = probes
    dump(out/'statistics.json',counts)
    if final!=out:
        cfg.update(path=str(final),rgbt_pairs=str(final/'pairs.json'))
        data.write_text(yaml.safe_dump(cfg),encoding='utf-8')


def build(args, items, review):
    if args.rgbt.exists() or args.dfire.exists() or args.rgbt==args.dfire:
        raise FileExistsError('Indica dos carpetas de salida nuevas')
    decisions = {'verified','partial'} if args.include_partial else {'verified'}
    approved = [r for r in items.values() if review['edits'].get(r['id'],{}).get('decision') in decisions]
    if not set(AUXILIARY) <= {r['dataset'] for r in approved}:
        raise ValueError('La revisión del piloto aún no tiene ejemplos verificados de las tres fuentes auxiliares')
    aux=list(auxiliary_rows(items,review,args.cohort,args.include_partial))
    rgbt=inherited()+[r for r in aux if r['dataset']!='dfire']
    dfire=[r for r in aux if r['dataset']=='dfire']
    excluded=audit_boundaries(rgbt,dfire)
    rgbt=[r for r in rgbt if not r.get('excluded')]
    dfire=[r for r in dfire if not r.get('excluded')]
    if not dfire or not any(r['dataset']!='rgbt3m' for r in rgbt):
        raise ValueError('La cohorte no tiene ejemplos compatibles para las dos salidas')
    with ExitStack() as stack:
        outputs = []
        for final, rows, channels in ((args.rgbt,rgbt,4),(args.dfire,dfire,3)):
            final.parent.mkdir(parents=True,exist_ok=True)
            temp = stack.enter_context(TemporaryDirectory(dir=final.parent,prefix='.unified_'))
            stage = Path(temp)/'dataset'
            write_release(stage,rows,channels,final=final,include_partial=args.include_partial)
            if channels == 4:
                dump(stage/'duplicate_audit.json',{
                    'findings':excluded,'scope':'RGB exacto y perceptual por dominio y partición',
                    'cohort':args.cohort,'pilot_review_sha256':digest(args.review)})
            dump(stage/'release_protocol.json',{'protocol_id':PROTOCOL,'annotation_revision':ANNOTATION_REVISION,
                                                'partial_annotations':args.include_partial,'protocol_sha256':digest(PROTOCOL_FILE),
                                                'cohort':args.cohort,'pilot_fingerprint':review['pilot_fingerprint'],
                                                'review_file_sha256':digest(args.review),
                                                'pilot_file_sha256':digest(args.pilot)})
            outputs.append((stage,final))
        completed = []
        try:
            for stage,final in outputs:
                if final.exists() or final.is_symlink():
                    raise FileExistsError(final)
                stage.rename(final)
                completed.append((stage,final))
        except OSError:
            for stage,final in reversed(completed):
                final.rename(stage)
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,default=PROJECT_DIR/'artifacts/harmonization_pilot_v1/pilot.json')
    parser.add_argument('--review',type=Path)
    parser.add_argument('--reference',type=Path,help='Archivo de una segunda revisión ciega')
    sub=parser.add_subparsers(dest='mode',required=True)
    qc=sub.add_parser('quality')
    qc.add_argument('--output',type=Path,required=True)
    release=sub.add_parser('build')
    release.add_argument('--approve-pilot',action='store_true',required=True,
                         help='Confirma que ya se revisó la calidad del piloto')
    release.add_argument('--rgbt',type=Path,default=PROJECT_DIR/'artifacts/rgbt_unified_v1')
    release.add_argument('--dfire',type=Path,default=PROJECT_DIR/'artifacts/dfire_unified_v1')
    release.add_argument('--cohort',choices=('all','matched_reviewed','original'),default='all')
    release.add_argument('--include-partial',action='store_true',help='Publicar un derivado para pérdida parcial')
    args=parser.parse_args()
    items,review=load_review(args.pilot,args.review,args.reference)
    if args.mode=='quality':
        args.output.parent.mkdir(parents=True,exist_ok=True)
        dump(args.output,{'protocol':PROTOCOL,'pilot_fingerprint':review['pilot_fingerprint'],'datasets':qa(items,review)})
    else:
        if args.review is None:
            parser.error('build requiere --review con las verificaciones del piloto')
        if args.include_partial and args.cohort!='all':
            parser.error('--include-partial requiere --cohort all')
        args.rgbt,args.dfire=args.rgbt.resolve(),args.dfire.resolve()
        build(args,items,review)


if __name__=='__main__':
    main()

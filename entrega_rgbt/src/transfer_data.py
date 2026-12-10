"""Preparación de las fuentes auxiliares y del reparto RGBT-3M de transferencia."""

from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import yaml

from datos import NAMES, prepare_dataset
from src.train import PROJECT_DIR


DATA_ROOT = Path(os.environ.get('RGBT_DATA_ROOT', '/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset')).expanduser()
TRANSFER_DATA = PROJECT_DIR / 'artifacts/transfer_datasets'
RGBT_SPLIT = PROJECT_DIR / 'configs/split_transfer.json'
CLASSES = {'dfire': {0:'smoke', 1:'fire'}, 'flame2_dt': {0:'smoke', 1:'fire'},
           'ignite': {0:'foco_caliente_candidato'}, 'rgbt3m': NAMES}
CHANNELS = {'dfire':3, 'flame2_dt':4, 'ignite':4, 'rgbt3m':4}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def assert_development(rows):
    for sid, row in rows.items():
        if row.get('video_id')==9:
            raise ValueError(f'Video reservado en desarrollo: {sid}')
        for value in (sid, row.get('video_id'), row['rgb'], row.get('ir') or '', row.get('label_source') or ''):
            if re.search(r'(?i)(?:^|[/_])(?:holdout_video9|video0*9)(?:[_/.-]|$)', str(value)):
                raise ValueError(f'Video reservado en desarrollo: {value}')


def parse_boxes(path, allowed):
    for lineno,line in enumerate(path.read_text().splitlines(),1):
        if not line.strip():
            continue
        values = tuple(map(float,line.split()))
        if len(values)!=5 or values[0] not in allowed or not all(abs(v)<float('inf') for v in values):
            raise ValueError(f'Fila de anotación inválida: {path}:{lineno}')
        yield lineno, values


def derived_boxes(path, classes, raw_rows=None):
    records, changes, seen = [], [], set()
    rows = raw_rows if raw_rows is not None else ((i,v,None) for i,v in parse_boxes(path,classes))
    for lineno,(cid,x,y,w,h),origin in rows:
        event = {'source':str(path),'line':lineno,'annotation':[cid,x,y,w,h]}
        if w<=0 or h<=0:
            changes.append(dict(event, reason='zero_area'))
            continue
        original = (x-w/2,y-h/2,x+w/2,y+h/2)
        x1,y1,x2,y2 = (min(1,max(0,v)) for v in original)
        if x1>=x2 or y1>=y2:
            changes.append(dict(event, reason='fully_outside'))
            continue
        if max(abs(a-b) for a,b in zip(original,(x1,y1,x2,y2)))>1e-8:
            changes.append(dict(event,reason='clipped'))
        label = f'{classes[cid]} {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} {x2-x1:.9f} {y2-y1:.9f}'
        if label in seen and origin is None:
            changes.append(dict(event,reason='duplicate'))
            continue
        seen.add(label)
        records.append((label, origin))
    return records, changes


def source_rows(stage, root, flame_thermal, ignite_dir):
    if stage=='dfire':
        for split in ('train','test'):
            folder = root/'D-Fire'/split
            for rgb in sorted((folder/'images').glob('*.jpg')):
                label = folder/'labels'/f'{rgb.stem}.txt'
                rows, changes = derived_boxes(label, {0:0,1:1})
                yield rgb.stem, str(re.match(r'[A-Za-z]+',rgb.stem)[0]), split, rgb, None, label, rows, changes
    elif stage=='flame2_dt':
        flame = root/'Datasets/FLAME2-DT'
        fused = flame/'RGB_IR_fuse_labels'
        for split in ('train','val'):
            for rgb in sorted((fused/'images'/split).glob('*.jpg')):
                stem = rgb.stem
                seq = stem.split('_')[0]
                label = fused/'labels'/split/f'{stem}.txt'
                ir = flame_thermal/seq/f'{stem}.png'
                modality_rows = defaultdict(deque)
                for mode, label_dir in (('RGB',flame/'RGB+RGB_labels/RGB/labels'),('IR',flame/'IR/labels')):
                    source = label_dir/f'{stem}.txt'
                    for i,v in parse_boxes(source,{0,1}):
                        modality_rows[v].append({'sensor':mode,'source':str(source),'line':i})
                originals = list(parse_boxes(label,{0,1}))
                if Counter(v for _,v in originals)!=Counter({v:len(q) for v,q in modality_rows.items()}):
                    raise ValueError(f'La etiqueta fusionada perdió su procedencia: {label}')
                inputs = [(i,v,modality_rows[v].popleft()) for i,v in originals]
                rows, changes = derived_boxes(label,{0:1,1:0},inputs)
                yield stem,seq,split,rgb,ir,label,rows,changes
    elif stage=='ignite':
        pairs = json.loads((ignite_dir/'pairs.json').read_text())
        for sid, row in sorted(pairs.items()):
            label = Path(row['label'])
            rows = [(line,None) for line in label.read_text().splitlines() if line.strip()]
            # El manifiesto de candidatos solo incluye propuestas positivas.
            if not rows or any(v[0]!=0 or min(v[3:])<=0 or not all(0<=x<=1 for x in v[1:])
                               for _,v in parse_boxes(label,{0})):
                raise ValueError(f'Propuesta IGNITE inválida: {label}')
            yield sid,sid.split('_')[0],'candidates',Path(row['rgb']),Path(row['ir']),label,rows,[]


def write_stage(directory, rows, stage, copy_labels=False, names=None):
    names = CLASSES[stage] if names is None else names
    """Construir el mismo contrato de pares que usa PairedDataset."""
    directory.mkdir()
    counts = defaultdict(Counter)
    videos = defaultdict(set)
    pairs, provenance = {}, []
    for sid,row,label,records in rows:
        split = row['split']
        rgb = Path(row['rgb'])
        image_dir = directory/'images'/split
        label_dir = directory/'labels'/split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        (image_dir/f'{sid}{rgb.suffix}').symlink_to(rgb)
        target = label_dir/f'{sid}.txt'
        if copy_labels:
            target.write_text(''.join(line+'\n' for line,_ in records))
        else:
            target.symlink_to(label)
        for n,(line,source) in enumerate(records,1):
            counts[split][names[int(line.split()[0])]] += 1
            if source:
                provenance.append({'sample_id':sid,'derived_line':n,**source})
        counts[split]['pairs'] += 1
        videos[split].add(row['video_id'])
        pairs[sid] = row
    assert_development(pairs)
    (directory/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
    if provenance:
        (directory/'annotation_provenance.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in provenance))
    return {'counts':{k:dict(v) for k,v in counts.items()},
            **{f'{split}_videos':sorted(group) for split,group in videos.items()}}


def probe_ids(pool, count):
    """Sonda fija de integridad con todas las clases cuando estén presentes."""
    ids = []
    remaining = set()
    choices = []
    for sid, lines in pool:
        classes = {line.split()[0] for line,_ in lines}
        choices.append((json_digest(sid),sid,classes))
        remaining.update(classes)
    for _,sid,classes in sorted(choices, key=lambda item:(-len(item[2]),item[0])):
        if classes & remaining:
            ids.append(sid)
            remaining -= classes
    covered = set(ids)
    ids.extend(sid for _,sid,_ in sorted(choices) if sid not in covered)
    return ids[:count]


def write_dataset_config(directory, stage, *, final_path=None):
    base = final_path or directory
    (directory/'transfer.yaml').write_text(yaml.safe_dump({
        'path':str(base), 'train':'images/train', 'val':'images/val',
        'channels':CHANNELS[stage], 'names':CLASSES[stage],
        'rgbt_pairs':str(base/'pairs.json'), 'experiment':'A' if CHANNELS[stage]==3 else 'C',
    }))


def prepare_aux(stage, out, root, flame_thermal, ignite_dir):
    expected = {'dfire':21527,'flame2_dt':1280,'ignite':1295}[stage]
    sources = list(source_rows(stage, root, flame_thermal, ignite_dir))
    if len(sources)!=expected or len({row[0] for row in sources})!=expected:
        raise ValueError(f'Inventario inesperado de {stage}: {len(sources)} de {expected}')
    probe = set(probe_ids(((row[0],row[-2]) for row in sources),4))
    records, changes = [], []
    for sid,video,source_split,rgb,ir,label,boxes,issues in sources:
        if not rgb.is_file() or ir is not None and not ir.is_file():
            raise FileNotFoundError(f'Par incompleto: {rgb}, {ir}')
        if ir is not None:
            gray = cv2.imread(str(ir),cv2.IMREAD_UNCHANGED)
            if gray is None or gray.ndim!=2 or gray.dtype.name!='uint8' or gray.shape!=(512,640):
                raise ValueError(f'El canal térmico derivado no coincide: {ir}')
        row = {'sample_id':sid,'video_id':video,'split':'val' if sid in probe else 'train',
               'source_split':source_split,'rgb':str(rgb),'ir':str(ir) if ir else None,'label_source':str(label)}
        records.append((sid,row,label,boxes))
        changes.extend(issues)
    if stage=='ignite' and sum(len(r[3]) for r in records)!=24816:
        raise ValueError('IGNITE no coincide con la versión candidata auditada')
    with TemporaryDirectory(dir=out.parent, prefix=f'.{stage}_') as tmp:
        pending = Path(tmp)/stage
        meta = write_stage(pending,records,stage,copy_labels=True)
        meta.update(stage=stage,validation_kind='diagnostic_probe',training_checkpoint='last.pt',
                    correction_counts=dict(Counter(r['reason'] for r in changes)))
        (pending/'preparation.json').write_text(json.dumps(meta,indent=2)+'\n')
        (pending/'corrections.json').write_text(json.dumps(changes,indent=2)+'\n')
        write_dataset_config(pending,stage,final_path=out)
        pending.rename(out)


def snapshot(directory):
    pairs = json.loads((directory/'pairs.json').read_text())
    assert_development(pairs)
    paths = {directory/'pairs.json'}
    config = directory/'transfer.yaml'
    paths.add(config if config.is_file() else directory/'C.yaml')
    provenance = directory/'annotation_provenance.jsonl'
    if provenance.is_file():
        paths.add(provenance)
    for sid,row in pairs.items():
        paths.update(Path(row[key]) for key in ('rgb','ir') if row.get(key))
        paths.add(directory/'labels'/row['split']/f'{sid}.txt')
    content = {}
    for path in sorted(paths):
        stat = path.stat()
        content[str(path)] = [stat.st_size,stat.st_mtime_ns,digest(path)]
    return {'files':content,'fingerprint':json_digest({k:v[2] for k,v in content.items()})}


def verify_snapshot(directory):
    provenance = json.loads((directory/'transfer_snapshot.json').read_text())
    for name,(size,mtime,sha) in provenance['files'].items():
        path = Path(name)
        stat = path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(size,mtime) and digest(path)!=sha:
            raise ValueError(f'El dataset cambió desde la preparación: {path}')
    return provenance['fingerprint']


def dataset_path(stage, workspace=TRANSFER_DATA):
    return PROJECT_DIR/json.loads(RGBT_SPLIT.read_text())['output_directory'] if stage=='rgbt3m' else workspace/stage


def prepare_all(root, flame_thermal, ignite_dir):
    config = json.loads(RGBT_SPLIT.read_text())
    if config['holdout_video']!=9 or config['videos_by_split']!={'train':[2,3,4,5,8,10],'val':[1]}:
        raise ValueError('El protocolo de transferencia debe reservar el video 9')
    TRANSFER_DATA.mkdir(parents=True,exist_ok=True)
    for stage in CLASSES:
        out = dataset_path(stage)
        if any(out==source or source in out.parents or out in source.parents
               for source in (root,flame_thermal,ignite_dir)):
            raise ValueError('Las preparaciones deben quedar en carpetas independientes de las fuentes')
        if stage=='rgbt3m':
            meta = prepare_dataset(root,out,videos_by_split=config['videos_by_split'],development_splits=('train','val'))
            if {k:v['pairs'] for k,v in meta['counts'].items()}!=config['expected_pairs']:
                raise ValueError('El conteo final RGBT-3M difiere del protocolo')
        elif not out.exists():
            prepare_aux(stage,out,root,flame_thermal,ignite_dir)
        if not (out/'transfer_snapshot.json').is_file():
            state = snapshot(out)
            temp = out/'transfer_snapshot.tmp'
            temp.write_text(json.dumps(state,separators=(',',':'))+'\n')
            temp.replace(out/'transfer_snapshot.json')
        print(stage, json.loads((out/'preparation.json').read_text())['counts'],
              verify_snapshot(out)[:12], flush=True)


def smoke_subset(directory, target, stage, *, names=None):
    if target.exists():
        return target
    pairs = json.loads((directory/'pairs.json').read_text())
    selections = []
    for split in ('train','val'):
        choices = []
        for sid,row in pairs.items():
            if row['split']!=split:
                continue
            label = directory/'labels'/split/f'{sid}.txt'
            records = [(line,None) for line in label.read_text().splitlines() if line.strip()]
            choices.append((sid,records))
        by_id = dict(choices)
        for sid in probe_ids(choices,4):
            selections.append((sid,pairs[sid],directory/'labels'/split/f'{sid}.txt',by_id[sid]))
    target.parent.mkdir(parents=True,exist_ok=True)
    meta = write_stage(target,selections,stage,names=names)
    (target/'preparation.json').write_text(json.dumps(meta)+'\n')
    write_dataset_config(target,stage)
    if names is not None:
        config = target/'transfer.yaml'
        values = yaml.safe_load(config.read_text())
        values['names'] = names
        config.write_text(yaml.safe_dump(values))
    return target

"""Inventario local para el piloto. Las filas conservan el sensor y el archivo de origen."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import re

import cv2
import numpy as np

from datos import NAMES
from src.transfer_data import DATA_ROOT, PROJECT_DIR, RGBT_SPLIT, parse_boxes


TRAIN_VIDEOS = (2, 3, 4, 5, 8, 10)
REFERENCE = PROJECT_DIR/'artifacts/prepared_transfer'
AUXILIARY = ('flame2_dt', 'ignite', 'dfire')
PROTOCOL = 'rgbt-harmonization-0.1'
PROTOCOL_FILE = PROJECT_DIR/'reports/dataset_harmonization/annotation_protocol.md'


@dataclass
class Source:
    dataset: str
    stem: str
    sequence: str | None
    event: str | None
    group: str
    split: str
    rgb: Path
    thermal: Path | None
    thermal_original: Path | None
    frame: int | None
    labels: dict
    cues: dict

    @property
    def sid(self):
        return f'{self.dataset}__{self.stem}'


def parse_source(path, names, sensor):
    return [
        {'id': f'{sensor}:{line}', 'class': names[int(cid)], 'xywh': [x,y,w,h],
         'sensor': sensor, 'file': str(path), 'line': line, 'original_class_id': int(cid)}
        for line, (cid,x,y,w,h) in parse_boxes(path, names)
    ]


def bbox(box):
    x, y, w, h = box['xywh']
    return [x-w/2,y-h/2,x+w/2,y+h/2]


def clipped(box):
    return [max(0., min(1., float(x))) for x in box]


def area(box):
    x1,y1,x2,y2 = box
    return max(0., x2-x1)*max(0., y2-y1)


def overlap(a,b):
    intersection = area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return intersection, area(a)+area(b)-intersection


def iou(a,b):
    inside, union = overlap(a,b)
    return inside/union if union > 0 else 0.


def reference_sources():
    split = json.loads(RGBT_SPLIT.read_text())
    if split['videos_by_split'] != {'train':list(TRAIN_VIDEOS), 'val':[1]} or split['holdout_video'] != 9:
        raise ValueError('Cambió el reparto RGBT-3M')
    manifest = json.loads((REFERENCE/'pairs.json').read_text())
    trains = []
    for sid,row in sorted(manifest.items()):
        if row['split'] != 'train':
            continue
        video = row['video_id']
        expression = rf'video{video}_frame_\d+'
        if video not in TRAIN_VIDEOS or not re.fullmatch(expression,sid):
            raise ValueError(f'Video fuera del reparto de referencia: {sid}')
        rgb, thermal, label = (Path(row[key]) for key in ('rgb','ir','label_source'))
        if any(not re.fullmatch(expression,p.stem) for p in (rgb,thermal,label)):
            raise ValueError(f'Inconsistencia en las rutas del fotograma {sid}')
        seq = f'video{video}'
        trains.append(Source('rgbt3m', sid, seq, None, f'rgbt3m:{seq}', row['source_split'],
                             rgb, thermal, thermal, int(sid.split('_')[-1]),
                             {'registered':parse_source(label,NAMES,'registered')},
                             {'label_sources':[str(label)]}))
    if len(trains) != 8837 or {r.sequence for r in trains} != {f'video{v}' for v in TRAIN_VIDEOS}:
        raise ValueError('El inventario de RGBT-3M train cambió')
    return trains


def flame_sources(root, normalized):
    base = root/'Datasets/FLAME2-DT'
    fused = base/'RGB_IR_fuse_labels'
    mapping = {0:'fire',1:'smoke'}
    rows = []
    for split in ('train','val'):
        for rgb in sorted((fused/'images'/split).glob('*.jpg')):
            stem = rgb.stem
            seq, frame = stem.split('_frame_')
            sources = {sensor:directory/f'{stem}.txt' for sensor,directory in (
                ('rgb',base/'RGB+RGB_labels/RGB/labels'), ('ir',base/'IR/labels'),
                ('fused',fused/'labels'/split))}
            labels = {k:parse_source(p,mapping,k) for k,p in sources.items()}
            vectors = lambda boxes: Counter((item['class'],*item['xywh']) for item in boxes)
            if vectors(labels['rgb'])+vectors(labels['ir']) != vectors(labels['fused']):
                raise ValueError(f'La procedencia de las cajas fusionadas cambió: {stem}')
            rows.append(Source('flame2_dt',stem,seq,None,'flame2_dt:shared_burn',split,rgb,
                               normalized/seq/f'{stem}.png',base/'IR/images'/f'{stem}.jpg',int(frame),
                               labels,{'label_sources':[str(p) for p in sources.values()]}))
    if len(rows)!=1280 or len({r.stem for r in rows})!=1280:
        raise ValueError('Se esperaban 1.280 pares únicos de FLAME2-DT')
    return rows


def ignite_sources(root, supplement, derived):
    source = root/'IGNITE'
    metrics = PROJECT_DIR/'reports/ignite_preparacion/metricas_fotogramas.csv'
    alignment = {}
    if metrics.is_file():
        with metrics.open(newline='') as f:
            alignment = {r['frame']:r for r in csv.DictReader(f)}
    checksums = {}
    for line in (source/'checksums.sha256').read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        checksums[name] = sha
    previous = json.loads((derived/'pairs.json').read_text())
    rows = []
    for line in (source/'metadata.jsonl').read_text().splitlines():
        item = json.loads(line)
        seq, stem = item['sequence_id'], item['aligned_id']
        sid = f'{seq}_{stem}'
        paths = {}
        hashes = {}
        for key in ('rgb_file_name','thermal_tiff_file_name','thermal_file_name','mask_80c_file_name'):
            path = Path(item[key])
            if path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Ruta IGNITE inválida: {path}')
            paths[key] = source/path if (source/path).is_file() else supplement/path
            hashes[str(paths[key])] = checksums[path.as_posix()]
        previous_row = previous.get(sid)
        proposal_path = Path(previous_row['label']) if previous_row else None
        candidates = parse_source(proposal_path,{0:'hot_region'},'mask80') if proposal_path else []
        registration = alignment.get(sid,{}).get('registration_px')
        rows.append(Source('ignite',sid,seq,None,'ignite:shared_burn','approved',paths['rgb_file_name'],
                           Path(previous_row['ir']) if previous_row else None,paths['thermal_file_name'],
                           int(stem.split('_')[0]),{'thermal_candidates':candidates},
                           {'label_sources':[str(paths['mask_80c_file_name'])],
                            'candidate_file':str(proposal_path) if proposal_path else None,
                            'tiff':str(paths['thermal_tiff_file_name']),'expected_hashes':hashes,
                            'hot_pixels':item['mask_positive_pixels'],
                            'registration_px_estimate':float(registration) if registration else None}))
    if len(rows)!=1854 or len({r.stem for r in rows})!=1854:
        raise ValueError('Se esperaban 1.854 pares del manifiesto de IGNITE')
    return rows


def dfire_sources(root):
    rows = []
    for split in ('train','test'):
        directory = root/'D-Fire'/split
        for rgb in sorted((directory/'images').glob('*.jpg')):
            stem = rgb.stem
            label = directory/'labels'/f'{stem}.txt'
            prefix = re.match('[A-Za-z]+',stem)[0]
            rows.append(Source('dfire',stem,None,None,f'dfire:{prefix}',split,rgb,None,None,None,
                               {'rgb':parse_source(label,{0:'smoke',1:'fire'},'rgb')},
                               {'label_sources':[str(label)],'source_prefix':prefix}))
    if len(rows)!=21527 or len({r.stem for r in rows})!=21527:
        raise ValueError('Se esperaban 21.527 imágenes únicas por nombre en D-Fire')
    return rows


def inventory(root=DATA_ROOT, flame=None, ignite=None, supplement=None):
    return {
        'rgbt3m':reference_sources(),
        'flame2_dt':flame_sources(root,flame or PROJECT_DIR/'artifacts/flame2_dt_thermal/png'),
        'ignite':ignite_sources(root,supplement or PROJECT_DIR/'artifacts/ignite_fuentes',
                               ignite or PROJECT_DIR/'artifacts/ignite_candidate_v1'),
        'dfire':dfire_sources(root),
    }


def original_rgb_boxes(row):
    return row.labels.get('registered', row.labels.get('rgb',[]))


def sampling_group(row):
    primary = original_rgb_boxes(row)
    smoke = [area(clipped(bbox(b))) for b in primary if b['class']=='smoke']
    fire = [area(clipped(bbox(b))) for b in primary if b['class']=='fire']
    size = lambda a: 'small' if a < .001 else 'medium' if a < .01 else 'large'
    if row.dataset=='ignite':
        if row.cues['hot_pixels']==0:
            return 'mask_empty'
        if not row.labels['thermal_candidates']:
            return 'below_component_limit'
        return 'hot_'+size(row.cues['hot_pixels']/(640*512))
    if smoke:
        return 'smoke_'+size(max(smoke))+('_fire' if fire else '_only')
    return 'fire_'+size(max(fire)) if fire else 'no_smoke_fire_labels'


def image_signature(bgr):
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    arr = cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel()
    bits = np.packbits(arr > np.median(arr[1:]))
    return int.from_bytes(bits.tobytes(),'big')


def choose(rows, n, rng, already=()):
    """Intercalar estratos de humo/fuego y conservar distancia temporal en cada secuencia."""
    buckets = defaultdict(list)
    by_time = defaultdict(list)
    seen = list(already)
    for r in rows:
        group = r.sequence or f'{r.group}:{r.split}'
        buckets[group,sampling_group(r)].append(r)
    for items in buckets.values():
        rng.shuffle(items)
    groups = sorted({key[0] for key in buckets})
    by_group = {group:sorted((k for k in buckets if k[0]==group),
                             key=lambda k:(not k[1].startswith('smoke'),len(buckets[k]),k[1]))
                for group in groups}
    turns = Counter()
    chosen = []
    while len(chosen)<n and any(buckets.values()):
        for group in groups:
            order = by_group[group]
            for _ in order:
                key = order[turns[group] % len(order)]
                turns[group] += 1
                while buckets[key]:
                    row = buckets[key].pop()
                    if row.frame is not None and any(abs(row.frame-v)<4 for v in by_time[group]):
                        continue
                    image = cv2.imread(str(row.rgb),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                    if image is None:
                        continue
                    signature = image_signature(image)
                    if any((signature ^ other).bit_count()<=4 for other in seen):
                        continue
                    seen.append(signature)
                    chosen.append((row,signature))
                    if row.frame is not None:
                        by_time[group].append(row.frame)
                    break
                else:
                    continue
                break
            if len(chosen)==n:
                break
    if len(chosen)!=n:
        raise ValueError(f'Solo se seleccionaron {len(chosen)} de {n} filas para {rows[0].dataset}')
    return chosen

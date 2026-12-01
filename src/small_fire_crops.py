"""Vista de entrenamiento RGB-T con recortes de focos pequeños y presupuesto fijo."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import cv2
import yaml

from datos import NAMES
from src.transfer_data import assert_development, digest, json_digest, probe_ids, verify_snapshot, write_stage
from src.transfer_metrics import area_group


TILE_SIZE = (384, 288)
FRAME_SIZE = (640, 480)
FIRE = next(cid for cid, name in NAMES.items() if name == 'fire')


def read_boxes(path):
    boxes = []
    for line in path.read_text().splitlines():
        cid, *coords = line.split()
        x, y, w, h = map(float, coords)
        boxes.append((int(cid), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def box_area(box):
    return (box[3] - box[1]) * (box[4] - box[2])


def choose_region(anchor, seed):
    _, x1, y1, x2, y2 = anchor
    width, height = FRAME_SIZE
    tile_w, tile_h = TILE_SIZE
    generator = Random(seed)
    # Admitir ubicaciones fuera del centro y conservar íntegra la caja seleccionada.
    def origin(start, end, length, window):
        low = max(0, math.ceil(end * length - 1e-8) - window)
        high = min(length - window, math.floor(start * length + 1e-8))
        return generator.randint(low, high) if low <= high else None

    x = origin(x1, x2, width, tile_w)
    y = origin(y1, y2, height, tile_h)
    return None if x is None or y is None else (x, y, x + tile_w, y + tile_h)


def crop_labels(boxes, region):
    left, top, right, bottom = region
    width, height = FRAME_SIZE
    tile_w, tile_h = right - left, bottom - top
    labels = []
    for cid, x1, y1, x2, y2 in boxes:
        a = (max(x1 * width, left) - left) / tile_w
        b = (max(y1 * height, top) - top) / tile_h
        c = (min(x2 * width, right) - left) / tile_w
        d = (min(y2 * height, bottom) - top) / tile_h
        if c > a and d > b:
            labels.append(f'{cid} {(a+c)/2:.9f} {(b+d)/2:.9f} {c-a:.9f} {d-b:.9f}')
    return labels


def crop_plan(records, fraction, seed):
    candidates, totals = defaultdict(list), Counter()
    for sid, (row, label) in records.items():
        if row['split'] != 'train':
            continue
        video = row['video_id']
        totals[video] += 1
        boxes = read_boxes(label)
        targets = [box for box in boxes if box[0] == FIRE and area_group(box_area(box)) == 'small']
        rank = json_digest([seed, sid])
        for target in sorted(targets, key=box_area):
            region = choose_region(target, rank)
            if region is not None:
                candidates[video].append((rank, sid, region))
                break
    return {sid: region for video, images in candidates.items()
            for _, sid, region in sorted(images)[:int(totals[video] * fraction)]}


def write_pair_crop(row, region, pending, target, sid):
    left, top, right, bottom = region
    result = {**row, 'crop': {'xyxy': region, 'original_rgb': row['rgb'], 'original_ir': row['ir']}}
    for mode, flag in (('rgb', cv2.IMREAD_COLOR), ('ir', cv2.IMREAD_GRAYSCALE)):
        source = cv2.imread(row[mode], flag)
        if source is None or source.shape[:2] != FRAME_SIZE[::-1]:
            raise ValueError(f'Resolución inesperada al recortar el par {sid}')
        file = Path('crops')/mode/f'{sid}.png'
        if not cv2.imwrite(str(pending/file), source[top:bottom, left:right]):
            raise OSError(f'No se pudo escribir el recorte de {sid}')
        result[mode] = str(target/file)
    return result


def prepare_crop_view(source, target, source_fingerprint, *, fraction, seed, val_videos):
    spec = {'source_fingerprint': source_fingerprint, 'fraction': fraction, 'seed': seed,
            'val_videos': list(val_videos), 'tile_wh': list(TILE_SIZE)}
    data = target/'transfer.yaml'
    if target.exists():
        state = json.loads((target/'preparation.json').read_text())
        if state['settings'] != spec:
            raise ValueError(f'La vista existente utiliza otra configuración: {target}')
        return data, verify_snapshot(target), state

    source_pairs = json.loads((source/'pairs.json').read_text())
    assert_development(source_pairs)
    videos = {row['video_id'] for row in source_pairs.values()}
    if not set(val_videos) < videos or not val_videos:
        raise ValueError(f'Elige videos de validación entre {sorted(videos)}, dejando videos para entrenar')
    records = {
        sid: ({**row, 'split': 'val' if row['video_id'] in val_videos else 'train'},
              source/'labels'/row['split']/f'{sid}.txt')
        for sid, row in source_pairs.items()
    }
    plan = crop_plan(records, fraction, seed) if fraction else {}
    if fraction and not plan:
        raise ValueError('El reparto elegido no produce recortes de fuego pequeño')

    counts, crops_by_video = defaultdict(Counter), Counter()
    with TemporaryDirectory(dir=target.parent, prefix='.rgbt_crops_') as tmp:
        pending = Path(tmp)
        for sub in ('images/train', 'images/val', 'labels/train', 'labels/val', 'crops/rgb', 'crops/ir'):
            (pending/sub).mkdir(parents=True)
        pairs = {}
        for sid, (row, label_file) in records.items():
            split = row['split']
            label = pending/'labels'/split/f'{sid}.txt'
            if sid in plan:
                region = plan[sid]
                row = write_pair_crop(row, region, pending, target, sid)
                lines = crop_labels(read_boxes(label_file), region)
                if not any(line.startswith(f'{FIRE} ') for line in lines):
                    raise RuntimeError(f'El recorte perdió la caja de fuego: {sid}')
                label.write_text(''.join(line + '\n' for line in lines))
                crops_by_video[row['video_id']] += 1
            else:
                label.symlink_to(label_file)
                lines = label_file.read_text().splitlines()
            rgb = Path(row['rgb'])
            (pending/'images'/split/f'{sid}{rgb.suffix}').symlink_to(rgb)
            pairs[sid] = row
            counts[split]['pairs'] += 1
            counts[split].update(NAMES[int(line.split()[0])] for line in lines)
        state = {'settings': spec, 'counts': {k: dict(v) for k, v in counts.items()},
                 'train_videos': sorted(videos - set(val_videos)), 'val_videos': list(val_videos),
                 'holdout_video': 9, 'crops_by_video': dict(sorted(crops_by_video.items())),
                 'cropped_train_pairs': len(plan), 'full_train_pairs': counts['train']['pairs'] - len(plan)}
        (pending/'preparation.json').write_text(json.dumps(state, indent=2) + '\n')
        (pending/'pairs.json').write_text(json.dumps(pairs, indent=2) + '\n')
        (pending/'transfer.yaml').write_text(yaml.safe_dump({
            'path': str(target), 'train': 'images/train', 'val': 'images/val', 'names': NAMES,
            'channels': 4, 'rgbt_pairs': str(target/'pairs.json'), 'experiment': 'C',
        }))
        relative_files = [path.relative_to(pending) for path in pending.rglob('*') if path.is_file()
                          and not path.relative_to(pending).is_relative_to('images')]
        stats, content = {}, {}
        for name in sorted(relative_files):
            path = pending/name
            stat = path.stat()
            content[str(name)] = digest(path)
            stats[str(target/name)] = [stat.st_size, stat.st_mtime_ns, content[str(name)]]
        fingerprint = json_digest({'settings': spec, 'files': content})
        (pending/'transfer_snapshot.json').write_text(json.dumps({'files': stats, 'fingerprint': fingerprint}) + '\n')
        pending.rename(target)
    return data, fingerprint, json.loads((target/'preparation.json').read_text())


def crop_smoke_subset(directory, target):
    if target.exists():
        return target
    pairs = json.loads((directory/'pairs.json').read_text())
    selected = []
    for split in ('train', 'val'):
        options = {sid: (directory/'labels'/split/f'{sid}.txt')
                   for sid, row in pairs.items() if row['split'] == split}
        pool = {sid: [(line, None) for line in path.read_text().splitlines()]
                for sid, path in options.items() if split == 'val' or 'crop' in pairs[sid]}
        if not pool:  # Control con fotogramas completos.
            pool = {sid: [(line, None) for line in path.read_text().splitlines()] for sid, path in options.items()}
        selected.extend((sid, pairs[sid], options[sid], pool[sid]) for sid in probe_ids(list(pool.items()), 4))
    with TemporaryDirectory(dir=target.parent, prefix='.smoke_') as tmp:
        pending = Path(tmp)/'data'
        state = write_stage(pending, selected, 'rgbt3m')
        (pending/'preparation.json').write_text(json.dumps(state) + '\n')
        (pending/'transfer.yaml').write_text(yaml.safe_dump({
            'path': str(target), 'train': 'images/train', 'val': 'images/val', 'names': NAMES,
            'channels': 4, 'rgbt_pairs': str(target/'pairs.json'), 'experiment': 'C',
        }))
        pending.rename(target)
    return target

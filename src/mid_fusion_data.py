"""Vista de RGBT-3M con las mismas muestras y solo etiquetas de fuego y persona."""

from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import yaml

from datos import NAMES
from src.transfer_data import assert_development, json_digest


FIRE_PERSON_NAMES = {0: 'fire', 1: 'person'}


def needs_jpeg_copy(path):
    if path.suffix.lower() not in ('.jpg', '.jpeg'):
        return False
    with path.open('rb') as stream:
        stream.seek(-2, 2)
        return stream.read(2) != b'\xff\xd9'


def prepare_fire_person(source, target, source_fingerprint, manifest):
    pairs = json.loads((source / 'pairs.json').read_text())
    assert_development(pairs)
    if set(row['split'] for row in pairs.values()) != {'train', 'val'}:
        raise ValueError('La vista M5 requiere únicamente los pares de entrenamiento y validación')
    for split in ('train', 'val'):
        rows = [row for row in pairs.values() if row['split'] == split]
        if ({row['video_id'] for row in rows} != set(manifest[f'{split}_videos'])
                or len(rows) != manifest['counts'][split]['pairs']):
            raise ValueError(f'El manifiesto de origen no coincide con los pares de {split}')

    source_ids = {label: cid for cid, label in NAMES.items()}
    remap = {str(source_ids[label]): str(cid) for cid, label in FIRE_PERSON_NAMES.items()}
    counts = {'train': Counter(), 'val': Counter()}
    labels = {}
    for sid, row in pairs.items():
        split = row['split']
        original = source / 'labels' / split / f'{sid}.txt'
        filtered = []
        for line in original.read_text().splitlines():
            if not line.strip():
                continue
            cid, coordinates = line.split(maxsplit=1)
            if cid == str(source_ids['smoke']):
                continue
            if cid not in remap:
                raise ValueError(f'Clase desconocida en {original}: {cid}')
            mapped = remap[cid]
            filtered.append(f'{mapped} {coordinates}\n')
            counts[split][FIRE_PERSON_NAMES[int(mapped)]] += 1
        labels[split, sid] = ''.join(filtered)

    meta = {**manifest, 'classes': list(FIRE_PERSON_NAMES.values()),
            'source_fingerprint': source_fingerprint, 'class_remapping': remap}
    meta['counts'] = {}
    for split, boxes in counts.items():
        expected = {label: manifest['counts'][split].get(label, 0) for label in FIRE_PERSON_NAMES.values()}
        if any(boxes[label] != count for label, count in expected.items()):
            raise ValueError(f'Cantidad inesperada de cajas de fuego o persona en {split}')
        meta['counts'][split] = {'pairs': manifest['counts'][split]['pairs'], **boxes}
    meta['fingerprint'] = json_digest({'source': source_fingerprint, 'pairs': pairs, 'names': FIRE_PERSON_NAMES,
                                      'labels': {sid: text for (_, sid), text in labels.items()}})
    config = {'path': str(target), 'train': 'images/train', 'val': 'images/val', 'names': FIRE_PERSON_NAMES,
              'channels': 4, 'rgbt_pairs': str(target / 'pairs.json'), 'experiment': 'C'}

    if target.exists():
        for path, expected in (('pairs.json', pairs), ('preparation.json', meta)):
            if json.loads((target / path).read_text()) != expected:
                raise ValueError(f'La vista M5 de dos clases cambió: {target / path}')
        if yaml.safe_load((target / 'transfer.yaml').read_text()) != config:
            raise ValueError(f'La configuración M5 de dos clases cambió: {target}')
        for (split, sid), text in labels.items():
            rgb = Path(pairs[sid]['rgb'])
            image = target / 'images' / split / (sid + rgb.suffix)
            if not image.is_file() or (image.is_symlink() and image.resolve() != rgb.resolve()):
                raise ValueError(f'Imagen de inspección faltante o modificada: {image}')
            if (target / 'labels' / split / f'{sid}.txt').read_text() != text:
                raise ValueError(f'Etiqueta M5 de dos clases modificada: {sid}')
    else:
        with TemporaryDirectory(dir=target.parent, prefix='.fire_person_') as tmp:
            pending = Path(tmp)
            for split in ('train', 'val'):
                (pending / 'images' / split).mkdir(parents=True)
                (pending / 'labels' / split).mkdir(parents=True)
            for (split, sid), text in labels.items():
                rgb = Path(pairs[sid]['rgb'])
                # El escaneo de Ultralytics puede reparar JPG. El cargador lee el par original por manifiesto.
                image = pending / 'images' / split / (sid + rgb.suffix)
                if needs_jpeg_copy(rgb):
                    copyfile(rgb, image)
                else:
                    image.symlink_to(rgb)
                (pending / 'labels' / split / f'{sid}.txt').write_text(text)
            (pending / 'pairs.json').write_text(json.dumps(pairs, indent=2) + '\n')
            (pending / 'preparation.json').write_text(json.dumps(meta, indent=2) + '\n')
            (pending / 'transfer.yaml').write_text(yaml.safe_dump(config))
            pending.rename(target)
    return target, target / 'transfer.yaml', meta['fingerprint'], meta

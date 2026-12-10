"""Reconstruye las particiones publicadas a partir de los archivos locales."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from src.transfer_data import digest

ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ROOT / 'datos' / 'particiones'
PROTOCOLS = {
    'final': {'train': 'entrenamiento_final', 'val': 'validacion_video1'},
    'sin-video3': {'train': 'entrenamiento_sin_video3', 'val': 'validacion_video1'},
    'video3': {'test': 'video3_reservado_o_visto'},
    'video5': {'test': 'video5_revision_final'},
}


def materialize(rows, out, final, raw, flame, split):
    pairs, records = {}, []
    for directory in ('images', 'labels', 'thermal'):
        (out / directory / split).mkdir(parents=True)
    for row in rows:
        sid = row['id']
        rgb = raw / row['rgb']
        source = (raw if row['thermal_root'] == 'data' else flame) / row['thermal']
        if digest(rgb) != row['rgb_sha256']:
            raise ValueError(f'RGB distinto del manifiesto: {sid}')
        registration = row['registration']
        if registration['mode'] == 'adjusted':
            plane = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if plane is None:
                raise FileNotFoundError(source)
            corrected = cv2.warpPerspective(plane,np.asarray(registration['matrix']),plane.shape[::-1])
            relative = Path('thermal') / split / f'{sid}.png'
            if not cv2.imwrite(str(out / relative), corrected):
                raise OSError(f'No se pudo registrar la térmica: {sid}')
            checked, thermal = out / relative, final / relative
        else:
            checked = thermal = source
        if digest(checked) != row['thermal_sha256']:
            raise ValueError(f'Térmica distinta del manifiesto: {sid}')
        (out / 'images' / split / (sid + rgb.suffix)).symlink_to(rgb)
        relative = Path('labels') / split / f'{sid}.txt'
        (out / relative).write_text(row['labels'])
        pairs[sid] = {'rgb':str(rgb),'ir':str(thermal),'split':split,'video_id':row['sequence'],
                      'dataset':row['dataset'],'event':row['event'],'label_source':str(final/relative)}
        records.append({k:v for k,v in row.items() if k!='labels'} | {'split':split,'derived_label':str(relative)})
    return pairs, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', choices=PROTOCOLS)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--flame-thermal', type=Path, help='Raíz png/ del IR monocromático FLAME2-DT')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.data_root.resolve(strict=True)
    final = args.output.resolve()
    if final.exists() or final.is_relative_to(raw):
        parser.error('Indica una carpeta nueva fuera del dataset original')
    flame = args.flame_thermal.resolve(strict=True) if args.flame_thermal else None
    if 'train' in PROTOCOLS[args.protocol] and flame is None:
        parser.error('El entrenamiento requiere --flame-thermal')
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=final.parent) as directory:
        working = Path(directory) / 'dataset'
        pairs, records = {}, []
        for split, part in PROTOCOLS[args.protocol].items():
            rows = json.loads((PARTITIONS / f'{part}.json').read_text())
            current, metadata = materialize(rows, working, final, raw, flame, split)
            if len(current)!=len(rows) or pairs.keys() & current.keys():
                raise ValueError('Hay identificadores duplicados entre particiones')
            pairs.update(current)
            records.extend(metadata)
            print(split, len(rows))
        (working/'pairs.json').write_text(json.dumps(pairs,indent=2))
        (working/'manifest.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
        config = {'path':str(final),'channels':4,'names':{0:'fire',1:'person'},
                  'rgbt_pairs':str(final/'pairs.json'),'experiment':'C'}
        config.update({split:f'images/{split}' for split in PROTOCOLS[args.protocol]})
        (working/'dataset.yaml').write_text(yaml.safe_dump(config))
        if args.protocol=='sin-video3':
            (working/'holdout.json').write_text(json.dumps({'video':3,'verified_test_pairs':116}))
        working.rename(final)
    print(final/'dataset.yaml')


if __name__ == '__main__':
    main()

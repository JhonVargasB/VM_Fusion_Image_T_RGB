"""Preparación reproducible y carga RGB–térmica compatible con Ultralytics.

Los JPG permanecen en DATOS; solo se crean enlaces y etiquetas derivadas.
El cargador entrega uint8. DetectionTrainer normaliza una vez mediante /255.
"""
from collections import Counter
from copy import copy
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
import torch
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.augment import Compose, LetterBox, RandomFlip, Format
from ultralytics.models.yolo.detect import DetectionTrainer

from src.augment import MODERATE_PROFILE, ModerateRGBTAugment

NAMES = {0: 'smoke', 1: 'fire', 2: 'person'}
CHANNELS = {'A': 3, 'B': 1, 'C': 4, 'D': 6}
VERSION = 3


def device_info():
    """Comprobar hardware y ejecutar una operación mínima si CUDA está disponible."""
    available = torch.cuda.is_available()
    info = {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
            'cuda_available': available, 'device': 'cuda:0' if available else 'cpu'}
    if available:
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, vram_gib=round(props.total_memory / 2**30, 2),
                    capability=list(torch.cuda.get_device_capability(0)))
        x = torch.ones((32, 32), device='cuda')
        info['cuda_operation_ok'] = (x @ x).mean().item() == 32
    return info


def clean_label(path):
    """Descartar solo cajas degeneradas; cualquier otro error exige revisión."""
    lines, dropped, counts, seen = [], [], Counter(), set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f'{path}:{number}: se esperan cinco campos')
        values = np.array([float(v) for v in fields])
        cls, x, y, w, h = values
        if not np.isfinite(values).all() or cls != int(cls) or int(cls) not in NAMES:
            raise ValueError(f'{path}:{number}: clase o valores inválidos')
        if w == 0 or h == 0:
            dropped.append({'source': str(path), 'line': number, 'annotation': line,
                            'reason': 'zero_area'})
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f'{path}:{number}: coordenadas fuera de rango')
        if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
            raise ValueError(f'{path}:{number}: caja fuera del borde')
        key = tuple(values.astype(np.float32))
        if key in seen:
            dropped.append({'source': str(path), 'line': number, 'annotation': line,
                            'reason': 'duplicate_annotation'})
            continue
        seen.add(key)
        lines.append(line.strip())
        counts[NAMES[int(cls)]] += 1
    return '\n'.join(lines) + ('\n' if lines else ''), dropped, counts


def random_split_by_video(rows, val_fraction=0.2, seed=42):
    """80/20 por pares, estratificado por video y estable ante el orden de entrada.

    Mayor resto distribuye el redondeo para obtener exactamente round(N*f)
    muestras de validación sin perder representación de ningún video.
    """
    if not 0 < val_fraction < 1 or not isinstance(seed, int) or seed < 0:
        raise ValueError('Se requiere 0 < val_fraction < 1 y semilla entera no negativa')
    groups = {}
    seen = set()
    for row in rows:
        if row['video_id'] == 9 or row['sample_id'] in seen:
            raise ValueError('Video reservado o muestra duplicada en desarrollo')
        seen.add(row['sample_id'])
        groups.setdefault(row['video_id'], []).append(dict(row))
    target = round(len(rows) * val_fraction)
    sizes = {v: math.floor(len(group) * val_fraction) for v, group in groups.items()}
    remainder = target - sum(sizes.values())
    ranked = sorted(groups, key=lambda v: (-(len(groups[v])*val_fraction-sizes[v]), v))
    for video in ranked[:remainder]:
        sizes[video] += 1
    result, counts = [], {}
    for video, group in sorted(groups.items()):
        group.sort(key=lambda row: row['sample_id'])
        nval = sizes[video]
        if not 0 < nval < len(group):
            raise ValueError(f'Video {video}: no hay suficientes pares para ambos splits')
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(video)]))
        validation = set(rng.permutation(len(group))[:nval].tolist())
        for i, row in enumerate(group):
            row['split'] = 'val' if i in validation else 'train'
            result.append(row)
        counts[str(video)] = {'train': len(group)-nval, 'val': nval}
    if sum(c['val'] for c in counts.values()) != target:
        raise ValueError('Asignación de validación incompleta')
    return result, counts


def split_by_video(rows, videos_by_split, *, splits=('train', 'val', 'test')):
    """Asignar secuencias completas a entrenamiento, validación y test."""
    if set(videos_by_split) != set(splits) or not all(videos_by_split.values()):
        raise ValueError(f'Se requieren listas de videos para {", ".join(splits)}')
    assignments = {}
    for split in splits:
        for video in videos_by_split[split]:
            if type(video) is not int or video == 9 or video in assignments:
                raise ValueError(f'Video inválido, reservado o repetido: {video}')
            assignments[video] = split
    if assignments.keys() != {row['video_id'] for row in rows}:
        raise ValueError('La configuración debe cubrir exactamente los videos de desarrollo')
    return [dict(row, split=assignments[row['video_id']]) for row in rows]


def write_split_manifests(output, rows, splits):
    """Exportar la misma asignación del manifiesto JSON para inspección tabular."""
    fields = ('sample_id', 'video_id', 'split', 'source_split', 'rgb', 'ir', 'label_source')
    for split in splits:
        path = output / f'{split}.csv'
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in rows if row['split'] == split)
        text = buffer.getvalue()
        try:
            with path.open('x', encoding='utf-8', newline='') as stream:
                stream.write(text)
        except FileExistsError:
            if path.read_text(encoding='utf-8') != text:
                raise ValueError(f'Manifiesto de partición modificado: {path}')


def prepare_dataset(root, output, val_fraction=0.2, seed=42, *, videos_by_split=None,
                    development_splits=('train', 'val', 'test')):
    """Construir un dataset derivado, con secuencias completas si se especifican.

    Solo escribe dentro de output; nunca en root.

    Una preparación existente con configuración distinta no se sobrescribe.
    Cada muestra conserva source_split y rutas de origen en pairs.json.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    dev = root / 'RGBT-3M'
    if output == root or root in output.parents or output in root.parents:
        raise ValueError('La preparación debe estar fuera del árbol del dataset original')
    rows, seen = [], set()
    for source_split in ('train', 'test'):
        rgb_dir = dev / 'rgb' / source_split
        for rgb in sorted(rgb_dir.glob('video*_frame_*.jpg')):
            match = re.fullmatch(r'video(\d+)_frame_(\d+)', rgb.stem)
            if not match:
                raise ValueError(rgb)
            video = int(match.group(1))
            if video == 9 or rgb.stem in seen:
                raise ValueError(f'Fuga o duplicado: {rgb}')
            seen.add(rgb.stem)
            ir = dev / 'ir' / source_split / rgb.name
            label = dev / 'labels_all' / source_split / (rgb.stem + '.txt')
            for path in (rgb, ir, label):
                if not path.is_file():
                    raise FileNotFoundError(path)
            rows.append({'sample_id': rgb.stem, 'video_id': video,
                         'source_split': source_split,
                         'rgb': str(rgb), 'ir': str(ir), 'label_source': str(label)})
    videos = {r['video_id'] for r in rows}
    if len(rows) != 10460 or videos != {1, 2, 3, 4, 5, 8, 10}:
        raise ValueError(f'Inventario o split inválido: {len(rows)} pares, videos={videos}')
    if videos_by_split is None:
        rows, per_video = random_split_by_video(rows, val_fraction=val_fraction, seed=seed)
        split_config = {'strategy': 'random_frames_stratified_by_video',
                        'val_fraction': val_fraction, 'seed': seed, 'per_video_pairs': per_video,
                        'train_videos': sorted(videos), 'val_videos': sorted(videos),
                        'temporal_independence': False}
        splits = ('train', 'val')
    else:
        splits = development_splits
        rows = split_by_video(rows, videos_by_split, splits=splits)
        split_config = {'strategy': 'disjoint_videos', 'temporal_independence': True}
        split_config.update({f'{split}_videos': sorted(videos_by_split[split]) for split in splits})
    config = {'version': VERSION, 'root': str(root), **split_config, 'holdout_video': 9,
              'classes': list(NAMES.values()), 'normalization': 'uint8 -> float32/255 in trainer',
              'degenerate_boxes': 'drop_in_derived_labels_only',
              'duplicate_annotations': 'drop_in_derived_labels_only'}
    plan = []
    dropped, stats = [], {split: Counter() for split in splits}
    for row in rows:
        text, errors, counts = clean_label(Path(row['label_source']))
        dropped.extend(errors)
        stats[row['split']].update(counts)
        stats[row['split']]['pairs'] += 1
        plan.append((row, text))
    for split in stats:
        if not all(stats[split][name] for name in NAMES.values()):
            raise ValueError(f'{split} carece de alguna clase: {stats[split]}')
    fingerprint = hashlib.sha256(json.dumps({'config': config, 'plan': plan}, sort_keys=True).encode()).hexdigest()
    summary = dict(config, fingerprint=fingerprint, counts={k: dict(v) for k, v in stats.items()},
                   dropped_annotations=dropped)
    pairs = {row['sample_id']: row for row in rows}
    datasets = {
        experiment: {'path': str(output), **{split: f'images/{split}' for split in splits},
                     'names': NAMES, 'channels': channels,
                     'rgbt_pairs': str(output / 'pairs.json'), 'experiment': experiment}
        for experiment, channels in CHANNELS.items()
    }
    if output.exists():
        existing = output / 'preparation.json'
        if not existing.is_file() or json.loads(existing.read_text()).get('fingerprint') != fingerprint:
            raise FileExistsError(f'{output}: preparación diferente o incompleta; usa otra salida')
        for row, text in plan:
            image = output / 'images' / row['split'] / (row['sample_id'] + '.jpg')
            label = output / 'labels' / row['split'] / (row['sample_id'] + '.txt')
            if not image.is_file() or image.resolve() != Path(row['rgb']).resolve() or label.read_text() != text:
                raise ValueError(f'Preparación modificada: {row["sample_id"]}')
        if json.loads((output / 'pairs.json').read_text()) != pairs:
            raise ValueError(f'Manifiesto de pares modificado: {output}')
        for experiment, data in datasets.items():
            if yaml.safe_load((output / f'{experiment}.yaml').read_text()) != data:
                raise ValueError(f'Configuración {experiment} modificada: {output}')
        if videos_by_split is not None:
            write_split_manifests(output, rows, splits)
        return summary
    output.mkdir(parents=True)
    for split in stats:
        (output / 'images' / split).mkdir(parents=True)
        (output / 'labels' / split).mkdir(parents=True)
    for row, text in plan:
        (output / 'images' / row['split'] / (row['sample_id'] + '.jpg')).symlink_to(row['rgb'])
        (output / 'labels' / row['split'] / (row['sample_id'] + '.txt')).write_text(text)
    (output / 'pairs.json').write_text(json.dumps(pairs, indent=2))
    for experiment, data in datasets.items():
        (output / f'{experiment}.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    if videos_by_split is not None:
        write_split_manifests(output, rows, splits)
    (output / 'preparation.json').write_text(json.dumps(summary, indent=2))
    return summary


class PairedDataset(YOLODataset):
    """Ensambla modalidades ANTES de letterbox/aumentos para compartir geometría.

    A mantiene BGR hasta Format; C/D convierten RGB explícitamente porque Format
    solo invierte canales para imágenes de tres canales. Cache desactivada.
    """
    def __init__(self, *args, data=None, augmentation_profile='baseline', **kwargs):
        self.pairs = json.loads(Path(data['rgbt_pairs']).read_text())
        self.experiment = data['experiment']
        self.augmentation_profile = augmentation_profile
        if augmentation_profile != 'baseline' and (
            augmentation_profile != MODERATE_PROFILE or self.experiment != 'C'
        ):
            raise ValueError('El perfil RGB–térmico moderado requiere la entrada C de cuatro canales')
        kwargs['cache'] = False
        super().__init__(*args, data=data, **kwargs)

    def build_transforms(self, hyp=None):
        if self.augment and self.augmentation_profile == MODERATE_PROFILE:
            transforms = [ModerateRGBTAugment(self.imgsz)]
        else:
            transforms = [LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)]
        if self.augment:
            transforms.append(RandomFlip(p=hyp.fliplr, direction='horizontal'))
        transforms.append(Format(bbox_format='xywh', normalize=True, batch_idx=True, bgr=0.0))
        return Compose(transforms)

    def load_image(self, i, rect_mode=True):
        row = self.pairs[Path(self.im_files[i]).stem]
        if self.experiment == 'B':
            image = cv2.imread(row['ir'], cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(row['ir'])
            image = image[..., None]
        else:
            image = cv2.imread(row['rgb'], cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(row['rgb'])
            if self.experiment in ('C', 'D'):
                thermal = cv2.imread(row['ir'], cv2.IMREAD_GRAYSCALE)
                if thermal is None:
                    raise FileNotFoundError(row['ir'])
                if thermal.shape != image.shape[:2]:
                    raise ValueError('Modalidades con dimensiones distintas')
                thermal = thermal[..., None]
                if self.experiment == 'D':
                    thermal = np.repeat(thermal, 3, axis=2)
                image = np.concatenate((image[..., ::-1], thermal), axis=2)
        h, w = image.shape[:2]
        if rect_mode:
            ratio = self.imgsz / max(h, w)
            shape = min(math.ceil(w*ratio), self.imgsz), min(math.ceil(h*ratio), self.imgsz)
        else:
            shape = self.imgsz, self.imgsz
        if shape != (w, h):
            image = cv2.resize(image, shape, interpolation=cv2.INTER_LINEAR)
        if image.ndim == 2:
            image = image[..., None]
        return image, (h, w), image.shape[:2]


def dataset_config(yaml_path):
    data = yaml.safe_load(Path(yaml_path).read_text())
    data['nc'] = len(data['names'])
    return data


def build_dataset(yaml_path, split='train', imgsz=640, batch=2, augment=False, *, augmentation_profile='baseline'):
    data = dataset_config(yaml_path)
    if split not in ('train', 'val', 'test') or split not in data:
        raise ValueError(f'Partición de desarrollo no configurada: {split}')
    if augment and split == 'test':
        raise ValueError('El test de desarrollo se carga sin aumentos')
    cfg = get_cfg(overrides={'imgsz': imgsz, 'task': 'detect', **training_options()})
    return PairedDataset(img_path=str(Path(data['path']) / data[split]),
                         imgsz=imgsz, batch_size=batch, augment=augment, hyp=cfg,
                         rect=False, stride=32, pad=0.0, task='detect', data=data,
                         augmentation_profile=augmentation_profile)


def training_options():
    """Base común conservadora; sin HSV ni aumentos que traten T como color."""
    return dict(cache=False, rect=False, workers=0, plots=False,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0,
                mosaic=0.0, mixup=0.0, copy_paste=0.0, cutmix=0.0,
                degrees=0.0, translate=0.0, scale=0.0, shear=0.0,
                perspective=0.0, flipud=0.0, fliplr=0.5)


class FusionTrainer(DetectionTrainer):
    """Usar al entrenar las cuatro variantes para conservar la misma carga.

    Un YOLO.train(data='C.yaml') estándar leería solo el JPG RGB enlazado.
    Este trainer sustituye la carga tanto en train como en validación interna.
    La inicialización de canales preentrenados se define en la etapa de modelos.
    """
    augmentation_profile = 'baseline'

    def build_dataset(self, img_path, mode='train', batch=None):
        return PairedDataset(img_path=img_path, imgsz=self.args.imgsz,
                             batch_size=batch or self.args.batch, augment=mode == 'train',
                             hyp=copy(self.args), rect=False, stride=32,
                             pad=0.0, task='detect', data=self.data,
                             augmentation_profile=self.augmentation_profile if mode == 'train' else 'baseline')

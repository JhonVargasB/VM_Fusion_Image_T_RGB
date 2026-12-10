"""Ajuste fino de M6 sobre una exportación congelada de la revisión RGB-T."""

import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path

import torch
import yaml
from ultralytics.nn.tasks import load_checkpoint

from datos import NAMES, dataset_config
from experiments.train_mid_fusion_cpca import MODEL, environment, initial_weights, train_run
from experiments.train_transfer import SETTINGS, date_name, device_for, stage_lock
from src.augment import MODERATE_PROFILE
from src.mid_fusion_cpca_trainer import MidFusionCPCATrainer
from src.models.mid_fusion_cpca import ATTENTION
from src.thermal_profile_trainer import ThermalValidator
from src.thermal_profiles import ThermalProfile, process_batch
from src.train import PROJECT_DIR
from src.transfer_data import assert_development, digest, json_digest, smoke_subset


RUNS = PROJECT_DIR / 'runs/m6_reviewed'
WEIGHTS = PROJECT_DIR / 'modelos/m6_final.pt'


class PersonValidator(ThermalValidator):
    def get_stats(self):
        stats = super().get_stats()
        if self.training:
            stats['fitness'] = stats['metrics/person_ap50_95']
        return stats


class FirePersonValidator(ThermalValidator):
    def get_stats(self):
        stats = super().get_stats()
        if self.training:
            stats['fitness'] = stats['metrics/mAP50-95(B)']
        return stats


class ReviewedM6Trainer(MidFusionCPCATrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        # La pérdida almacenada en el checkpoint puede apuntar a otro dispositivo.
        model.criterion = None
        return model

    def get_validator(self):
        self.loss_names = ('box_loss', 'cls_loss', 'dfl_loss')
        if self.data['names'] == {0:'fire',1:'person'}:
            validator = FirePersonValidator
        else:
            validator = PersonValidator if self.report['profile'] == 'person' else ThermalValidator
        return validator(ThermalProfile('a0'), dataloader=self.test_loader,
                                save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.augmentation_profile == MODERATE_PROFILE:
            batch = process_batch(batch, ThermalProfile('a1'), training=True)
        return batch


def dataset_manifest(directory):
    pairs = json.loads((directory / 'pairs.json').read_text())
    assert_development(pairs)
    records = [json.loads(line) for line in (directory / 'manifest.jsonl').read_text().splitlines()]
    if len(records) != len(pairs) or {row['id'] for row in records} != set(pairs):
        raise ValueError('El manifiesto de revisión no coincide con los pares exportados')
    if any(row['split'] == 'train' and row['method'] != 'team_verified' for row in records):
        raise ValueError('Exporta el dataset con --verified-only')
    counts = Counter(row['split'] for row in pairs.values())
    videos = {split: sorted({r['video_id'] for r in pairs.values() if r['split'] == split})
              for split in ('train', 'val')}
    if counts['val'] != 1623 or videos['val'] != ['video1'] or not counts['train']:
        raise ValueError('Se requiere entrenamiento verificado y la validación completa del video 1')
    return {'counts': {split: {'pairs': count} for split, count in counts.items()},
            **{f'{split}_videos': names for split, names in videos.items()}}


def repeat_person_pairs(data, fingerprint, repeats):
    directory = data.parent
    target = RUNS / '_data' / f'{fingerprint[:20]}_person_x{repeats}'
    config_path = target / 'dataset.yaml'
    with stage_lock(target.parent, target.name):
        if config_path.is_file():
            return config_path

        cfg = dataset_config(data)
        pairs = json.loads((directory / 'pairs.json').read_text())
        records = [json.loads(line) for line in (directory / 'manifest.jsonl').read_text().splitlines()]
        repeated_pairs, repeated_records = {}, []
        person_id = next(str(cid) for cid, name in NAMES.items() if name == 'person')
        for row in records:
            sid, split = row['id'], row['split']
            label = directory / 'labels' / split / f'{sid}.txt'
            has_person = split == 'train' and any(
                line.split()[0] == person_id for line in label.read_text().splitlines() if line.strip()
            )
            for index in range(repeats if has_person else 1):
                key = f'{sid}__person_{index}' if index else sid
                pair = pairs[sid]
                image = target / 'images' / split / (key + Path(pair['rgb']).suffix)
                annotation = target / 'labels' / split / f'{key}.txt'
                for link, source in ((image, Path(pair['rgb'])), (annotation, label)):
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.is_symlink():
                        link.symlink_to(source.resolve(strict=True))
                    elif link.resolve(strict=True) != source.resolve(strict=True):
                        raise ValueError(f'Enlace inesperado en {link}')
                repeated_pairs[key] = {**pair, 'label_source': str(annotation)}
                repeated_records.append({**row, 'id': key, 'sample_source': sid,
                                         'derived_label': str(annotation.relative_to(target))})
        (target / 'pairs.json').write_text(json.dumps(repeated_pairs, indent=2))
        (target / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in repeated_records))
        cfg.update(path=str(target), rgbt_pairs=str(target / 'pairs.json'))
        config_path.write_text(yaml.safe_dump(cfg))
    return config_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path, help='dataset.yaml de la exportación verificada')
    parser.add_argument('--profile', choices=('control', 'aug', 'person'), required=True)
    parser.add_argument('--person-repeats', type=int, default=3, help='Visitas por época para cada par con persona')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--device', default='0')
    parser.add_argument('--lr', type=float, help='Tasa de aprendizaje inicial')
    parser.add_argument('--weights', type=Path)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--fresh-coco', action='store_true', help='Construir M6 a partir de YOLO11n COCO')
    initialization.add_argument('--continue-holdout', action='store_true', help='Usar pesos de una corrida que reservó el mismo video')
    parser.add_argument('--smoke', action='store_true', help='Un paso de optimización y validación sobre una sonda')
    args = parser.parse_args()
    if args.profile == 'person' and args.person_repeats < 2:
        parser.error('--person-repeats debe ser al menos 2 con el perfil person')
    if args.continue_holdout and not args.weights:
        parser.error('--continue-holdout requiere --weights')
    if args.lr is not None and not 0 < args.lr < 1:
        parser.error('--lr debe estar entre 0 y 1')
    if args.epochs < 1:
        parser.error('Las épocas deben ser positivas')

    try:
        data = args.dataset.resolve(strict=True)
        directory = data.parent
        names = dataset_config(data)['names']
        manifest = dataset_manifest(directory)
        holdout_file = directory / 'holdout.json'
        holdout = json.loads(holdout_file.read_text()) if holdout_file.is_file() else None
        if holdout:
            reserved = str(holdout['video'])
            pairs = json.loads((directory / 'pairs.json').read_text())
            if any(row['dataset'] == 'rgbt3m' and str(row['video_id']) in (reserved, 'video'+reserved)
                   for row in pairs.values()):
                raise ValueError('El video reservado aparece en el dataset de desarrollo')
            if not (args.fresh_coco or args.continue_holdout):
                raise ValueError('Usa --fresh-coco o --continue-holdout para preservar el video reservado')
        elif args.continue_holdout:
            raise ValueError('El dataset no declara un video reservado')
        fingerprint = json_digest({name: digest(directory / name) for name in
                                   (data.name, 'pairs.json', 'manifest.jsonl')})
        source_fingerprint = fingerprint
        if args.profile == 'person':
            data = repeat_person_pairs(data, source_fingerprint, args.person_repeats)
            directory = data.parent
            manifest = dataset_manifest(directory)
            fingerprint = json_digest({name: digest(directory / name) for name in
                                       (data.name, 'pairs.json', 'manifest.jsonl')})
        if args.fresh_coco:
            weights = initial_weights(args.weights)
        else:
            weights = (args.weights or WEIGHTS).resolve(strict=True)
            model, state = load_checkpoint(weights)
            if model.yaml.get('rgbt_attention') != ATTENTION:
                raise ValueError('El checkpoint de inicio debe ser M6 con CPCA')
            if args.continue_holdout:
                origin=weights.parent.parent
                previous=json.loads((origin/'stage.json').read_text())
                if (origin.parent!=RUNS or not (origin/'complete.json').is_file()
                        or (previous.get('holdout') or {}).get('video')!=holdout['video']
                        or previous.get('initialization') not in ('coco','holdout_checkpoint')
                        or previous.get('transfer_key')!=state.get('transfer_key')):
                    raise ValueError('El checkpoint no acredita que mantuvo fuera el mismo video')
            del model, state
        device = device_for(args.device)
        settings = {**SETTINGS, 'epochs': 1 if args.smoke else args.epochs, 'lr0': args.lr if args.lr is not None else (.001 if args.fresh_coco else .0003),
                    'fliplr': .5 if args.profile != 'control' else 0.}
        config = {'model': {**MODEL, 'classes':list(names.values())}, 'settings': settings, 'save_all': not args.smoke,
                  'augmentation': MODERATE_PROFILE if args.profile != 'control' else 'baseline',
                  'thermal_train': 'a1' if args.profile != 'control' else 'a0'}
        report = {'variant': RUNS.name, 'stage': 'smoke_test' if args.smoke else 'train',
                  'profile': args.profile, 'holdout': holdout,
                  'initialization': ('coco' if args.fresh_coco else
                                     'holdout_checkpoint' if args.continue_holdout else 'm6_checkpoint'),
                  'configuration': config, 'dataset_fingerprint': fingerprint,
                  'source_dataset_fingerprint': source_fingerprint, 'dataset': str(data), 'source_checkpoint': str(weights), 'source_sha256': digest(weights),
                  'checkpoint_selection': ('video1_fire_person_map50_95' if names == {0:'fire',1:'person'} else
                                           'video1_person_ap50_95' if args.profile == 'person' else 'video1_fire_ap50_95'),
                  'software': environment(('experiments/train_m6_reviewed.py',)),
                  'device': str(device),
                  'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
        if args.profile == 'person':
            report['person_repeats'] = args.person_repeats
        report['transfer_key'] = json_digest(report)
        if args.smoke:
            with stage_lock(RUNS / '_data', fingerprint[:20]):
                subset = smoke_subset(directory, RUNS / '_data' / fingerprint[:20], 'rgbt3m', names=names)
            data = subset / 'transfer.yaml'
            manifest = json.loads((subset / 'preparation.json').read_text())
        label = 'smoke' if args.smoke else 'train'
        target = RUNS / f'{label}_{args.profile}_{date_name()}'
        train_run(target, data, manifest, report, device, smoke=args.smoke, trainer_type=ReviewedM6Trainer)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

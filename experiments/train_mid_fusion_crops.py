"""Piloto M5 con recortes RGB-T sincronizados de fuego pequeño durante entrenamiento."""

import argparse
import json
from pathlib import Path

import torch
from ultralytics.nn.tasks import load_checkpoint

from experiments.train_mid_fusion_cpca import MODEL, environment, initial_weights, train_run
from experiments.train_transfer import SETTINGS, date_name, device_for, load_dataset_stage, stage_lock
from src.mid_fusion_trainer import MidFusionTrainer
from src.small_fire_crops import crop_smoke_subset, prepare_crop_view
from src.train import PROJECT_DIR
from src.transfer_data import digest, json_digest
from src.transfer_trainer import write_json


RUNS = PROJECT_DIR/'runs/m5_mf_small_fire_crops'
DATA = PROJECT_DIR/'artifacts/prepared_small_fire_crops'
CROP_SOURCE = 'src/small_fire_crops.py'


def summarize_by_video(target, data):
    import csv
    from collections import Counter, defaultdict

    pairs = json.loads((data.parent/'pairs.json').read_text())
    results = defaultdict(Counter)
    with (target/'detection_errors.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            video = pairs[row.pop('sample')]['video_id']
            results[video].update({key: int(value) for key, value in row.items()})
            results[video]['frames'] += 1
    for values in results.values():
        for name in ('fire', 'smoke', 'person'):
            tp, fn = values[f'{name}_tp'], values[f'{name}_fn']
            values[f'{name}_recall'] = tp/(tp+fn) if tp+fn else None
    write_json(target/'validation_by_video_conf025.json', {'confidence': .25, 'iou': .5, 'videos': results})


def run(args):
    device = device_for(args.device)
    source, _, base_fingerprint, _ = load_dataset_stage('rgbt3m')
    env = environment((CROP_SOURCE, 'experiments/train_mid_fusion_crops.py'))
    resume = args.resume.expanduser().resolve() if args.resume else None
    smoke = args.epochs is None and resume is None
    if resume is None:
        target = RUNS/(('smoke_test_' if smoke else 'train_') + date_name())
        fraction = 0.25 if args.crop_fraction is None else args.crop_fraction
        val_videos = sorted(set(args.val_videos or [1]))
    else:
        target = resume.parent.parent
        if target.parent != RUNS or resume != target/'weights/last.pt' or (target/'complete.json').exists():
            raise ValueError('Indica weights/last.pt de un piloto de recortes interrumpido')
        report = json.loads((target/'stage.json').read_text())
        fraction = report['crop_recipe']['fraction']
        val_videos = report['crop_recipe']['val_videos']
    seed = SETTINGS['seed']
    dataset_key = json_digest([base_fingerprint, fraction, val_videos, seed, digest(PROJECT_DIR/CROP_SOURCE)])
    with stage_lock(DATA, dataset_key):
        data, fingerprint, manifest = prepare_crop_view(
            source, DATA/dataset_key, base_fingerprint, fraction=fraction, seed=seed, val_videos=val_videos,
        )
    print(f"Vista de entrenamiento · {manifest['cropped_train_pairs']} recortes y "
          f"{manifest['full_train_pairs']} fotogramas completos · validación {manifest['val_videos']}", flush=True)
    if resume is None:
        weights = initial_weights(args.weights)
        m5 = {key: value for key, value in MODEL.items() if key != 'attention'}
        cfg = {'model': m5, 'settings': {**SETTINGS, 'epochs': args.epochs or 1, 'lr0': .001},
               'augmentation': 'baseline'}
        report = {'variant': RUNS.name, 'stage': 'smoke_test' if smoke else 'train', 'configuration': cfg,
                  'dataset_fingerprint': fingerprint, 'crop_recipe': manifest['settings'],
                  'crop_counts': manifest['crops_by_video'], 'source_checkpoint': str(weights),
                  'source_sha256': digest(weights), 'software': env, 'device': str(device),
                  'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
        report['transfer_key'] = json_digest(report)
    else:
        if (report['dataset_fingerprint'] != fingerprint or report['software'] != env
                or report['device'] != str(device)):
            raise ValueError('El dataset, código, entorno o dispositivo cambió desde el piloto')
        report['resume_checkpoint_sha256'] = digest(resume)
        _, state = load_checkpoint(resume)
        if (state.get('transfer_key') != report['transfer_key']
                or not 0 < state['epoch'] + 1 < report['configuration']['settings']['epochs']):
            raise ValueError('El checkpoint ya llegó a la última época o pertenece a otra corrida')
        del state
    if smoke:
        with stage_lock(RUNS/'_data', dataset_key):
            subset = crop_smoke_subset(data.parent, RUNS/'_data'/dataset_key)
        data = subset/'transfer.yaml'
        manifest = json.loads((subset/'preparation.json').read_text())
    train_run(target, data, manifest, report, device, smoke=smoke, resume=resume, trainer_type=MidFusionTrainer)
    if not smoke:
        summarize_by_video(target, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--epochs', type=int, help='Épocas del piloto. Omitir para una prueba de un paso.')
    action.add_argument('--resume', type=Path, help='Continuar con weights/last.pt.')
    parser.add_argument('--crop-fraction', type=float, help='Máximo de pares recortados por video. Por defecto, 0.25.')
    parser.add_argument('--val-videos', nargs='+', type=int, help='Videos completos para validación. Por defecto, 1.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs <= 0:
        parser.error('--epochs debe ser positivo')
    if args.crop_fraction is not None and not 0 <= args.crop_fraction <= .5:
        parser.error('--crop-fraction debe estar entre 0 y 0.5')
    if args.resume is not None and (args.crop_fraction is not None or args.val_videos is not None or args.weights):
        parser.error('La receta y los pesos se recuperan de la corrida al reanudar')
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

"""M5 con RGB-T intermedio en P2 sobre el reparto de transferencia de RGBT-3M."""

import argparse
import json
from pathlib import Path

import torch
from ultralytics.nn.tasks import load_checkpoint
import yaml

from datos import training_options
from experiments.train_transfer import SETTINGS, date_name, device_for, load_dataset_stage, software, stage_lock
from src.augment import MODERATE_PROFILE
from src.mid_fusion_data import prepare_fire_person
from src.mid_fusion_trainer import MidFusionTrainer
from src.models.mid_fusion import FUSION
from src.train import PROJECT_DIR
from src.transfer_data import digest, json_digest, smoke_subset
from src.transfer_trainer import write_json


RUNS = PROJECT_DIR / 'runs/m5_mf_concat'
FIRE_PERSON_RUNS = PROJECT_DIR / 'runs/m5_mf_concat_fire_person'


def run(args):
    device = device_for(args.device)
    directory, data, fingerprint, manifest = load_dataset_stage('rgbt3m')
    config_path = PROJECT_DIR / 'configs/models/m5_mf_concat.yaml'
    config = yaml.safe_load(config_path.read_text())
    if config != {'model': 'yolo11n', 'dataset': 'C', 'channels': 4, 'fusion': FUSION}:
        raise ValueError('La configuración no corresponde a M5')
    resume = args.resume.expanduser().resolve() if args.resume else None
    smoke = args.epochs is None and resume is None
    fire_person = args.fire_person or (resume is not None and resume.parents[2] == FIRE_PERSON_RUNS)
    runs = FIRE_PERSON_RUNS if fire_person else RUNS
    environment = software()
    paths = [Path(__file__).resolve(), config_path, PROJECT_DIR/'src/models/mid_fusion.py',
             PROJECT_DIR/'src/mid_fusion_trainer.py']
    if fire_person:
        paths.append(PROJECT_DIR/'src/mid_fusion_data.py')
    environment['mid_fusion_sha256'] = json_digest({
        str(path.relative_to(PROJECT_DIR)): digest(path) for path in paths
    })
    if smoke:
        with stage_lock(RUNS/'_data', fingerprint[:20]):
            directory = smoke_subset(directory, RUNS/'_data'/fingerprint[:20], 'rgbt3m')
        data = directory/'transfer.yaml'
        manifest = json.loads((directory/'preparation.json').read_text())
    if fire_person:
        parent = runs/'_data' if smoke else PROJECT_DIR/'artifacts/prepared_transfer_fire_person'
        with stage_lock(parent, fingerprint):
            directory, data, fingerprint, manifest = prepare_fire_person(
                directory, parent/fingerprint, fingerprint, manifest,
            )
    if resume:
        target = resume.parents[1]
        if target.parent != runs or resume != target/'weights/last.pt' or (target/'complete.json').exists():
            raise ValueError('Indica last.pt de una corrida M5 interrumpida')
        report = json.loads((target/'stage.json').read_text())
        settings = report['configuration']['settings']
        if (report['dataset_fingerprint'] != fingerprint or report['software'] != environment
                or report['device'] != str(device)):
            raise ValueError('El dataset, código, entorno o dispositivo cambió desde la corrida M5')
        _, state = load_checkpoint(resume)
        if state.get('transfer_key') != report['transfer_key'] or not 0 < state['epoch']+1 < settings['epochs']:
            raise ValueError('El checkpoint ya alcanzó el máximo de épocas o no pertenece a la corrida')
        del state
        weights = Path(report['source_checkpoint'])
    else:
        weights = (args.weights or PROJECT_DIR/'yolo11n.pt').expanduser().resolve()
        if args.weights is None and not weights.is_file():
            weights = Path.home()/'yolo11n.pt'
        if not weights.is_file() or weights.suffix != '.pt':
            raise ValueError('Indica el checkpoint YOLO11n COCO local mediante --weights')
        initial, _ = load_checkpoint(weights)
        if initial.model[0].conv.in_channels != 3 or len(initial.names) != 80 or initial.names[0] != 'person':
            raise ValueError('La referencia M5 requiere el YOLO11n RGB de COCO')
        del initial
        settings = {**SETTINGS, 'epochs': args.epochs or 1, 'lr0': args.lr, 'augmentation': args.augmentation}
        target = runs / (('smoke_test_' if smoke else 'train_') + date_name())
        report = {'variant': runs.name, 'stage': 'smoke_test' if smoke else 'train',
                  'configuration': {'model': config, 'settings': settings},
                  'dataset_fingerprint': fingerprint, 'source_checkpoint': str(weights),
                  'source_sha256': digest(weights), 'device': str(device),
                  'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  'software': environment}
        report['transfer_key'] = json_digest(report)

    with stage_lock(runs, target.name):
        if not resume:
            target.mkdir()
            write_json(target/'stage.json', report)
        overrides = {**training_options(), **SETTINGS, 'data': str(data), 'model': 'yolo11n.yaml',
                     'pretrained': str(weights), 'epochs': settings['epochs'], 'lr0': settings['lr0'],
                     'device': str(device.index) if device.type == 'cuda' else 'cpu',
                     'project': str(runs), 'name': target.name, 'exist_ok': True,
                     'save': not smoke, 'plots': not smoke}
        if resume:
            overrides['resume'] = str(resume)
        trainer = MidFusionTrainer(overrides=overrides, manifest=manifest, metadata=report, smoke_only=smoke,
                                   diagnostic_only=False, augmentation_profile=settings['augmentation'])
        trainer.train()
        if smoke or trainer.budget['epochs_completed'] == settings['epochs']:
            write_json(target/'complete.json', {'budget': trainer.budget, 'transfer_key': report['transfer_key'],
                                                 'checkpoint_sha256': digest(trainer.last)})
        else:
            raise RuntimeError('La corrida M5 se interrumpió; reanuda desde weights/last.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--epochs', type=int, help='Activar entrenamiento. Omitir para una prueba de un paso.')
    mode.add_argument('--resume', type=Path, help='Checkpoint last.pt de M5 para continuar.')
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--device', default='0')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--augmentation', choices=['baseline', MODERATE_PROFILE], default='baseline')
    parser.add_argument('--fire-person', action='store_true',
                        help='Entrenar exclusivamente fuego y persona con los mismos pares RGB-T.')
    args = parser.parse_args()
    if (args.epochs is not None and args.epochs <= 0) or not 0 < args.lr < float('inf'):
        parser.error('Las épocas y la tasa de aprendizaje deben ser positivas')
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

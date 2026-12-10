"""M6 con fusión RGB-T por concatenación en P2 y un bloque CPCA en P3."""

import argparse
import json
from pathlib import Path

import torch
from ultralytics.nn.tasks import load_checkpoint

from datos import training_options
from experiments.train_transfer import SETTINGS, date_name, device_for, load_dataset_stage, software, stage_lock
from src.mid_fusion_cpca_trainer import MidFusionCPCATrainer
from src.models.mid_fusion import FUSION
from src.models.mid_fusion_cpca import ATTENTION
from src.train import PROJECT_DIR
from src.transfer_data import digest, json_digest, smoke_subset
from src.transfer_trainer import write_json


RUNS = PROJECT_DIR/'runs/m6_mf_cpca'
MODEL = {'model': 'yolo11n', 'dataset': 'C', 'channels': 4, 'fusion': FUSION, 'attention': ATTENTION}


def environment(extra_paths=()):
    paths = ('experiments/train_mid_fusion_cpca.py', 'src/mid_fusion_cpca_trainer.py',
             'src/mid_fusion_trainer.py', 'src/models/mid_fusion_cpca.py', 'src/models/mid_fusion.py',
             *extra_paths)
    return {**software(), 'mid_fusion_cpca_sha256': json_digest({p: digest(PROJECT_DIR/p) for p in paths})}


def initial_weights(value):
    weights = value.expanduser().resolve() if value is not None else PROJECT_DIR/'yolo11n.pt'
    if value is None and not weights.is_file():
        weights = Path.home()/'yolo11n.pt'
    if not weights.is_file() or weights.suffix != '.pt':
        raise ValueError('Indica el checkpoint YOLO11n COCO local mediante --weights')
    model, _ = load_checkpoint(weights)
    first = getattr(model.model[0], 'conv', None)
    if first is None or first.in_channels != 3 or len(model.names) != 80 or model.names[0] != 'person':
        raise ValueError('El experimento requiere el YOLO11n RGB de COCO')
    return weights


def train_run(target, data, manifest, report, device, *, smoke, resume=None,
              trainer_type=MidFusionCPCATrainer):
    with stage_lock(target.parent, target.name):
        if resume is None:
            target.mkdir()
            write_json(target/'stage.json', report)
        elif (target/'complete.json').exists() or digest(resume) != report['resume_checkpoint_sha256']:
            raise ValueError('El checkpoint cambió o la corrida ya terminó')
        cfg = report['configuration']
        overrides = {**training_options(), **cfg['settings'], 'data': str(data), 'model': 'yolo11n.yaml',
                     'pretrained': report['source_checkpoint'], 'device': str(device.index) if device.type == 'cuda' else 'cpu',
                     'project': str(target.parent), 'name': target.name, 'exist_ok': True,
                     'save': not smoke, 'plots': not smoke}
        if resume is not None:
            overrides['resume'] = str(resume)
        trainer = trainer_type(overrides=overrides, manifest=manifest, metadata=report,
                               smoke_only=smoke, diagnostic_only=False, augmentation_profile=cfg['augmentation'])
        trainer.train()
        if not smoke and trainer.budget['epochs_completed'] != cfg['settings']['epochs']:
            raise RuntimeError('La corrida se interrumpió. Reanuda desde weights/last.pt')
        write_json(target/'complete.json', {'budget': trainer.budget, 'transfer_key': report['transfer_key'],
                                             'checkpoint_sha256': digest(trainer.last)})


def run(args, *, runs=RUNS, model=MODEL, trainer_type=MidFusionCPCATrainer, extra_paths=()):
    device = device_for(args.device)
    directory, data, fingerprint, manifest = load_dataset_stage('rgbt3m')
    env = environment(extra_paths)
    resume = args.resume.expanduser().resolve() if args.resume else None
    smoke = args.epochs is None and resume is None
    if resume is None:
        weights = initial_weights(args.weights)
        target = runs/(('smoke_test_' if smoke else 'train_') + date_name())
        config = {'model': model, 'settings': {**SETTINGS, 'epochs': args.epochs or 1, 'lr0': .001},
                  'augmentation': 'baseline', 'save_all': args.save_all}
        report = {'variant': runs.name, 'stage': 'smoke_test' if smoke else 'train',
                  'configuration': config, 'dataset_fingerprint': fingerprint,
                  'source_checkpoint': str(weights), 'source_sha256': digest(weights),
                  'software': env, 'device': str(device),
                  'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
        report['transfer_key'] = json_digest(report)
    else:
        target = resume.parent.parent
        if target.parent != runs or resume != target/'weights/last.pt' or (target/'complete.json').exists():
            raise ValueError(f'Indica weights/last.pt de una corrida interrumpida en {runs.name}')
        report = json.loads((target/'stage.json').read_text())
        if (report['configuration']['model'] != model or report['dataset_fingerprint'] != fingerprint or report['software'] != env
                or report['device'] != str(device)):
            raise ValueError('Cambió la arquitectura, el dataset, el código, el entorno o el dispositivo')
        report['resume_checkpoint_sha256'] = digest(resume)
        _, state = load_checkpoint(resume)
        if (state.get('transfer_key') != report['transfer_key']
                or not 0 < state['epoch']+1 < report['configuration']['settings']['epochs']):
            raise ValueError('El checkpoint llegó a su última época o pertenece a otra corrida')
        del state
    if smoke:
        with stage_lock(runs/'_data', fingerprint[:20]):
            subset = smoke_subset(directory, runs/'_data'/fingerprint[:20], 'rgbt3m')
        data = subset/'transfer.yaml'
        manifest = json.loads((subset/'preparation.json').read_text())
    train_run(target, data, manifest, report, device, smoke=smoke, resume=resume, trainer_type=trainer_type)


def main(*, description=__doc__, runs=RUNS, model=MODEL, trainer_type=MidFusionCPCATrainer, extra_paths=()):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--epochs', type=int, help='Épocas de entrenamiento. Omitir para un paso de comprobación.')
    mode.add_argument('--resume', type=Path, help='Continuar usando weights/last.pt de una corrida interrumpida.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--weights', type=Path, help='Pesos COCO locales para inicializar.')
    parser.add_argument('--save-all', action='store_true', help='Conservar el checkpoint completo de cada época.')
    args = parser.parse_args()
    if args.epochs is not None and args.epochs <= 0:
        parser.error('Las épocas deben ser positivas')
    if (args.resume and args.weights) or (args.save_all and args.epochs is None):
        parser.error('--save-all acompaña a --epochs y los pesos se eligen al iniciar la corrida')
    try:
        run(args, runs=runs, model=model, trainer_type=trainer_type, extra_paths=extra_paths)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

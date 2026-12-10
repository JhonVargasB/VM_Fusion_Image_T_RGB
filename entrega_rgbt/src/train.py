"""Puntos de entrada de los experimentos y configuración común."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform


PROJECT_DIR = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 640
BATCH_SIZE = 2
SEED = 42


def experiment_config(variant):
    import yaml

    from datos import NAMES, dataset_config

    model_path = PROJECT_DIR / 'configs' / 'models' / f'{variant}.yaml'
    model = yaml.safe_load(model_path.read_text(encoding='utf-8'))
    split_path = PROJECT_DIR / 'configs' / 'split_by_video.json'
    split = json.loads(split_path.read_text(encoding='utf-8'))
    prepared = PROJECT_DIR / split['output_directory']
    summary_path = prepared / 'preparation.json'
    if not summary_path.is_file():
        raise FileNotFoundError('Ejecuta la preparación del dataset en VM_Project.ipynb')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    for name, videos in split['videos_by_split'].items():
        if summary[f'{name}_videos'] != sorted(videos) or split['holdout_video'] in videos:
            raise ValueError('La preparación no coincide con la división por videos')

    data_path = prepared / f"{model['dataset']}.yaml"
    data = dataset_config(data_path)
    if data['experiment'] != model['dataset'] or data['channels'] != model['channels'] or data['names'] != NAMES:
        raise ValueError(f'{model_path.name}: canales, modalidad o clases incompatibles con {data_path.name}')
    return model, data_path, summary


# La prueba breve y el entrenamiento construyen el mismo modelo.
def main(variant, *, attention=None):
    parser = argparse.ArgumentParser(description=f'{variant} · YOLO11n y prueba del primer paso')
    parser.add_argument('--epochs', type=int, help='Activar el entrenamiento durante N épocas')
    parser.add_argument('--batch', type=int, default=BATCH_SIZE, help='Tamaño de lote (por defecto: 2)')
    parser.add_argument('--device', type=int, default=0, help='Índice de la GPU CUDA (por defecto: 0)')
    parser.add_argument('--weights', type=Path, help='Checkpoint RGB local yolo11n.pt')
    parser.add_argument('--augmentation', choices=('baseline', 'rgbt-moderate'), default='baseline',
                        help='Perfil de aumentos de entrenamiento (rgbt-moderate para M2)')
    parser.add_argument('--train-metrics-every', type=int, default=0, metavar='N',
                        help='Medir precisión, recall y mAP en train cada N épocas (0: desactivado)')
    args = parser.parse_args()
    if args.batch < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error('--batch y --epochs deben ser positivos')
    if args.device < 0:
        parser.error('--device debe ser un índice de GPU CUDA no negativo')
    if args.train_metrics_every < 0:
        parser.error('--train-metrics-every debe ser no negativo')
    if args.train_metrics_every and args.epochs is None:
        parser.error('--train-metrics-every requiere --epochs')
    if args.augmentation != 'baseline' and variant != 'm2_ef4':
        parser.error('El perfil rgbt-moderate está disponible en el experimento M2')

    import torch

    if not torch.cuda.is_available():
        parser.exit(1, f'Aviso ({variant}): CUDA no está disponible para PyTorch. Corrida cancelada.\n')
    if args.device >= torch.cuda.device_count():
        parser.exit(1, f'Aviso ({variant}): la GPU CUDA {args.device} no está disponible. Corrida cancelada.\n')

    default_weights = PROJECT_DIR / 'yolo11n.pt'
    if not default_weights.is_file():
        default_weights = Path.home() / 'yolo11n.pt'
    weights = (args.weights or default_weights).expanduser().resolve()
    if not weights.is_file() or weights.suffix != '.pt':
        parser.error(f'Indica un checkpoint YOLO11n RGB local con --weights: {weights}')

    import ultralytics

    from datos import training_options
    from src.augment import MODERATE_PROFILE, MODERATE_SETTINGS
    from src.baseline import BaselineTrainer, SmokeStepComplete

    model, data_path, summary = experiment_config(variant)
    if model['model'] != 'yolo11n' or model['attention'] != attention:
        parser.error('El YAML no coincide con la arquitectura de este experimento')
    smoke_only = args.epochs is None
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    stage = 'smoke_test' if smoke_only else 'train'
    moderate = args.augmentation == MODERATE_PROFILE
    metadata = {
        'variant': variant,
        'stage': stage,
        'model_config': model,
        'dataset_fingerprint': summary['fingerprint'],
        'checkpoint': str(weights),
        'checkpoint_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
        'seed': SEED,
        'train_metrics_every': args.train_metrics_every,
        'augmentation_profile': args.augmentation,
        'augmentation_settings': {**(MODERATE_SETTINGS if moderate else {}), 'fliplr': training_options()['fliplr']},
        'python': platform.python_version(),
        'torch': torch.__version__,
        'ultralytics': ultralytics.__version__,
        'cuda_build': torch.version.cuda,
    }
    overrides = {
        **training_options(),
        'model': 'yolo11n.yaml',
        'data': str(data_path),
        'pretrained': str(weights),
        'imgsz': IMAGE_SIZE,
        'batch': args.batch,
        'device': str(args.device),
        'epochs': args.epochs if args.epochs is not None else 1,
        'project': str(PROJECT_DIR / 'runs' / variant),
        'name': f'{stage}_{timestamp}' + ('_rgbt_moderate' if moderate else ''),
        'seed': SEED,
        'deterministic': True,
        'amp': False,
        'save': not smoke_only,
        'optimizer': 'SGD',
        'lr0': 0.001,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'nbs': args.batch,
        'warmup_epochs': 0,
        'patience': 30,
    }
    trainer = BaselineTrainer(
        overrides=overrides, manifest=summary, metadata=metadata, smoke_only=smoke_only,
        attention=attention, train_metrics_every=args.train_metrics_every, augmentation_profile=args.augmentation,
    )
    try:
        trainer.train()
    except SmokeStepComplete:
        print('Prueba terminada tras un paso del optimizador.')
    if not trainer.first_step_verified:
        raise RuntimeError('La corrida terminó sin verificar el primer paso')

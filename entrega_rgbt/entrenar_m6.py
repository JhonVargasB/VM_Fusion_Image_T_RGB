"""Entrena YOLO11n RGB–T con fusión intermedia y CPCA para fuego y persona."""

import argparse
import json
from pathlib import Path

import torch

from datos import dataset_config
from experiments.train_m6_reviewed import ReviewedM6Trainer, dataset_manifest
from experiments.train_mid_fusion_cpca import MODEL, environment, initial_weights, train_run
from experiments.train_transfer import SETTINGS, date_name, device_for
from src.augment import MODERATE_PROFILE
from src.transfer_data import digest, json_digest, smoke_subset


CLASES = {0: 'fire', 1: 'person'}
SALIDAS = Path(__file__).resolve().parent / 'runs' / 'm6_reviewed'


def entrenar(dataset, pesos_coco, epocas, gpu, prueba_corta):
    # 1. Cargar el reparto verificado. El cargador combina R, G, B y T.
    # El video 1 completo se usa para validar durante el entrenamiento.
    dataset = dataset.resolve(strict=True)
    if dataset_config(dataset)['names'] != CLASES:
        raise ValueError('El dataset debe usar las clases 0=fire y 1=person.')
    particion = dataset_manifest(dataset.parent)
    huella = json_digest({nombre: digest(dataset.parent / nombre)
                          for nombre in (dataset.name, 'pairs.json', 'manifest.jsonl')})

    # 2. Inicializar el M6 desde YOLO11n preentrenado en COCO.
    # ReviewedM6Trainer construye dos ramas, RGB y térmica. En P2 concatena
    # y proyecta sus mapas. En P3 añade CPCA. La cabeza predice en P3, P4 y P5.
    pesos = initial_weights(pesos_coco)
    dispositivo = device_for(gpu)

    # 3. Configurar la corrida original: 640 píxeles, batch 2, SGD y 10 épocas.
    # Los aumentos geométricos comparten escala, desplazamiento y volteo entre
    # RGB, térmica y cajas. El cambio fotométrico se aplica por modalidad.
    configuracion = {
        'model': {**MODEL, 'classes': list(CLASES.values())},
        'settings': {**SETTINGS, 'epochs': 1 if prueba_corta else epocas,
                     'lr0': 0.001, 'fliplr': 0.5},
        'augmentation': MODERATE_PROFILE,
        'thermal_train': 'a1',
        'save_all': not prueba_corta,
    }
    reporte = {
        'variant': SALIDAS.name,
        'stage': 'smoke_test' if prueba_corta else 'train',
        'profile': 'aug',
        'initialization': 'coco',
        'configuration': configuracion,
        'dataset': str(dataset),
        'dataset_fingerprint': huella,
        'source_dataset_fingerprint': huella,
        'source_checkpoint': str(pesos),
        'source_sha256': digest(pesos),
        'checkpoint_selection': 'video1_fire_person_map50_95',
        'software': environment(('entrenar_m6.py', 'experiments/train_m6_reviewed.py')),
        'device': str(dispositivo),
        'gpu': torch.cuda.get_device_name(dispositivo) if dispositivo.type == 'cuda' else None,
    }
    reporte['transfer_key'] = json_digest(reporte)
    prefijo = 'smoke_presentacion' if prueba_corta else 'train_presentacion'
    destino = SALIDAS / f'{prefijo}_{date_name()}'
    if prueba_corta:
        muestra = smoke_subset(dataset.parent, SALIDAS / '_data' / destino.name, 'rgbt3m', names=CLASES)
        dataset = muestra / 'transfer.yaml'
        particion = json.loads((muestra / 'preparation.json').read_text())

    # 4. Entrenar con el motor usado en el proyecto. Este calcula las pérdidas,
    # actualiza los pesos y valida sin aumentos en cada época.
    # Guarda los checkpoints por época, last.pt y best.pt por mAP50–95.
    train_run(destino, dataset, particion, reporte, dispositivo,
              smoke=prueba_corta, trainer_type=ReviewedM6Trainer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True, help='Checkpoint YOLO11n de COCO')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--device', default='0', help='Índice CUDA o cpu')
    parser.add_argument('--smoke', action='store_true', help='Comprobar un paso de entrenamiento')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Las épocas deben ser positivas.')
    try:
        entrenar(args.dataset, args.weights, args.epochs, args.device, args.smoke)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

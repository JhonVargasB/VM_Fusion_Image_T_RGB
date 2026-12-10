"""Entrena YOLO11n RGB–T con fusión intermedia y CPCA para fuego y persona."""

from pathlib import Path

import torch

from datos import dataset_config
from experiments.train_m6_reviewed import ReviewedM6Trainer, dataset_manifest
from experiments.train_mid_fusion_cpca import MODEL, environment, initial_weights, train_run
from experiments.train_transfer import SETTINGS, date_name, device_for
from src.augment import MODERATE_PROFILE
from src.transfer_data import digest, json_digest


CLASES = {0: 'fire', 1: 'person'}
RAIZ = Path(__file__).resolve().parent
DATASET = RAIZ / 'salidas/datos_final/dataset.yaml'
PESOS_COCO = RAIZ / 'yolo11n.pt'
SALIDAS = RAIZ / 'runs/m6_reviewed'


def entrenar():
    # 1. Cargar el reparto verificado. El cargador combina R, G, B y T.
    # El video 1 completo se usa para validar durante el entrenamiento.
    dataset = DATASET.resolve(strict=True)
    if dataset_config(dataset)['names'] != CLASES:
        raise ValueError('El dataset debe usar las clases 0=fire y 1=person.')
    particion = dataset_manifest(dataset.parent)
    huella = json_digest({nombre: digest(dataset.parent / nombre)
                          for nombre in (dataset.name, 'pairs.json', 'manifest.jsonl')})

    # 2. Inicializar el M6 desde YOLO11n preentrenado en COCO.
    # ReviewedM6Trainer construye dos ramas, RGB y térmica. En P2 concatena
    # y proyecta sus mapas. En P3 añade CPCA. La cabeza predice en P3, P4 y P5.
    pesos = initial_weights(PESOS_COCO)
    dispositivo = device_for('0')

    # 3. Configurar la corrida original: 640 píxeles, batch 2, SGD y 10 épocas.
    # Los aumentos geométricos comparten escala, desplazamiento y volteo entre
    # RGB, térmica y cajas. El cambio fotométrico se aplica por modalidad.
    configuracion = {
        'model': {**MODEL, 'classes': list(CLASES.values())},
        'settings': {**SETTINGS, 'imgsz': 640, 'batch': 2, 'optimizer': 'SGD',
                     'epochs': 10, 'lr0': 0.001, 'fliplr': 0.5},
        'augmentation': MODERATE_PROFILE,
        'thermal_train': 'a1',
        'save_all': True,
    }
    reporte = {
        'variant': SALIDAS.name,
        'stage': 'train',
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
        'gpu': torch.cuda.get_device_name(dispositivo),
    }
    reporte['transfer_key'] = json_digest(reporte)
    destino = SALIDAS / f'train_presentacion_{date_name()}'

    # 4. Entrenar con el motor usado en el proyecto. Este calcula las pérdidas,
    # actualiza los pesos y valida sin aumentos en cada época.
    # Guarda los checkpoints por época, last.pt y best.pt por mAP50–95.
    train_run(destino, dataset, particion, reporte, dispositivo,
              smoke=False, trainer_type=ReviewedM6Trainer)


if __name__ == '__main__':
    entrenar()

"""Código de presentación del M6. Ejecutar desde entrega_rgbt.

Ejemplo: python flujo_m6.py fotograma_rgb.jpg fotograma_termico.jpg
El ejemplo usa la homografía fija de la demostración del video 5.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import pad
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression

from src.models.mid_fusion import P2Fusion
from src.models.mid_fusion_cpca import CPCA
from src.models.yolo11n import p3_node


RAIZ = Path(__file__).resolve().parent
PESOS = RAIZ / 'modelos/m6_final.pt'
HOMOGRAFIA = RAIZ / 'configuracion/video5_H_ir_to_rgb_640x480.npy'
ANCHO, ALTO = 640, 480
RELLENO_VERTICAL = (ANCHO - ALTO) // 2


def cargar_modelo(dispositivo):
    """1. Cargar la arquitectura y los pesos finales de la época 8."""
    modelo, _ = load_checkpoint(PESOS, device=dispositivo, fuse=True)

    # M6 parte de YOLO11n. Su primer bloque separa RGB y T, procesa ambas
    # ramas hasta P2, concatena sus mapas y los proyecta con una convolución 1×1.
    fusion_p2 = modelo.model[0]

    # CPCA refina el mapa compartido en P3 con atención por canal y espacial.
    # El resto del backbone, el neck y la cabeza YOLO predicen en P3, P4 y P5.
    atencion_p3 = modelo.model[p3_node(modelo)].attention
    if not isinstance(fusion_p2, P2Fusion) or not isinstance(atencion_p3, CPCA):
        raise ValueError('El checkpoint debe contener fusión en P2 y CPCA en P3.')
    return modelo.eval()


def preparar_entrada(visible_bgr, termica_bgr, homografia, dispositivo):
    """2. Registrar el par y construir la entrada R, G, B, T."""
    rgb = cv2.resize(visible_bgr, (ANCHO, ALTO))
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    gris = cv2.cvtColor(termica_bgr, cv2.COLOR_BGR2GRAY)
    termica = cv2.resize(gris, (ANCHO, ALTO))

    # H transforma las coordenadas térmicas al sistema de referencia RGB.
    termica = cv2.warpPerspective(termica, homografia, (ANCHO, ALTO))
    cuatro_canales = np.dstack((rgb, termica))  # H × W × 4

    # PyTorch recibe N × C × H × W. Normalizamos los píxeles a [0, 1].
    tensor = torch.from_numpy(cuatro_canales).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(dispositivo, dtype=torch.float32) / 255

    # Mantener el cuadro de 640 × 480 y rellenar hasta 640 × 640.
    return pad(tensor, (0, 0, RELLENO_VERTICAL, RELLENO_VERTICAL), value=114 / 255)


@torch.inference_mode()
def detectar(modelo, entrada):
    """3. Ejecutar el M6. 4. Devolver las cajas sobre el cuadro RGB."""
    salida = modelo(entrada)  # RGB/T → fusión P2 → CPCA P3 → cabeza YOLO.

    # NMS elimina predicciones redundantes. Las filas son x1, y1, x2, y2,
    # confianza e ID de clase. El modelo usa 0 para fuego y 1 para persona.
    predicciones = non_max_suppression(salida, conf_thres=0.25, iou_thres=0.70)[0]
    detecciones = []
    for x1, y1, x2, y2, confianza, clase in predicciones.cpu().tolist():
        # Quitar el relleno antes de devolver las coordenadas del cuadro RGB.
        x1, x2 = np.clip(np.rint([x1, x2]), 0, ANCHO - 1).astype(int).tolist()
        y1, y2 = np.rint([y1 - RELLENO_VERTICAL, y2 - RELLENO_VERTICAL])
        y1, y2 = np.clip([y1, y2], 0, ALTO - 1).astype(int).tolist()
        if x2 > x1 and y2 > y1:
            detecciones.append((modelo.names[int(clase)], confianza, (x1, y1, x2, y2)))
    return detecciones


def main():
    parser = argparse.ArgumentParser(description='Inferencia del M6 sobre un par del video 5.')
    parser.add_argument('rgb', type=Path)
    parser.add_argument('termica', type=Path)
    args = parser.parse_args()

    visible = cv2.imread(str(args.rgb), cv2.IMREAD_COLOR)
    termica = cv2.imread(str(args.termica), cv2.IMREAD_COLOR)
    if visible is None or termica is None:
        parser.error('No se pudo leer el par de imágenes.')

    dispositivo = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    modelo = cargar_modelo(dispositivo)
    entrada = preparar_entrada(visible, termica, np.load(HOMOGRAFIA), dispositivo)
    print(f'Entrada: {tuple(entrada.shape)} · {dispositivo}')
    for clase, confianza, caja in detectar(modelo, entrada):
        print(f'{clase} · confianza {confianza:.2f} · caja {caja}')


if __name__ == '__main__':
    main()

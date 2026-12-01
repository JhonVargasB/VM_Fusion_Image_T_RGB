"""YOLO11n para RGB, térmica y fusión temprana RGB–térmica.

Entrada: la primera Conv de 3 × 3 recibe R,G,B, T o R,G,B,T.
Backbone: bloques Conv y C3k2, seguidos de SPPF y C2PSA.
Neck: concatena características de distintas resoluciones con rutas
ascendentes y descendentes para construir P3, P4 y P5.
Cabeza Detect: regresión de cajas y tres clases en strides 8, 16 y 32.
"""

import torch
from torch import nn
from ultralytics.nn.modules import C3k2, Detect
from ultralytics.nn.tasks import DetectionModel

from src.models.coordinate import CoordinateAttention
from src.models.eca import ECA


ATTENTION_TYPES = {'eca': ECA, 'coordinate_attention': CoordinateAttention}


class P3WithAttention(nn.Module):
    """Aplicar atención después de C3k2 conservando el nodo del grafo original."""

    def __init__(self, block, attention):
        super().__init__()
        self.block = block
        self.attention = attention
        # Ultralytics usa i y f para guardar resultados y resolver entradas.
        self.i, self.f = block.i, block.f
        self.type = f'{block.type} + {type(attention).__name__}'
        self.np = sum(parameter.numel() for parameter in self.parameters())

    def forward(self, features):
        return self.attention(self.block(features))


def p3_node(model):
    """Identificar P3 a partir de la entrada de stride 8 de Detect."""
    head = model.model[-1]
    if not isinstance(head, Detect) or head.stride.tolist() != [8, 16, 32]:
        raise ValueError('Detect debe recibir los mapas P3/8, P4/16 y P5/32')
    index = head.f[0]
    if index not in model.save or model.model[index + 1].f != -1:
        raise ValueError('La salida P3 debe alimentar tanto Detect como el camino hacia P4')
    return index


def new_yolo11n(cfg, channels, classes, verbose=True):
    # Backbone y Neck oficiales de YOLO11n. Detect conserva P3/8, P4/16 y P5/32.
    model = DetectionModel(cfg, ch=channels, nc=classes, verbose=verbose)
    stem = model.model[0].conv
    if model.yaml.get('scale') != 'n' or stem.in_channels != channels:
        raise ValueError('La arquitectura construida no coincide con la entrada de YOLO11n')
    return model


def build_yolo11n(cfg, channels, classes, pretrained, verbose=True, *, attention=None):
    model = new_yolo11n(cfg, channels, classes, verbose)
    stem = model.model[0].conv
    if pretrained is None:
        raise ValueError('Los experimentos requieren pesos RGB preentrenados')
    if pretrained.yaml.get('scale') != 'n' or any(
        pretrained.yaml.get(key) != model.yaml[key] for key in ('backbone', 'head')
    ):
        raise ValueError('El checkpoint no corresponde al grafo YOLO11n esperado')

    # Transferencia de capas compatibles. Las salidas de clasificación de COCO
    # con dimensiones distintas conservan la inicialización del detector de tres clases.
    source = pretrained.state_dict()
    target = model.state_dict()
    compatible = {
        name: value for name, value in source.items()
        if name in target and value.shape == target[name].shape
    }
    model.load_state_dict(compatible, strict=False)

    # Primera convolución: entrada R,G,B (M0), T (M1) o R,G,B,T (M2).
    rgb = pretrained.model[0].conv.weight.detach()
    if rgb.shape != (stem.out_channels, 3, *stem.kernel_size):
        raise ValueError('La primera convolución del checkpoint es incompatible')
    thermal = rgb.mean(dim=1, keepdim=True)
    initial = {1: thermal, 3: rgb, 4: torch.cat((rgb, thermal), dim=1)}[channels]
    with torch.no_grad():
        stem.weight.copy_(initial)
    torch.testing.assert_close(stem.weight, initial, rtol=0, atol=0)
    model.transfer_report = {
        'stem': {1: 'rgb_mean', 3: 'rgb_exact', 4: 'rgb_exact_plus_rgb_mean'}[channels],
        'initialization_verified': True,
        'compatible_state_entries': len(compatible),
    }
    # Instalar el módulo después de terminar la transferencia. Los índices,
    # las conexiones y los pesos del C3k2 original se conservan.
    if attention is not None:
        if channels != 4 or attention not in ATTENTION_TYPES:
            raise ValueError('La atención se configura sobre YOLO11n-EF de cuatro canales')
        index = p3_node(model)
        block = model.model[index]
        if not isinstance(block, C3k2):
            raise ValueError(f'El nodo P3 {index} debe ser el C3k2 del Neck')
        module = ATTENTION_TYPES[attention](block.cv2.conv.out_channels)
        model.model[index] = P3WithAttention(block, module)
    return model

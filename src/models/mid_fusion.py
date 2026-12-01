"""M5, fusión RGB–térmica en P2 mediante concatenación y proyección."""

from copy import deepcopy

import torch
from torch import nn
from ultralytics.nn.modules import Conv

from src.transfer_weights import transfer_yolo11n


FUSION = 'p2_concat'


class P2Fusion(nn.Module):
    """Ensamblar características de dos stems independientes a stride 4."""

    def __init__(self, rgb, thermal, channels):
        super().__init__()
        self.rgb = rgb
        self.thermal = thermal
        self.projection = nn.Conv2d(2 * channels, channels, 1, bias=False)
        # Mantener el aporte RGB e introducir la rama térmica desde el primer paso.
        with torch.no_grad():
            identity = torch.eye(channels)
            self.projection.weight.copy_(torch.cat((identity, 0.5 * identity), dim=1)[..., None, None])

    def forward(self, image):
        # El cargador mantiene su contrato R,G,B,T y su geometría sincronizada.
        return self.projection(torch.cat((self.rgb(image[:, :3]), self.thermal(image[:, 3:])), dim=1))


def install_node(sequence, index, replacement):
    previous = sequence[index]
    replacement.i, replacement.f = previous.i, previous.f
    replacement.type = type(replacement).__name__
    replacement.np = sum(parameter.numel() for parameter in replacement.parameters())
    sequence[index] = replacement


def build_mid_fusion(cfg, names, weights, verbose=True):
    if weights is None:
        raise ValueError('M5 requiere un checkpoint local de inicialización')
    if weights.yaml.get('rgbt_fusion') == FUSION:
        if weights.names != names or not isinstance(weights.model[0], P2Fusion):
            raise ValueError('El checkpoint M5 no coincide con la arquitectura o las clases')
        return deepcopy(weights)
    if weights.model[0].conv.in_channels != 3:
        raise ValueError('Inicializa M5 desde el YOLO11n RGB de COCO')

    model = transfer_yolo11n(cfg, 4, names, weights, verbose=False)
    first, second = model.model[:2]
    # Ambas convoluciones son consecutivas y sus salidas intermedias no tienen consumidores externos.
    if (not all(isinstance(layer, Conv) and layer.conv.stride == (2, 2)
                and layer.f == -1 for layer in (first, second))
            or any(index in model.save for index in (0, 1)) or model.model[2].f != -1):
        raise ValueError('El stem YOLO11n no admite la fusión prevista en P2')

    rgb = nn.Sequential(deepcopy(weights.model[0]), deepcopy(second))
    thermal = deepcopy(rgb)
    thermal_conv = thermal[0].conv
    # El stem de transferencia existente ya contiene el promedio RGB en su cuarto canal.
    with torch.no_grad():
        thermal_conv.weight = nn.Parameter(first.conv.weight[:, 3:].detach().clone())
    thermal_conv.in_channels = 1
    torch.testing.assert_close(rgb[0].conv.weight, weights.model[0].conv.weight, rtol=0, atol=0)
    torch.testing.assert_close(thermal_conv.weight, rgb[0].conv.weight.mean(1, keepdim=True), rtol=0, atol=0)
    torch.testing.assert_close(rgb[1].conv.weight, thermal[1].conv.weight, rtol=0, atol=0)
    fusion = P2Fusion(rgb, thermal, second.conv.out_channels)
    install_node(model.model, 0, fusion)
    install_node(model.model, 1, nn.Identity())
    model.yaml['rgbt_fusion'] = FUSION

    report = model.transfer_report
    # Traducir la procedencia de las dos capas iniciales al grafo recién instalado.
    transferred = []
    for key in report['copied']:
        if key == 'model.0.conv.weight':
            continue
        if key.startswith(('model.0.', 'model.1.')):
            _, index, path = key.split('.', 2)
            transferred.extend(f'model.0.{branch}.{index}.{path}' for branch in ('rgb', 'thermal'))
        else:
            transferred.append(key)
    report.update(stem='rgb_coco_plus_independent_thermal_rgb_mean',
                  copied=[*transferred, 'model.0.rgb.0.conv.weight', 'model.0.thermal.0.conv.weight'],
                  fusion={'kind': FUSION, 'stride': 4, 'concat_channels': 2 * second.conv.out_channels,
                          'projected_channels': second.conv.out_channels, 'projection_initialization': '[I, 0.5 I]'})
    report['compatible_state_entries'] = len(report['copied']) + len(report['classifier_rows'])
    if verbose:
        print(f"M5 | {sum(p.numel() for p in model.parameters()):,} parámetros | RGB y térmica → P2/4 → Detect P3–P5")
    return model

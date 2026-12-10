"""M6: atención CPCA residual sobre el mapa P3 fusionado de M5."""

import torch
from torch import nn
from ultralytics.nn.modules import C3k2

from src.models.mid_fusion import build_mid_fusion
from src.models.yolo11n import P3WithAttention, p3_node


ATTENTION = 'cpca_p3'


class CPCA(nn.Module):
    """Atención de canal seguida de atención espacial por canal."""

    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 16, 1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, channels, 1),
        )
        self.local = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.spatial_branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, channels, (1, size), padding=(0, size // 2), groups=channels),
                nn.Conv2d(channels, channels, (size, 1), padding=(size // 2, 0), groups=channels),
            )
            for size in (7, 11, 21)
        )
        self.mix = nn.Conv2d(channels, channels, 1)
        # Iniciar cerca del M5 original, con gradiente disponible para toda la rama.
        self.gain = nn.Parameter(torch.full((1, channels, 1, 1), 0.01))

    def forward(self, x):
        mean = self.channel_mlp(x.mean(dim=(2, 3), keepdim=True))
        peak = self.channel_mlp(x.amax(dim=(2, 3), keepdim=True))
        refined = x * (mean + peak).sigmoid()
        local = self.local(refined)
        spatial = local + sum(branch(local) for branch in self.spatial_branches)
        return x + self.gain * refined * self.mix(spatial)


def build_mid_fusion_cpca(cfg, names, weights, verbose=True):
    model = build_mid_fusion(cfg, names, weights, verbose=False)
    index = p3_node(model)
    block = model.model[index]
    if model.yaml.get('rgbt_attention') == ATTENTION:
        if not isinstance(block, P3WithAttention) or not isinstance(block.attention, CPCA):
            raise ValueError('El checkpoint M6 no contiene CPCA en P3')
        return model
    if not isinstance(block, C3k2) or model.yaml.get('rgbt_attention') is not None:
        raise ValueError('Se esperaba el C3k2 de P3 del modelo sin atención añadida')

    attention = CPCA(block.cv2.conv.out_channels)
    model.model[index] = P3WithAttention(block, attention)
    model.yaml['rgbt_attention'] = ATTENTION
    prefix = f'model.{index}.'
    copied = [prefix + 'block.' + key[len(prefix):] if key.startswith(prefix) else key
              for key in model.transfer_report['copied']]
    attention_params = sum(p.numel() for p in attention.parameters())
    model.transfer_report.update(copied=copied, attention={
        'kind': ATTENTION, 'node': index, 'channels': block.cv2.conv.out_channels,
        'parameters': attention_params, 'residual_gain_initial': 0.01,
    })
    if verbose:
        print(f'M6 | CPCA en P3, nodo {index} | {attention_params:,} parámetros adicionales')
    return model

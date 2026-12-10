"""M7: PPAS residual en la unión RGB–térmica P2, seguido de CPCA en P3."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv

from src.models.mid_fusion import install_node
from src.models.mid_fusion_cpca import build_mid_fusion_cpca


SPLICING = 'ppas_p2'
PATCH_SIZES = (4, 8)


class PatchAttention(nn.Module):
    """Ponderar posiciones dentro de cada parche no solapado."""

    def __init__(self, size):
        super().__init__()
        self.size = size
        pixels = size * size
        self.mlp = nn.Sequential(nn.Linear(pixels, pixels // 4), nn.SiLU(), nn.Linear(pixels // 4, pixels))

    def forward(self, features):
        height, width = features.shape[-2:]
        # La entrada YOLO se ajusta a stride 32. Su mapa P2 es múltiplo de 8.
        if height % self.size or width % self.size:
            raise ValueError(f'El mapa P2 debe ser divisible por el parche de {self.size}')
        desc = features.mean(dim=1, keepdim=True)
        patches = F.unfold(desc, kernel_size=self.size, stride=self.size)
        scores = self.mlp(patches.transpose(1, 2)).softmax(dim=-1) * (self.size ** 2)
        weights = F.fold(scores.transpose(1, 2), (height, width), kernel_size=self.size, stride=self.size)
        return features * weights


class PPAS(nn.Module):
    """Ramas local, global y convolucional con atención de canal y espacio."""

    def __init__(self, channels):
        super().__init__()
        self.local_patches = PatchAttention(PATCH_SIZES[0])
        self.global_patches = PatchAttention(PATCH_SIZES[1])
        self.serial = nn.Sequential(*(Conv(channels, channels, 3, g=channels) for _ in range(3)))
        self.branch_logits = nn.Parameter(torch.zeros(3))
        hidden = max(channels // 8, 1)
        self.channel_mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, channels, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)
        self.output = nn.Sequential(nn.Dropout(0.1), nn.BatchNorm2d(channels), nn.ReLU())
        self.gain = nn.Parameter(torch.full((1, channels, 1, 1), 0.01))

    def forward(self, features):
        weights = self.branch_logits.softmax(dim=0)
        fused = (weights[0] * self.local_patches(features)
                 + weights[1] * self.global_patches(features)
                 + weights[2] * self.serial(features))
        average = fused.mean(dim=(2, 3), keepdim=True)
        peak = fused.amax(dim=(2, 3), keepdim=True)
        refined = fused * (self.channel_mlp(average) + self.channel_mlp(peak)).sigmoid()
        spatial = torch.cat((refined.mean(dim=1, keepdim=True), refined.amax(dim=1, keepdim=True)), dim=1)
        return features + self.gain * self.output(refined * self.spatial(spatial).sigmoid())


def build_mid_fusion_ppas(cfg, names, weights, verbose=True):
    model = build_mid_fusion_cpca(cfg, names, weights, verbose=False)
    node = model.model[1]
    if model.yaml.get('rgbt_splicing') == SPLICING:
        if not isinstance(node, PPAS):
            raise ValueError('El checkpoint M7 debe contener PPAS en P2')
        return model
    if (not isinstance(node, nn.Identity) or node.f != -1 or model.model[2].f != -1
            or 1 in model.save or model.yaml.get('rgbt_splicing') is not None):
        raise ValueError('La unión P2 no admite la instalación de PPAS')

    channels = model.model[0].projection.out_channels
    ppas = PPAS(channels)
    install_node(model.model, 1, ppas)
    model.yaml['rgbt_splicing'] = SPLICING
    params = sum(p.numel() for p in ppas.parameters())
    model.transfer_report['splicing'] = {
        'kind': SPLICING, 'node': 1, 'channels': channels, 'patch_sizes': list(PATCH_SIZES),
        'parameters': params, 'residual_gain_initial': 0.01,
    }
    if verbose:
        print(f'M7 | PPAS en P2 y CPCA en P3 | {params:,} parámetros PPAS adicionales')
    return model

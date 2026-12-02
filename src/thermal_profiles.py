"""Tratamiento del cuarto canal en [0, 1], sin usar etiquetas ni identificar el video."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


WINDOWS = (15, 31, 63)
EPSILON = .02
CLIP = 3.
A1_LIMITS = ((.85, 1.15), (.80, 1.20), (-.08, .08), (.80, 1.25))
PERTURBATIONS = ('clean', 'photometric', 'invert')
PROFILES = ('a0', 'a1', 'a2', 'a3', 'a4')


@dataclass(frozen=True)
class ThermalProfile:
    name: str
    window: int | None = None

    def __post_init__(self):
        if self.name not in PROFILES:
            raise ValueError(f'Perfil desconocido: {self.name}')
        if self.name == 'a2':
            raise ValueError('A2 queda pendiente de confirmar polaridad con evidencia independiente de las cajas')
        if self.name in ('a3', 'a4') and self.window not in WINDOWS:
            raise ValueError(f'Indica un entorno local entre {WINDOWS}')
        if self.name in ('a0', 'a1') and self.window is not None:
            raise ValueError('El tamaño de entorno es exclusivo de A3 y A4')


def photometric(channel, gain, contrast, offset, gamma):
    x = (channel * gain - .5) * contrast + .5 + offset
    return x.clamp(0, 1).pow(gamma)


def local_contrast(channel, window, epsilon=EPSILON):
    """Calcular momentos con una media de caja separable y borde replicado."""
    radius = window//2
    x = channel.float()
    moments = torch.cat((x, x.square()), dim=1)
    moments = F.avg_pool2d(F.pad(moments, (radius, radius, 0, 0), mode='replicate'), (1, window), stride=1)
    moments = F.avg_pool2d(F.pad(moments, (0, 0, radius, radius), mode='replicate'), (window, 1), stride=1)
    mean, second = moments.chunk(2, dim=1)
    deviation = (second - mean.square()).clamp_min(0).sqrt()
    return (x - mean)/(deviation + epsilon)


def process_channel(channel, profile, *, training=False, perturbation='clean'):
    if perturbation not in PERTURBATIONS:
        raise ValueError(f'Perturbación desconocida: {perturbation}')
    x = channel
    if perturbation == 'photometric':
        x = photometric(x, 1.15, .8, -.08, 1.25)
    elif perturbation == 'invert':
        x = 1 - x
    if profile.name == 'a1' and training:
        limits = torch.tensor(A1_LIMITS, device=x.device, dtype=x.dtype)
        draws = torch.rand((4, len(x), 1, 1, 1), device=x.device, dtype=x.dtype)
        low, high = (limits[:, j].view(4, 1, 1, 1, 1) for j in (0, 1))
        x = photometric(x, *(low + (high - low)*draws))
    elif profile.name in ('a3', 'a4'):
        c = local_contrast(x, profile.window)
        if profile.name == 'a3':
            x = c.clamp(-CLIP, CLIP)/(2*CLIP) + .5
        else:
            x = c.abs().clamp_max(CLIP)/CLIP
    return x.to(channel.dtype)


def regions_for_batch(batch):
    """Regiones de píxeles reales según el letterbox del cargador RGB-T."""
    shapes = batch['ori_shape']
    regions = []
    for (height, width), ((rh, rw), (left, top)) in zip(shapes, batch['ratio_pad']):
        left, top = int(left), int(top)
        regions.append((top, left, top + round(height*rh), left + round(width*rw)))
    return regions


def process_batch(batch, profile, *, training=False, perturbation='clean'):
    """Transformar T de forma sincronizada en train/val y dejar intacto el padding."""
    images = batch['img']
    if images.ndim != 4 or images.size(1) != 4 or not images.is_floating_point():
        raise ValueError('Se requiere un lote RGB-T de cuatro canales, normalizado')
    if perturbation == 'clean' and (profile.name == 'a0' or (profile.name == 'a1' and not training)):
        return batch
    groups = {}
    for i, region in enumerate(regions_for_batch(batch)):
        groups.setdefault(region, []).append(i)
    if sum(map(len, groups.values())) != len(images):
        raise ValueError('Falta la geometría del letterbox en el lote')
    result = images.clone()
    for (top, left, bottom, right), indices in groups.items():
        if not (0 <= top < bottom <= images.shape[-2] and 0 <= left < right <= images.shape[-1]):
            raise ValueError('Región térmica fuera del tensor')
        if len(indices) == len(images):
            indices = slice(None)
        x = images[indices, 3:4, top:bottom, left:right]
        result[indices, 3:4, top:bottom, left:right] = process_channel(
            x, profile, training=training, perturbation=perturbation,
        )
    return {**batch, 'img': result}

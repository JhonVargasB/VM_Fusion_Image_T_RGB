"""Coordinate Attention con un mapa de pesos por eje espacial."""

import torch
from torch import nn


class CoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.shared = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.BatchNorm2d(hidden), nn.Hardswish())
        self.height_gate = nn.Conv2d(hidden, channels, 1)
        self.width_gate = nn.Conv2d(hidden, channels, 1)

    def forward(self, features):
        height, width = features.shape[-2:]
        # Agregar sobre un eje cada vez y conservar la coordenada del otro.
        along_height = features.mean(dim=3, keepdim=True)
        along_width = features.mean(dim=2, keepdim=True).transpose(2, 3)
        encoded = self.shared(torch.cat((along_height, along_width), dim=2))
        vertical, horizontal = encoded.split((height, width), dim=2)
        vertical = self.height_gate(vertical).sigmoid()
        horizontal = self.width_gate(horizontal.transpose(2, 3)).sigmoid()
        return features * vertical * horizontal

"""Efficient Channel Attention para la salida P3 de YOLO11n."""

from math import log2

from torch import nn


class ECA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        kernel = int(abs((log2(channels) + 1) / 2))
        kernel = kernel if kernel % 2 else kernel + 1
        self.conv = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, features):
        # Cada posición del vector representa un canal del mapa P3.
        pooled = features.mean(dim=(2, 3)).unsqueeze(1)
        weights = self.conv(pooled).sigmoid().squeeze(1)
        return features * weights[:, :, None, None]

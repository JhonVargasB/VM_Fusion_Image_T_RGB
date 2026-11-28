"""Aumentos moderados para una entrada RGB y térmica de cuatro canales."""

import random

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox


MODERATE_PROFILE = 'rgbt-moderate'
MODERATE_SETTINGS = {
    'scale': (0.90, 1.15),
    'translate_x': (-0.05, 0.05),
    'translate_y': (-0.05, 0.05),
    'rgb_contrast': (0.85, 1.15),
    'rgb_brightness': (-20.0, 20.0),
}


def adjust_rgb(image, contrast, brightness):
    adjusted = image.copy()
    rgb = (image[..., :3].astype(np.float32) - 127.5) * contrast + 127.5 + brightness
    adjusted[..., :3] = np.rint(rgb).clip(0, 255).astype(np.uint8)
    return adjusted


def warp_rgbt(image, scale, shift_x, shift_y):
    h, w = image.shape[:2]
    matrix = np.array([
        [scale, 0, (1 - scale) * w / 2 + shift_x * w],
        [0, scale, (1 - scale) * h / 2 + shift_y * h],
    ])
    warped = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114,) * 4)
    return warped, matrix


class ModerateRGBTAugment:
    def __init__(self, size):
        self.letterbox = LetterBox(new_shape=(size, size), scaleup=False)

    def __call__(self, labels):
        scale, shift_x, shift_y, contrast, brightness = (
            random.uniform(*limits) for limits in MODERATE_SETTINGS.values()
        )
        # Cambiar solo el contenido RGB antes de añadir el padding.
        labels['img'] = adjust_rgb(labels['img'], contrast, brightness)
        labels = self.letterbox(labels)
        h, w = labels['img'].shape[:2]
        labels['img'], matrix = warp_rgbt(labels['img'], scale, shift_x, shift_y)

        # Aplicar a las cajas la misma escala y desplazamiento de la imagen.
        instances = labels['instances']
        instances.convert_bbox(format='xyxy')
        instances.denormalize(w, h)
        instances.scale(scale, scale)
        instances.add_padding(matrix[0, 2], matrix[1, 2])
        instances.clip(w, h)
        labels['cls'] = labels['cls'][instances.remove_zero_area_boxes()]
        labels['paired_augmentation'] = (scale, shift_x, shift_y, contrast, brightness)
        return labels

"""Comprobaciones sobre los lotes y las capas que realmente usa el entrenador."""

from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules import Detect

from datos import NAMES, PairedDataset
from src.augment import MODERATE_PROFILE, adjust_rgb, warp_rgbt
from src.models.yolo11n import ATTENTION_TYPES, P3WithAttention, p3_node


# Datos efectivos: inventario, procedencia y contenido de los canales.
def check_loader(loader, split, videos, channels):
    dataset = loader.dataset
    if not isinstance(dataset, PairedDataset):
        raise RuntimeError(f'{split}: se esperaba el cargador RGB–térmico')
    expected = {
        sid for sid, row in dataset.pairs.items() if row['split'] == split and row['video_id'] in videos
    }
    actual = [Path(path).stem for path in dataset.im_files]
    if not expected or len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError(f'{split}: el cargador no coincide con el manifiesto')
    if dataset.data['channels'] != channels:
        raise RuntimeError(f'{split}: número de canales distinto a la configuración')
    return {'pairs': len(actual), 'videos': sorted({dataset.pairs[sid]['video_id'] for sid in actual})}


def check_batch(batch, dataset, channels, size, allow_flip=False):
    images = batch['img']
    paths = batch['im_file']
    if images.dtype != torch.uint8 or tuple(images.shape) != (len(paths), channels, size, size):
        raise RuntimeError(f'Lote inesperado: {tuple(images.shape)} {images.dtype}')
    if not torch.isin(batch['cls'], torch.tensor(list(dataset.data['names']), dtype=batch['cls'].dtype)).all():
        raise RuntimeError('El lote contiene clases fuera del protocolo')
    paired_augmentation = batch.get('paired_augmentation')
    if (paired_augmentation is not None) != (dataset.augment and dataset.augmentation_profile == MODERATE_PROFILE):
        raise RuntimeError('El lote no corresponde al perfil de aumentos configurado')

    for index, (image, path) in enumerate(zip(images, paths)):
        row = dataset.pairs[Path(path).stem]
        planes = []
        if channels in (3, 4):
            rgb = cv2.imread(row['rgb'], cv2.IMREAD_COLOR)
            planes.extend(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
        if channels in (1, 4):
            planes.append(cv2.imread(row['ir'], cv2.IMREAD_GRAYSCALE))
        # Usar las dimensiones registradas antes del letterbox; leer los canales
        # de origen de forma independiente del cargador para detectar permutas.
        source = np.stack(planes, axis=-1)
        source_ratio, _ = batch['ratio_pad'][index]
        orig_h, orig_w = source.shape[:2]
        resized = (round(orig_w * source_ratio[1]), round(orig_h * source_ratio[0]))
        if resized != (orig_w, orig_h):
            source = cv2.resize(source, resized, interpolation=cv2.INTER_LINEAR)
            if source.ndim == 2:
                source = source[..., None]
        if paired_augmentation is not None:
            scale, shift_x, shift_y, contrast, brightness = paired_augmentation[index]
            source = adjust_rgb(source, contrast, brightness)
        expected = LetterBox(new_shape=(size, size), scaleup=False)(image=source)
        if paired_augmentation is not None:
            expected, _ = warp_rgbt(expected, scale, shift_x, shift_y)
        if expected.ndim == 2:
            expected = expected[..., None]
        pixels = image.numpy()
        expected = expected.transpose(2, 0, 1)
        if not np.array_equal(pixels, expected) and not (
            allow_flip and np.array_equal(pixels, expected[..., ::-1])
        ):
            raise RuntimeError(f'Los canales del lote no corresponden al par original: {path}')
    report = {'shape': list(images.shape), 'sample_ids': [Path(path).stem for path in paths]}
    if paired_augmentation is not None:
        report['paired_augmentation'] = paired_augmentation
    return report


# Grafo efectivo: cabeza Detect y mapas recibidos en el forward real.
def check_model(model, channels, names=NAMES):
    head = model.model[-1]
    if (model.model[0].conv.in_channels != channels or type(head) is not Detect
            or head.nc != len(names) or head.nl != 3 or head.stride.tolist() != [8, 16, 32]
            or model.names != names):
        raise RuntimeError('La arquitectura efectiva difiere de las clases configuradas de YOLO11n en P3–P5')
    return head


def check_head_forward(features, predictions, size, classes=len(NAMES)):
    spatial = [list(feature.shape[-2:]) for feature in features]
    if spatial != [[size // stride] * 2 for stride in (8, 16, 32)]:
        raise RuntimeError(f'Escalas efectivas inesperadas: {spatial}')
    scores = predictions['scores']
    anchors = sum(height * width for height, width in spatial)
    if (tuple(scores.shape) != (features[0].shape[0], classes, anchors)
            or not torch.isfinite(scores).all() or not torch.isfinite(predictions['boxes']).all()):
        raise RuntimeError('La cabeza produjo predicciones de clase inválidas')
    return spatial


class AttentionCheck:
    """Comprobar el módulo de P3 y sus dos consumidores durante el primer paso."""

    def __init__(self, model, head, attention):
        index = p3_node(model)
        node = model.model[index]
        if not isinstance(node, P3WithAttention) or type(node.attention) is not ATTENTION_TYPES[attention]:
            raise RuntimeError('El módulo de atención configurado debe estar en P3')
        self.module = node.attention
        if sum(isinstance(m, tuple(ATTENTION_TYPES.values())) for m in model.modules()) != 1:
            raise RuntimeError('Se esperaba exactamente un módulo de atención')
        downstream = model.model[index + 1]
        self.output = None
        self.calls = 0
        self.consumers = set()
        self.details = {
            'module': type(self.module).__name__,
            'p3_node': index,
            'detect_node': head.i,
            'downsample_node': downstream.i,
            'parameters': sum(p.numel() for p in self.module.parameters()),
        }
        self.hooks = (
            self.module.register_forward_hook(self.capture_output),
            head.register_forward_pre_hook(self.check_detect_input),
            downstream.register_forward_pre_hook(self.check_downsample_input),
        )

    def capture_output(self, _module, inputs, output):
        if output.shape != inputs[0].shape or not torch.isfinite(output).all():
            raise RuntimeError('La atención modificó la forma de P3 o produjo valores inválidos')
        self.calls += 1
        self.output = output
        self.details['shape'] = list(output.shape)

    def check_detect_input(self, _module, inputs):
        if inputs[0][0] is self.output:
            self.consumers.add('detect_p3')

    def check_downsample_input(self, _module, inputs):
        if inputs[0] is self.output:
            self.consumers.add('downsample_p4')

    def before_step(self):
        if self.calls != 1 or self.consumers != {'detect_p3', 'downsample_p4'}:
            raise RuntimeError('La salida de atención debe llegar una vez a Detect y al camino hacia P4')
        parameters = tuple(self.module.parameters())
        if any(p.grad is None for p in parameters) or not any(torch.any(p.grad != 0) for p in parameters):
            raise RuntimeError('La atención no recibió gradientes efectivos')
        self.details['forward_calls'] = self.calls
        self.details['consumers_verified'] = sorted(self.consumers)
        return [p.detach().clone() for p in parameters]

    def after_step(self, before):
        changes = [(p.detach() - initial).abs().max() for p, initial in zip(self.module.parameters(), before)]
        if not all(torch.isfinite(change) for change in changes) or not any(change > 0 for change in changes):
            raise RuntimeError('El optimizador no actualizó correctamente el módulo de atención')
        self.details['max_weight_change'] = float(max(changes))
        for hook in self.hooks:
            hook.remove()
        self.output = None
        return self.details

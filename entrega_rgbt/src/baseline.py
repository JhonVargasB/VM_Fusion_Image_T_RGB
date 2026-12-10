"""Entrenador común de M0–M4 con comprobaciones sobre la corrida efectiva."""

from copy import copy
import json
import random
from time import perf_counter

import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionValidator

from datos import FusionTrainer
from src.evaluate import append_training_metrics, save_validation_summary
from src.models.yolo11n import build_yolo11n
from src.smoke_test import AttentionCheck, check_batch, check_head_forward, check_loader, check_model


class SmokeStepComplete(Exception):
    """Interrumpir la prueba tras el primer paso real del optimizador."""


class BaselineTrainer(FusionTrainer):
    def __init__(self, *, overrides, manifest, metadata, smoke_only, attention=None, train_metrics_every=0,
                 augmentation_profile='baseline'):
        super().__init__(overrides=overrides)
        self.manifest = manifest
        self.report = metadata
        self.smoke_only = smoke_only
        self.attention = attention
        self.augmentation_profile = augmentation_profile
        self.attention_check = None
        self.train_metrics_every = train_metrics_every
        self.train_metrics_validator = None
        self.first_step_verified = False
        self.add_callback('on_train_start', self.check_setup)
        if self.train_metrics_every:
            self.add_callback('on_model_save', self.measure_training_metrics)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Construir el modelo que utilizará el bucle nativo de entrenamiento."""
        return build_yolo11n(
            cfg, self.data['channels'], self.data['nc'], weights, verbose, attention=self.attention
        )

    def train(self):
        started = perf_counter()
        super().train()
        if not self.smoke_only:
            path = save_validation_summary(self, perf_counter() - started)
            print(f'Métricas de validación y tiempos guardados en {path}', flush=True)

    def measure_training_metrics(self, trainer):
        epoch = trainer.epoch + 1
        if epoch % self.train_metrics_every:
            return

        started = perf_counter()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        devices = [self.device] if self.device.type == 'cuda' else []
        try:
            # Ultralytics usa el EMA de esta época al recibir el entrenador.
            # Restaurar los generadores evita alterar los aumentos de la próxima época.
            with torch.random.fork_rng(devices=devices):
                if self.train_metrics_validator is None:
                    loader = self.get_dataloader(
                        self.data['train'], batch_size=self.test_loader.batch_size, rank=-1, mode='val'
                    )
                    stats = check_loader(loader, 'train', self.manifest['train_videos'], self.data['channels'])
                    if stats['pairs'] != self.manifest['counts']['train']['pairs'] or loader.dataset.augment:
                        raise RuntimeError('La evaluación de train requiere todos sus pares sin aumentos')
                    args = copy(self.validator.args)
                    args.split, args.plots = 'train', False
                    self.train_metrics_validator = DetectionValidator(dataloader=loader, save_dir=self.save_dir, args=args)
                print(f'Época {epoch} · evaluando el conjunto de entrenamiento sin aumentos', flush=True)
                self.train_metrics_validator(trainer=self)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        row = append_training_metrics(self.save_dir, epoch, self.train_metrics_validator, perf_counter() - started)
        print(f"Época {epoch} · train recall {row['recall']:.2%} · mAP50–95 {row['map50_95']:.2%}", flush=True)

    # Inspección previa del grafo y de los dos cargadores efectivos.
    def check_setup(self, trainer):
        channels = trainer.data['channels']
        head = check_model(trainer.model, channels, trainer.data['names'])
        trainer.report.update(
            classes=trainer.model.names,
            parameters=sum(p.numel() for p in trainer.model.parameters()),
            channels=channels,
            channel_order={1: ['T'], 3: ['R', 'G', 'B'], 4: ['R', 'G', 'B', 'T']}[channels],
            scales=['P3/8', 'P4/16', 'P5/32'],
            detect_inputs=head.f,
            transfer=trainer.model.transfer_report,
        )
        for split, loader in (('train', trainer.train_loader), ('val', trainer.test_loader)):
            stats = check_loader(loader, split, trainer.manifest[f'{split}_videos'], channels)
            if stats['pairs'] != trainer.manifest['counts'][split]['pairs']:
                raise RuntimeError(f'{split}: conteo inesperado')
            trainer.report[f'{split}_loader'] = stats

        if trainer.validator.dataloader is not trainer.test_loader:
            raise RuntimeError('El validador debe usar el cargador multimodal comprobado')
        val = next(iter(trainer.test_loader))
        trainer.test_loader.reset()
        trainer.report['val_batch'] = check_batch(
            val, trainer.test_loader.dataset, channels, trainer.args.imgsz
        )
        # Forward de validación sin gradientes y sin actualizar BatchNorm.
        trainer.model.eval()
        with torch.no_grad():
            normalized = super().preprocess_batch(val)['img']
            decoded, predictions = trainer.model(normalized)
            trainer.report['val_feature_maps'] = check_head_forward(
                predictions['feats'], predictions, trainer.args.imgsz, head.nc
            )
            if decoded.shape[1] != 4 + head.nc or not torch.isfinite(decoded).all():
                raise RuntimeError('La salida de validación no coincide con la cabeza de detección')
        trainer.model.train()
        trainer.head_hook = head.register_forward_hook(trainer.check_training_head)
        if self.attention is not None:
            self.attention_check = AttentionCheck(trainer.model, head, self.attention)

    def check_training_head(self, _head, args, predictions):
        self.report['train_feature_maps'] = check_head_forward(args[0], predictions, self.args.imgsz, _head.nc)

    # Verificar el primer lote que entra al forward del bucle de Ultralytics.
    def preprocess_batch(self, batch):
        if self.first_step_verified:
            return super().preprocess_batch(batch)
        raw = batch['img']
        self.report['train_batch'] = check_batch(
            batch, self.train_loader.dataset, self.data['channels'], self.args.imgsz, allow_flip=True
        )
        processed = super().preprocess_batch(batch)
        expected = raw.to(self.device, dtype=torch.float32) / 255
        torch.testing.assert_close(processed['img'], expected, rtol=0, atol=0)
        return processed

    # Inspeccionar backward y confirmar una actualización real del stem.
    def optimizer_step(self):
        if self.first_step_verified:
            return super().optimizer_step()

        stem = self.model.model[0].conv.weight
        if 'train_feature_maps' not in self.report or not torch.isfinite(self.loss):
            raise RuntimeError('El primer forward no produjo una pérdida finita')
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        if stem.grad is None or not torch.any(stem.grad != 0) or not all(
            torch.isfinite(grad).all() for grad in grads
        ):
            raise RuntimeError('Gradientes inválidos en el primer backward')
        before = stem.detach().clone()
        gradient_norm = float(stem.grad.detach().norm())
        if self.attention_check is not None:
            attention_before = self.attention_check.before_step()
        super().optimizer_step()
        change = (stem.detach() - before).abs()
        if not torch.isfinite(stem).all() or not torch.any(change != 0):
            raise RuntimeError('El optimizador no actualizó correctamente la primera convolución')

        self.head_hook.remove()
        if self.attention_check is not None:
            self.report['attention'] = self.attention_check.after_step(attention_before)
            self.attention_check = None
        self.first_step_verified = True
        self.report.update(
            first_optimizer_step_verified=True,
            loss=float(self.loss.detach()),
            stem_gradient_norm=gradient_norm,
            stem_max_weight_change=float(change.max()),
            device=str(self.device),
            gpu=torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
        )
        path = self.save_dir / 'first_step.json'
        path.write_text(json.dumps(self.report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'Primera actualización verificada. Registro en {path}', flush=True)
        if self.smoke_only:
            raise SmokeStepComplete

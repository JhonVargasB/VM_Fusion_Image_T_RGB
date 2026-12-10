"""Comprueba las dos ramas reales de M5 utilizando el entrenador de transferencia."""

from copy import deepcopy

import torch
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import load_checkpoint

from datos import FusionTrainer
from src.baseline import SmokeStepComplete
from src.models.mid_fusion import P2Fusion, build_mid_fusion
from src.smoke_test import check_batch, check_head_forward, check_loader
from src.transfer_trainer import TransferTrainer, atomic_checkpoint, write_json


class MidFusionTrainer(TransferTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_mid_fusion(cfg, self.data['names'], weights, verbose)

    def check_setup(self, trainer):
        model = self.model
        fusion, head = model.model[0], model.model[-1]
        if (not isinstance(fusion, P2Fusion) or not isinstance(head, Detect)
                or self.data['channels'] != 4 or model.names != self.data['names']
                or head.nc != len(model.names) or head.stride.tolist() != [8, 16, 32]):
            raise RuntimeError('M5 requiere dos ramas P2 y tres escalas de detección P3–P5')

        for split, loader in (('train', self.train_loader), ('val', self.test_loader)):
            info = check_loader(loader, split, self.manifest[f'{split}_videos'], 4)
            if info['pairs'] != self.manifest['counts'][split]['pairs']:
                raise RuntimeError(f'Conteo inesperado para {split}')
            self.report[f'{split}_loader'] = info

        if self.validator.dataloader is not self.test_loader:
            raise RuntimeError('El validador debe usar el cargador RGB-T comprobado')
        batch = next(iter(self.test_loader))
        self.test_loader.reset()
        self.report.update(channels=4, channel_order=['R', 'G', 'B', 'T'], classes=model.names,
                           parameters=sum(p.numel() for p in model.parameters()),
                           transfer=model.transfer_report,
                           val_batch=check_batch(batch, self.test_loader.dataset, 4, self.args.imgsz))
        shapes = {}
        branch_hooks = [
            module.register_forward_hook(self.capture_shape(shapes, name))
            for name, module in (('rgb', fusion.rgb), ('thermal', fusion.thermal),
                                 ('concat_input', fusion.projection))
        ]
        try:
            model.eval()
            with torch.no_grad():
                image = FusionTrainer.preprocess_batch(self, batch)['img']
                decoded, predictions = model(image)
                if decoded.shape[1] != 4 + head.nc or not torch.isfinite(decoded).all():
                    raise RuntimeError('La detección de M5 no coincide con sus clases')
                self.report['val_feature_maps'] = check_head_forward(
                    predictions['feats'], predictions, self.args.imgsz, classes=head.nc,
                )
        finally:
            for hook in branch_hooks:
                hook.remove()
            model.train()
        resolution = [self.args.imgsz // 4] * 2
        if (shapes.get('rgb', [None, None]) != shapes.get('thermal')
                or shapes['rgb'][1:] != [32, *resolution]
                or shapes.get('concat_input', [None])[1:] != [64, *resolution]):
            raise RuntimeError(f'Formas inesperadas en la fusión: {shapes}')
        self.report['fusion_feature_shapes'] = shapes
        self.head_hook = head.register_forward_hook(self.check_training_head)

    @staticmethod
    def capture_shape(shapes, name):
        def hook(_module, inputs, output):
            tensor = inputs[0] if name == 'concat_input' else output
            shapes[name] = list(tensor.shape)
        return hook

    def optimizer_step(self):
        if self.first_step_verified:
            return super().optimizer_step()

        fusion = self.model.model[0]
        parameters = {'rgb': fusion.rgb[0].conv.weight, 'thermal': fusion.thermal[0].conv.weight,
                      'projection': fusion.projection.weight}
        if 'train_feature_maps' not in self.report or not torch.isfinite(self.loss):
            raise RuntimeError('M5 no produjo un forward de entrenamiento finito')
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        if any(not torch.isfinite(g).all() for g in gradients):
            raise RuntimeError('M5 produjo gradientes no finitos')
        if any(p.grad is None or not torch.any(p.grad != 0) for p in parameters.values()):
            raise RuntimeError('Ambas ramas y la proyección deben recibir gradientes')
        before = {name: p.detach().clone() for name, p in parameters.items()}
        norms = {name: float(p.grad.norm()) for name, p in parameters.items()}
        FusionTrainer.optimizer_step(self)
        self.budget['updates'] += 1
        changes = {name: float((p.detach() - before[name]).abs().max()) for name, p in parameters.items()}
        if any(change <= 0 or not torch.isfinite(parameters[name]).all() for name, change in changes.items()):
            raise RuntimeError('No se actualizaron parámetros de ambas ramas y la proyección')

        self.head_hook.remove()
        self.first_step_verified = True
        self.report.update(first_optimizer_step_verified=True, loss=float(self.loss.detach()),
                           branch_gradient_norms=norms, branch_max_weight_change=changes, device=str(self.device))
        path = self.save_dir / 'first_step.json'
        write_json(path, self.report)
        print(f'Actualización de M5 verificada en {path}', flush=True)
        if self.smoke_only:
            raise SmokeStepComplete

    def finish_smoke(self):
        atomic_checkpoint(self.last, {'model': deepcopy(self.model).float().cpu(), 'train_args': vars(self.args)})
        restored, _ = load_checkpoint(self.last, device=self.device)
        for key, value in self.model.model[0].state_dict().items():
            torch.testing.assert_close(restored.model[0].state_dict()[key], value, rtol=0, atol=0)
        self.validator.args.plots = False
        self.validator(model=self.last)
        if self.validator.seen != self.manifest['counts']['val']['pairs']:
            raise RuntimeError('El validador de M5 no consumió la sonda prevista')
        self.report.update(checkpoint_roundtrip=True, validator_images=self.validator.seen,
                           smoke_seconds=self.elapsed())
        write_json(self.save_dir / 'first_step.json', self.report)

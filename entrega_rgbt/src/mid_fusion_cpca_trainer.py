"""Verificación de CPCA y conservación de checkpoints completos por época."""

import torch
from ultralytics.nn.tasks import load_checkpoint

from src.mid_fusion_trainer import MidFusionTrainer
from src.models.mid_fusion_cpca import CPCA, build_mid_fusion_cpca
from src.models.yolo11n import P3WithAttention, p3_node
from src.transfer_trainer import write_json


class MidFusionCPCATrainer(MidFusionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_mid_fusion_cpca(cfg, self.data['names'], weights, verbose)

    def check_setup(self, trainer):
        node = p3_node(self.model)
        block = self.model.model[node]
        if not isinstance(block, P3WithAttention) or not isinstance(block.attention, CPCA):
            raise RuntimeError('M6 requiere CPCA en el mapa P3 de Detect')
        trace = {}

        def check_attention(_module, inputs, output):
            before = inputs[0]
            expected = (64, self.args.imgsz // 8, self.args.imgsz // 8)
            if (output.shape != before.shape or tuple(output.shape[1:]) != expected
                    or not torch.isfinite(output).all() or torch.equal(before, output)):
                raise RuntimeError('CPCA debe modificar el mapa P3 y conservar su forma')
            if 'output' in trace:
                raise RuntimeError('La inferencia debe ejecutar CPCA una sola vez')
            trace['output'] = output

        def check_consumer(destination, features):
            if features is not trace.get('output'):
                raise RuntimeError(f'{destination} no recibió el mapa P3 producido por CPCA')
            trace[destination] = True

        head = self.model.model[-1]
        hooks = [
            block.attention.register_forward_hook(check_attention),
            self.model.model[node + 1].register_forward_pre_hook(
                lambda _module, inputs: check_consumer('path_to_p4', inputs[0])),
            head.register_forward_pre_hook(
                lambda _module, inputs: check_consumer('detect_p3', inputs[0][0])),
        ]
        try:
            super().check_setup(trainer)
        finally:
            for hook in hooks:
                hook.remove()
        if not trace.get('path_to_p4') or not trace.get('detect_p3'):
            raise RuntimeError('CPCA debe alimentar el detector P3 y la ruta hacia P4')
        self.report['cpca_flow'] = {'node': node, 'shape': list(trace['output'].shape),
                                    'path_to_p4': node + 1, 'detect': head.i,
                                    'detect_inputs': head.f, 'strides': head.stride.tolist()}

    def optimizer_step(self):
        if self.first_step_verified:
            return super().optimizer_step()
        cpca = self.model.model[p3_node(self.model)].attention
        layers = {'channel': cpca.channel_mlp[2].weight, 'spatial': cpca.local.weight, 'mix': cpca.mix.weight}
        if any(p.grad is None or not torch.isfinite(p.grad).all() or not torch.any(p.grad)
               for p in layers.values()):
            raise RuntimeError('CPCA debe recibir gradientes finitos en canal y espacio')
        before = {name: p.detach().clone() for name, p in layers.items()}
        self.report['cpca_gradient_norms'] = {name: float(p.grad.norm()) for name, p in layers.items()}
        try:
            super().optimizer_step()
        finally:
            if self.first_step_verified:
                changes = {name: float((p.detach() - before[name]).abs().max()) for name, p in layers.items()}
                if any(change <= 0 for change in changes.values()):
                    raise RuntimeError('Los pesos de CPCA deben actualizarse en el primer paso')
                self.report['cpca_max_weight_change'] = changes
                write_json(self.save_dir/'first_step.json', self.report)

    def setup_model(self):
        checkpoint = super().setup_model()
        if self.resume and self.report['configuration']['save_all']:
            self.archive_epoch(self.budget['epochs_completed'])
        return checkpoint

    def finish_smoke(self):
        super().finish_smoke()
        restored, _ = load_checkpoint(self.last, device=self.device)
        node = p3_node(self.model)
        restored_attention = restored.model[node].attention
        for key, value in self.model.model[node].attention.state_dict().items():
            torch.testing.assert_close(restored_attention.state_dict()[key], value, rtol=0, atol=0)
        self.report['cpca_checkpoint_roundtrip'] = True
        write_json(self.save_dir/'first_step.json', self.report)

    def save_model(self):
        saved = super().save_model()
        if saved and self.report['configuration']['save_all']:
            self.archive_epoch(self.epoch + 1)
        return saved

    def archive_epoch(self, epoch):
        # last.pt se reemplaza atómicamente en cada guardado. El enlace retiene el archivo de esta época.
        output = self.last.with_name(f'epoch_{epoch:03d}.pt')
        if output.is_file() and output.samefile(self.last):
            return
        pending = output.with_suffix('.link.tmp')
        pending.unlink(missing_ok=True)
        pending.hardlink_to(self.last)
        pending.replace(output)

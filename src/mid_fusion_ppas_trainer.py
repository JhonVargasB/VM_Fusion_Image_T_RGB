"""Comprobación de las tres ramas PPAS dentro del grafo efectivo de M7."""

import torch
from ultralytics.nn.tasks import load_checkpoint

from src.mid_fusion_cpca_trainer import MidFusionCPCATrainer
from src.models.mid_fusion_ppas import PPAS, build_mid_fusion_ppas
from src.transfer_trainer import write_json


class MidFusionPPASTrainer(MidFusionCPCATrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_mid_fusion_ppas(cfg, self.data['names'], weights, verbose)

    def check_setup(self, trainer):
        fusion, ppas, downstream = self.model.model[:3]
        if not isinstance(ppas, PPAS):
            raise RuntimeError('M7 requiere PPAS después de la proyección RGB–T')
        trace = {}
        branches = {'local': ppas.local_patches, 'global': ppas.global_patches, 'serial': ppas.serial}

        def check_branch(name):
            def inspect(_module, inputs, output):
                if (name in trace or inputs[0] is not trace.get('projected')
                        or output.shape != inputs[0].shape or not torch.isfinite(output).all()):
                    raise RuntimeError(f'La rama PPAS {name} debe recibir y conservar el mapa P2')
                trace[name] = list(output.shape)
            return inspect

        def check_ppas(_module, inputs, output):
            expected = (32, self.args.imgsz // 4, self.args.imgsz // 4)
            if (tuple(output.shape[1:]) != expected or not torch.isfinite(output).all()
                    or torch.equal(output, inputs[0])):
                raise RuntimeError('PPAS debe modificar el mapa fusionado P2 y conservar su forma')
            trace['output'] = output

        def check_downstream(_module, inputs):
            if inputs[0] is not trace.get('output'):
                raise RuntimeError('El backbone no recibió la salida de PPAS')
            trace['consumed'] = True

        hooks = [
            fusion.register_forward_hook(lambda _module, _inputs, output: trace.update(projected=output)),
            ppas.register_forward_hook(check_ppas),
            downstream.register_forward_pre_hook(check_downstream),
            *(module.register_forward_hook(check_branch(name)) for name, module in branches.items()),
        ]
        try:
            super().check_setup(trainer)
        finally:
            for hook in hooks:
                hook.remove()
        if not trace.get('consumed') or not branches.keys() <= trace.keys():
            raise RuntimeError('La inferencia debe atravesar las tres ramas y consumir su salida')
        self.report['ppas_flow'] = {'node': ppas.i, 'input_from': fusion.i, 'output_to': downstream.i,
                                    'output_shape': list(trace['output'].shape),
                                    'branches': {name: trace[name] for name in branches}}

    def optimizer_step(self):
        if self.first_step_verified:
            return super().optimizer_step()
        ppas = self.model.model[1]
        layers = {'local': ppas.local_patches.mlp[-1].weight, 'global': ppas.global_patches.mlp[-1].weight,
                  'serial': ppas.serial[-1].conv.weight, 'channel': ppas.channel_mlp[-1].weight,
                  'spatial': ppas.spatial.weight}
        if any(p.grad is None or not torch.isfinite(p.grad).all() or not torch.any(p.grad)
               for p in layers.values()):
            raise RuntimeError('Las tres ramas y la atención de PPAS deben recibir gradientes finitos')
        before = {name: p.detach().clone() for name, p in layers.items()}
        self.report['ppas_gradient_norms'] = {name: float(p.grad.norm()) for name, p in layers.items()}
        try:
            super().optimizer_step()
        finally:
            if self.first_step_verified:
                changes = {name: float((p.detach() - before[name]).abs().max()) for name, p in layers.items()}
                if any(change <= 0 for change in changes.values()):
                    raise RuntimeError('Los pesos de PPAS deben actualizarse en el primer paso')
                self.report['ppas_max_weight_change'] = changes
                write_json(self.save_dir/'first_step.json', self.report)

    def finish_smoke(self):
        super().finish_smoke()
        restored, _ = load_checkpoint(self.last, device=self.device)
        restored_ppas = restored.model[1]
        for key, value in self.model.model[1].state_dict().items():
            torch.testing.assert_close(restored_ppas.state_dict()[key], value, rtol=0, atol=0)
        self.report['ppas_checkpoint_roundtrip'] = True
        write_json(self.save_dir/'first_step.json', self.report)

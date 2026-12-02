"""Compuerta espacial neutra al inicio para estudiar la fusión P2 de M5."""

import torch
from torch import nn

from src.models.mid_fusion import P2Fusion, install_node


class SpatialP2Fusion(P2Fusion):
    def __init__(self, original):
        projection = original.projection
        channels = projection.out_channels
        super().__init__(original.rgb, original.thermal, channels)
        self.projection = projection
        self.gate = nn.Conv2d(2*channels,1,1,device=projection.weight.device,dtype=projection.weight.dtype)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, image):
        rgb = self.rgb(image[:, :3])
        thermal = self.thermal(image[:, 3:])
        weight = self.gate(torch.cat((rgb,thermal),dim=1)).sigmoid()
        return self.projection(torch.cat((rgb*(2*weight), thermal*(2*(1-weight))),dim=1))


def install_spatial_gate(model):
    """Reemplazar solamente P2. Esta función opera sobre el modelo entregado."""
    fusion = model.model[0]
    if isinstance(fusion,SpatialP2Fusion) and model.yaml.get('rgbt_gate') == 'spatial_p2':
        return model
    if (type(fusion) is not P2Fusion or model.yaml.get('rgbt_attention')
            or model.yaml.get('rgbt_splicing') or model.yaml.get('rgbt_gate')):
        raise ValueError('La compuerta requiere el M5 de concatenación')
    node = SpatialP2Fusion(fusion).train(fusion.training)
    install_node(model.model,0,node)
    model.yaml['rgbt_gate'] = 'spatial_p2'
    model.transfer_report['adaptive_fusion'] = {'node':0, 'parameters':sum(p.numel() for p in node.gate.parameters()),
                                              'rgb_and_thermal_gate_init':.5}
    return model

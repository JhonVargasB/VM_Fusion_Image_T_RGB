"""M5 experimental con una salida Detect P2 y transferencia de las ramas restantes."""

from copy import deepcopy

import torch
from torch import nn
from ultralytics.nn.modules import C3k2, Concat, Conv, Detect

from src.models.mid_fusion import build_mid_fusion


SCALES={'m5-p2':(4,8,16,32),'m5-p2-no-p5':(4,8,16)}


def node(layer,index,source):
    layer.i,layer.f=index,source
    layer.type=type(layer).__name__
    layer.np=sum(p.numel() for p in layer.parameters())
    return layer


def build_small(cfg,names,weights,variant,verbose=False):
    strides=SCALES[variant]
    if weights.yaml.get('small_object_variant')==variant:
        if weights.names!=names:
            raise ValueError('Clases incompatibles para la variante P2')
        return deepcopy(weights)
    base=build_mid_fusion(cfg,names,weights,verbose=False)
    head=base.model[-1]
    if head.f!=[16,19,22] or head.stride.tolist()!=[8,16,32] or len(base.model)!=24:
        raise ValueError('Grafo M5 diferente del esperado para añadir la salida P2')
    layers=list(base.model[:23 if len(strides)==4 else 20])
    first=len(layers)
    p2_path=[
        (Conv(64,32,1),16),
        (nn.Upsample(scale_factor=2,mode='nearest'),-1),
        (Concat(1),[-1,2]),
        (C3k2(96,64,n=1,c3k=False),-1),
    ]
    for layer,parent in p2_path:
        layers.append(node(layer,len(layers),parent))
    neck=[first+3,*head.f[:len(strides)-1]]
    target=Detect(nc=len(names),ch=[64,64,128,256][:len(strides)])
    target.stride=torch.tensor(strides,dtype=torch.float32)
    target.bias_init()
    target.cv2=nn.ModuleList([target.cv2[0],*deepcopy(list(head.cv2)[:len(strides)-1])])
    target.cv3=nn.ModuleList([target.cv3[0],*deepcopy(list(head.cv3)[:len(strides)-1])])
    target.dfl=deepcopy(head.dfl)
    layers.append(node(target,len(layers),neck))
    base.model=nn.Sequential(*layers)
    base.save=sorted({parent%layer.i for layer in layers if layer.i for parent in
                      (layer.f if isinstance(layer.f,list) else [layer.f]) if parent!=-1})
    base.stride=target.stride
    base.yaml.update(small_object_variant=variant)
    base.transfer_report['detection_levels']={'features':neck,'strides':list(strides),
        'copied_detection_strides':list(strides[1:]),'new_neck_nodes':list(range(first,first+4)),
        'initialization':'P2 con inicialización nativa de Conv/C3k2 y sesgos Detect; ramas de escalas restantes copiadas'}
    return base


def verify_graph(model,size=128):
    head=model.model[-1]
    observed=[]
    def capture(_module,args):
        observed.extend(tuple(x.shape[-2:]) for x in args[0])
    handle=head.register_forward_pre_hook(capture)
    reference=next(model.parameters())
    try:
        with torch.inference_mode():
            model.eval()
            output,_=model(torch.zeros(1,4,size,size,device=reference.device,dtype=reference.dtype))
    finally:
        handle.remove()
    strides=head.stride.tolist()
    expected=[(size//int(stride),)*2 for stride in strides]
    if observed!=expected or output.shape[1:]!=(4+head.nc,sum(w*h for w,h in expected)):
        raise RuntimeError(f'El grafo real no ofrece los mapas configurados: {observed}')
    return {'strides':strides,'feature_shapes':observed,'head_sources':head.f}

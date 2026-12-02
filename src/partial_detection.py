"""Pérdida YOLO aislada con supervisión negativa explícita."""

from pathlib import Path

import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors


STATES={'exhaustive','absent','positive_only','unknown'}


def validate_entry(entry,nc,present):
    states=entry['states']
    if len(states)!=nc or not set(states)<=STATES:
        raise ValueError('Se requiere un estado por clase')
    if any(states[c]=='absent' for c in present) or any(
        state=='positive_only' and c not in present for c,state in enumerate(states)
    ):
        raise ValueError('El estado contradice las cajas confiables')
    for region in entry.get('ignore',[]):
        x1,y1,x2,y2=region['xyxy']
        if not (0<=x1<x2<=1 and 0<=y1<y2<=1) or not set(region['classes'])<=set(range(nc)):
            raise ValueError('Región ambigua inválida')
    return [state in ('exhaustive','absent') for state in states]


def known_negatives(batch,entries,nc,points):
    mask=[]
    for index,file in enumerate(batch['im_file']):
        entry=entries.get(Path(file).stem)
        if entry is None:
            mask.append(torch.ones(len(points),nc,device=points.device,dtype=torch.bool))
            continue
        target=batch['cls'].flatten()[batch['batch_idx'].flatten()==index]
        present=set(map(int,target.tolist()))
        flags=validate_entry(entry,nc,present)
        allowed=torch.tensor(flags,device=points.device).expand(len(points),nc).clone()
        original_h,original_w=batch['ori_shape'][index]
        (sy,sx),(px,py)=batch['ratio_pad'][index]
        for region in entry.get('ignore',[]):
            x1,y1,x2,y2=region['xyxy']
            xx=points[:,0]
            yy=points[:,1]
            inside=(xx>=x1*original_w*sx+px)&(xx<x2*original_w*sx+px)&(
                    yy>=y1*original_h*sy+py)&(yy<y2*original_h*sy+py)
            allowed[inside[:,None]&torch.isin(torch.arange(nc,device=points.device),torch.tensor(
                region['classes'],device=points.device))[None,:]]=False
        mask.append(allowed)
    return torch.stack(mask)


def masked_bce(raw,scores,allowed):
    return raw*(allowed | (scores>0)).to(dtype=raw.dtype)


class PartialDetectionLoss(v8DetectionLoss):
    """Mantener TAL, regresión, DFL y normalización de la implementación oficial."""

    def __init__(self,model,entries):
        super().__init__(model)
        self.entries=entries

    def get_assigned_targets_and_loss(self,preds,batch):
        if not any(Path(f).stem in self.entries for f in batch['im_file']):
            return super().get_assigned_targets_and_loss(preds,batch)
        points,strides=make_anchors(preds['feats'],self.stride,.5)
        allowed=known_negatives(batch,self.entries,self.nc,points*strides)
        bce=self.bce
        # Aplicar el filtro únicamente a la BCE que calcula el criterio nativo.
        self.bce=lambda logits,targets:masked_bce(bce(logits,targets),targets,allowed)
        try:
            return super().get_assigned_targets_and_loss(preds,batch)
        finally:
            self.bce=bce

"""Muestreo determinista por época con presupuesto fijo."""

from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
from torch.utils.data import Sampler

from src.transfer_metrics import area_group


FACTORS={'uniform','domain','event','class','size','temporal'}


def attributes(path,row,label):
    domain=row.get('dataset') or 'rgbt3m'
    sequence=str(row.get('sequence') or row.get('video_id') or row.get('group') or Path(path).stem)
    event=str(row.get('event') or row.get('group') or sequence)
    index=row.get('frame')
    if index is None:
        m=re.search(r'_frame_(\d+)$',Path(path).stem)
        index=int(m[1]) if m else None
    cls=tuple(sorted(set(map(int,label['cls'].reshape(-1))))) or ('background',)
    sizes=tuple(sorted({area_group(float(w*h)) for _,_,w,h in label['bboxes']})) or ('background',)
    return {'domain':domain,'event':f'{domain}/{event}','sequence':f'{domain}/{sequence}',
            'class':cls,'size':sizes,'temporal':f'{domain}/{sequence}/{index//12 if index is not None else Path(path).stem}'}


def sampler_records(dataset):
    return [attributes(path,dataset.pairs[Path(path).stem],label)
            for path,label in zip(dataset.im_files,dataset.labels,strict=True)]


class BudgetSampler(Sampler):
    def __init__(self,records,draws,seed,factors=('uniform',),sequence_cap=None):
        if not records or draws<1 or not factors or not set(factors)<=FACTORS:
            raise ValueError('Presupuesto o factores de muestreo inválidos')
        if sequence_cap is not None and not 0<sequence_cap<=1:
            raise ValueError('El límite por secuencia debe estar en (0,1]')
        self.records,self.draws,self.seed=records,draws,seed
        self.epoch=0
        weights=[]
        for key in sorted(set(factors)-{'uniform'}):
            memberships=[r[key] if isinstance(r[key],tuple) else (r[key],) for r in records]
            counts=Counter(k for row in memberships for k in row)
            weights.append(np.asarray([sum(1/counts[k] for k in row)/len(row) for row in memberships]))
        self.weights=np.exp(np.log(weights).mean(0)) if weights else np.ones(len(records))
        self.groups=defaultdict(list)
        for index,r in enumerate(records):
            self.groups[r['sequence']].append(index)
        self.cap=None if sequence_cap is None else int(draws*sequence_cap)
        if self.cap is not None and self.cap*len(self.groups)<draws:
            raise ValueError('Límite por secuencia incompatible con el presupuesto')

    def __len__(self):
        return self.draws

    def set_epoch(self,epoch):
        self.epoch=epoch

    def __iter__(self):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch]))
        weights=self.weights
        if self.cap is None:
            selected=rng.choice(len(weights),self.draws,replace=self.draws>len(weights),p=weights/weights.sum())
        else:
            groups=list(self.groups.values())
            mass=np.asarray([sum(weights[ids]) for ids in groups])
            counts=np.zeros(len(groups),dtype=int)
            for _ in range(self.draws):
                pos=rng.choice(len(groups),p=mass/mass.sum())
                counts[pos]+=1
                if counts[pos]==self.cap:
                    mass[pos]=0.
            selected=np.concatenate([rng.choice(ids,n,replace=n>len(ids),p=weights[ids]/sum(weights[ids]))
                                     for ids,n in zip(groups,counts) if n])
            rng.shuffle(selected)
        return iter(selected.tolist())


def distribution(records):
    counters={k:Counter() for k in ('domain','event','sequence','class','size','temporal')}
    for row in records:
        for key,counter in counters.items():
            value=row[key]
            counter.update(value if isinstance(value,tuple) else (value,))
    return {k:dict(c) for k,c in counters.items()}

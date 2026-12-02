"""Ejemplos de aumento y mediciones comparables de las cabezas de M5."""

import argparse
from dataclasses import replace
from pathlib import Path
import random
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import nms,ops

from datos import NAMES,dataset_config,training_options
from experiments.multidomain import source
from experiments.thermal_profiles import estimate_network_flops
from experiments.train_mid_fusion_cpca import initial_weights
from experiments.train_transfer import device_for
from src.experimental_augment import PROFILES,ExperimentalDataset
from src.models.mid_fusion import build_mid_fusion
from src.models.mid_fusion_small import SCALES,build_small,verify_graph
from src.transfer_trainer import write_json


def benchmark(a):
    weights=initial_weights(a.weights)
    starting,_=load_checkpoint(weights,device=torch.device('cpu'))
    device=device_for(a.device)
    torch.set_num_threads(4)
    if device.type=='cuda':
        torch.empty(1,device=device)  # Crear el contexto antes de reiniciar el medidor.
    a.output.mkdir(parents=True)
    results={}
    for variant in ('m5',*SCALES):
        cfg='yolo11n.yaml'
        model=build_mid_fusion(cfg,NAMES,starting,verbose=False) if variant=='m5' else build_small(cfg,NAMES,starting,variant)
        parameters=sum(p.numel() for p in model.parameters())
        flops,method=estimate_network_flops(model.eval())
        if device.type=='cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model=model.to(device).fuse(verbose=False).eval()
        graph=verify_graph(model)
        x=torch.zeros(1,4,640,640,device=device)
        def stamp():
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            return perf_counter()
        latencies=[]
        with torch.inference_mode():
            for index in range(5+a.repeats):
                t=stamp()
                predicted,_=model(x)
                nms.non_max_suppression(predicted,conf_thres=.25,iou_thres=.7,max_det=300)
                elapsed=(stamp()-t)*1000
                if index>=5:
                    latencies.append(elapsed)
        results[variant]={**graph,'parameters':parameters,'network_gflops':flops,'flops_method':method,
                          'latency_ms_p50':float(np.median(latencies)),
                          'latency_ms_p95':float(np.percentile(latencies,95)),
                          'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                          'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None}
        del model,x,predicted
        print(variant,results[variant],flush=True)
    write_json(a.output/'benchmark.json',{'device':str(device),
       'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
       'scope':'tensor sintético preasignado, FP32, modelo fusionado, forward y NMS, 640, batch 1',
       'repeats':a.repeats,'results':results})


def examples(a):
    source(a.data,fold=True)
    a.output.mkdir(parents=True)
    data=dataset_config(a.data)
    args=get_cfg(overrides={**training_options(),'imgsz':a.imgsz,'task':'detect'})
    mapping={'geom':'geometry','rgb':'rgb','thermal':'thermal','mosaic':'mosaic','copy':'copy_paste',
             'dropout':'dropout','registration':'misregistration'}
    examples_metadata={}
    for name,cfg in PROFILES.items():
        random.seed(951)
        np.random.seed(951)
        if name in mapping:
            cfg=replace(cfg,**{mapping[name]:1.})  # Forzar el intento para las láminas, con sus salvaguardas.
        ds=ExperimentalDataset(img_path=str(Path(data['path'])/data['train']),imgsz=a.imgsz,
                               batch_size=2,augment=True,hyp=args,rect=False,stride=32,pad=0,
                               task='detect',data=data,config=cfg)
        views=[]
        samples=[]
        for index in np.linspace(0,len(ds)-1,6,dtype=int):
            item=ds[int(index)]
            image=item['img'].numpy().transpose(1,2,0)
            rgb=np.ascontiguousarray(image[:,:,:3][:,:,::-1])
            t=cv2.cvtColor(image[:,:,3],cv2.COLOR_GRAY2BGR)
            bboxes=(ops.xywh2xyxy(item['bboxes']).numpy()*a.imgsz).astype(int)
            for panel in (rgb,t):
                for (x1,y1,x2,y2),cls in zip(bboxes,item['cls'].flatten().tolist()):
                    cv2.rectangle(panel,(x1,y1),(x2,y2),(100,225,90),1)
                    cv2.putText(panel,NAMES[int(cls)],(x1,max(11,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,
                                .35,(100,225,90),1,cv2.LINE_AA)
            views.append(np.hstack((rgb,t)))
            samples.append({'id':Path(item['im_file']).stem,'sources':item['mix_sources'],'targets':len(bboxes)})
        cv2.imwrite(str(a.output/f'{name}.jpg'),np.vstack(views))
        examples_metadata[name]=samples
    write_json(a.output/'examples.json',examples_metadata)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('benchmark')
    b.add_argument('--output',type=Path,required=True)
    b.add_argument('--device',default='0')
    b.add_argument('--weights',type=Path)
    b.add_argument('--repeats',type=int,default=30)
    panel=sub.add_parser('examples')
    panel.add_argument('--output',type=Path,required=True)
    panel.add_argument('--imgsz',type=int,default=320)
    panel.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    (benchmark if a.command=='benchmark' else examples)(a)


if __name__=='__main__':
    main()

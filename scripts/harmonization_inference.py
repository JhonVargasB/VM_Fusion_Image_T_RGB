"""Inferencia del piloto de anotación. Consume 360 imágenes RGB locales."""

import argparse
from pathlib import Path
import re
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

from scripts.harmonize_datasets import dump
from scripts.review_harmonized import load_review, read
from src.harmonization_sources import AUXILIARY, PROJECT_DIR, area, clipped
from src.transfer_data import digest

PILOT = PROJECT_DIR/'artifacts/harmonization_pilot_v1'
MODELS = PROJECT_DIR/'artifacts/harmonization_annotators'
CACHE = PROJECT_DIR/'artifacts/harmonization_auto_inference.json'
ONNX_MODELS = {
    'r3e6': {
        'file':'fire_smoke_r3e6_768.onnx', 'size':768, 'names':['fire','smoke'],
        'sha256':'e887a759bcc65c89803c8ea0aa3d8891bcb0e60a5fd334433b2d6d912ba3bc79',
        'source':'https://github.com/Supakorn289/fire-smoke-detection-r3e6/releases/tag/v1.0.0-r3e6',
    },
    'v6a': {
        'file':'firesmock_v6a.onnx', 'size':1280, 'names':['smoke'],
        'sha256':'a57792ebf357366d93c1ab01f9e9054c306ed2fad6cddf8df5fc2bd2df9005bf',
        'source':'https://huggingface.co/TianchenGuan/FireSmockDetect-models/tree/72fa71650cdaced5b9fd712e7df8a0ff4dc846ec/v6A_y11n',
    },
}
FLOOR = .20
NMS = .55
FORBIDDEN = re.compile(r'(?i)(?:^|[/_])(?:holdout_video0*9|video0*(?:1|9)_frame_|fireman[-_])')


def check_scope(item):
    if item['dataset'] not in AUXILIARY or any(
        FORBIDDEN.search(str(name))
        for name in (item['id'],item['stem'],*item['paths'].values()) if name
    ):
        raise ValueError(f'Fuente reservada en este piloto: {item["id"]}')


class Resources:
    def __init__(self, device):
        self.cuda = None if str(device)=='cpu' else torch.device(f'cuda:{int(device)}')
        self.process = psutil.Process()
        self.stop = Event()

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize(self.cuda)
            torch.cuda.reset_peak_memory_stats(self.cuda)
        self.peak = self.initial = self.process.memory_info().rss
        self.start = perf_counter()
        self.thread = Thread(target=self.measure,daemon=True)
        self.thread.start()
        return self

    def measure(self):
        while not self.stop.wait(.012):
            self.peak = max(self.peak,self.process.memory_info().rss)

    def __exit__(self,*_):
        if self.cuda:
            torch.cuda.synchronize(self.cuda)
        self.seconds = round(perf_counter()-self.start,3)
        self.stop.set()
        self.thread.join()

    def stats(self):
        return {
            'wall_seconds':self.seconds,
            'process_rss_peak_mib':round(self.peak/2**20,2),
            'process_rss_growth_mib':round((self.peak-self.initial)/2**20,2),
            'torch_vram_peak_allocated_mib':round(torch.cuda.max_memory_allocated(self.cuda)/2**20,2) if self.cuda else None,
            'torch_vram_peak_reserved_mib':round(torch.cuda.max_memory_reserved(self.cuda)/2**20,2) if self.cuda else None,
            'device':torch.cuda.get_device_name(self.cuda) if self.cuda else 'cpu',
        }


def load_rgb(item):
    rgb = cv2.imread(item['paths']['rgb'],cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None or rgb.shape[:2]!=(item['height'],item['width']):
        raise ValueError(f'Media fuera de la rejilla del piloto: {item["id"]}')
    return rgb


def normalized_box(xyxy, rgb):
    h,w = rgb.shape[:2]
    return clipped(np.asarray(xyxy,dtype=float)/[w,h,w,h])


def candidates(boxes, name, cls, score):
    if area(boxes)<=0:
        return None
    return {'class':cls,'xyxy':boxes,'confidence':round(float(score),6),'method':name}


def onnx_predictions(model,image,size,names,method):
    h,w=image.shape[:2]
    ratio=min(size/h,size/w)
    ww,hh=round(w*ratio),round(h*ratio)
    dx,dy=(size-ww)//2,(size-hh)//2
    canvas=cv2.copyMakeBorder(cv2.resize(image,(ww,hh),interpolation=cv2.INTER_LINEAR),
                              dy,size-hh-dy,dx,size-ww-dx,cv2.BORDER_CONSTANT,value=(114,114,114))
    model.setInput(cv2.dnn.blobFromImage(canvas,1/255,swapRB=True))
    out=model.forward()
    if out.ndim!=3 or out.shape[:2]!=(1,4+len(names)) or not np.isfinite(out).all():
        raise ValueError(f'Salida ONNX incompatible: {method} {out.shape}')
    out=out[0].T
    cls=out[:,4:].argmax(axis=1)
    scores=out[:,4:].max(axis=1)
    if scores.max()>1.0001 or scores.min()<0:
        raise ValueError('El exportado no produce puntuaciones en [0,1]')
    detections=[]
    for i,label in enumerate(names):
        keep=(cls==i)&(scores>=FLOOR)
        rows,conf=out[keep,:4],scores[keep]
        if not len(rows):
            continue
        x,y,ww,hh=rows.T
        corners=np.stack((x-ww/2,y-hh/2,ww,hh),axis=1)
        inds=cv2.dnn.NMSBoxes(corners.tolist(),conf.tolist(),FLOOR,NMS)
        for j in sorted(np.asarray(inds,dtype=int).ravel(),key=lambda j:-conf[j])[:100]:
            a,b,c,d=corners[j]
            xyxy=[(a-dx)/ratio,(b-dy)/ratio,(a+c-dx)/ratio,(b+d-dy)/ratio]
            if box:=candidates(normalized_box(xyxy,image),method,label,conf[j]):
                detections.append(box)
    return detections


def detect_onnx(items,spec,method,root):
    path=root/spec['file']
    if digest(path)!=spec['sha256']:
        raise ValueError(f'El SHA-256 de {path} no coincide con la versión publicada')
    with Resources('cpu') as measure:
        model=cv2.dnn.readNetFromONNX(str(path))
        detections={}
        for idx,item in enumerate(items,1):
            detections[item['id']]=onnx_predictions(model,load_rgb(item),spec['size'],spec['names'],method)
            if idx%120==0:
                print(f'{method}: {idx}/{len(items)}',flush=True)
        del model
    return detections,{**spec,**measure.stats(),'confidence_floor':FLOOR,'nms_iou':NMS,'batch':1,
                       'weights_mib':round(path.stat().st_size/2**20,2),'backend':'OpenCV DNN CPU'}


def detect_people(items,weights,device):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    with Resources(device) as measure:
        model=YOLO(str(weights))
        if len(model.names)!=80 or model.names.get(0)!='person':
            raise ValueError('Se requieren pesos COCO de YOLO con la clase persona')
        detections={}
        for i in range(0,len(items),4):
            batch=items[i:i+4]
            frames=[load_rgb(it) for it in batch]
            outputs=model.predict(source=frames,classes=[0],conf=.12,iou=NMS,imgsz=640,
                                  batch=4,device=device,stream=True,save=False,verbose=False)
            for item,p in zip(batch,outputs,strict=True):
                detections[item['id']]=[box for coords,score in zip(p.boxes.xyxyn.tolist(),p.boxes.conf.tolist())
                                       if (box:=candidates(clipped(coords),'yolo11n_coco_rgb','person',score))]
        del model
    return detections,{**measure.stats(),'names':['person'],'confidence_floor':.12,'nms_iou':NMS,'batch':4,
                       'size':640,'weights_mib':round(weights.stat().st_size/2**20,2),'sha256':digest(weights),
                       'backend':'Ultralytics'}


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.device!='cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no está disponible. Usa --device cpu para CUDA ausente')
    items,_=load_review(args.pilot)
    groups={d:[i for i in items.values() if i['dataset']==d] for d in AUXILIARY}
    if any(len(v)!=120 for v in groups.values()):
        raise ValueError('El piloto automatizado espera las 120 muestras ya seleccionadas por dominio')
    selected=[item for cohort in groups.values() for item in cohort]
    for item in selected:
        check_scope(item)
        image=item['paths']['rgb']
        if digest(image)!=item['hashes'][image] or item['orientation'] not in (0,1):
            raise ValueError(f'Fuente cambiada o sin referencia RGB válida: {item["id"]}')
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    meta, detections={},{}
    for method,spec in ONNX_MODELS.items():
        detections[method],meta[method]=detect_onnx(selected,spec,method,args.models)
    detections['person'],meta['person']=detect_people(selected,args.weights,args.device)
    dump(args.output,{'pilot_fingerprint':read(args.pilot)['fingerprint'],'models':meta,'detections':detections,
                      'opencv':cv2.__version__,'torch':str(torch.__version__)})
    print(args.output,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,default=PILOT/'pilot.json')
    parser.add_argument('--models',type=Path,default=MODELS)
    parser.add_argument('--weights',type=Path,default=Path.home()/'yolo11n.pt')
    parser.add_argument('--output',type=Path,default=CACHE)
    parser.add_argument('--device',default='cpu')
    run(parser.parse_args())


if __name__=='__main__':
    main()

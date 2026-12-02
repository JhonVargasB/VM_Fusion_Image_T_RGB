"""Aumentos aislados para PairedDataset. Geometría de cajas en píxeles XYXY."""

from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import numpy as np
from ultralytics.data.augment import Compose, Format, LetterBox
from ultralytics.utils.instance import Instances

from datos import PairedDataset
from src.thermal_profiles import A1_LIMITS


@dataclass(frozen=True)
class Augment:
    geometry: float = 0
    rgb: float = 0
    thermal: float = 0
    mosaic: float = 0
    copy_paste: float = 0
    dropout: float = 0
    misregistration: float = 0
    strength: float = 1

    def __post_init__(self):
        if not all(0<=x<=1 for x in vars(self).values()):
            raise ValueError('Probabilidades e intensidad deben pertenecer a [0,1]')


PROFILES = {
    'control':Augment(),
    'geom':Augment(geometry=.65),
    'rgb':Augment(rgb=.65),
    'thermal':Augment(thermal=.65),
    'mosaic':Augment(mosaic=.30),
    'copy':Augment(copy_paste=.30),
    'dropout':Augment(dropout=.25),
    'registration':Augment(misregistration=.35),
    'combined':Augment(geometry=.65,rgb=.55,thermal=.55,mosaic=.18,copy_paste=.12,dropout=.12,misregistration=.20),
}


def warp_pair(image, boxes, matrix):
    h,w=image.shape[:2]
    if len(boxes):
        corners=boxes[:,[0,1,2,1,2,3,0,3]].reshape(-1,4,2)
        transformed=cv2.perspectiveTransform(corners.astype(np.float32),matrix)
        moved=np.concatenate((transformed.min(1),transformed.max(1)),axis=1)
        bounded=moved.clip(0,[w,h,w,h])
        ext=bounded[:,2:]-bounded[:,:2]
        vis=np.prod(ext,axis=1)/np.maximum(1e-8,np.prod(moved[:,2:]-moved[:,:2],axis=1))
        zoom=np.prod(moved[:,2:]-moved[:,:2],axis=1)/np.maximum(1e-8,np.prod(boxes[:,2:]-boxes[:,:2],axis=1))
        # Revertir todo cuando una caja perdería su evidencia o quedaría sin supervisión.
        if not np.isfinite(moved).all() or (vis<.70).any() or (ext<3).any() or (zoom<.42).any():
            return image,boxes
    else:
        bounded=boxes
    warped=cv2.warpPerspective(image,matrix,(w,h),borderValue=(114,114,114,114))
    return warped,bounded.astype(np.float32)


def projective(h,w,s):
    rotation=cv2.getRotationMatrix2D((w/2,h/2),random.uniform(-8,8)*s,1+random.uniform(-.12,.16)*s)
    rotation[:,2]+=np.array((w,h))*random.uniform(-.045,.045)*s
    matrix=np.vstack((rotation,[0,0,1.])).astype(np.float32)
    matrix[2,:2]=[random.uniform(-.035,.035)*s/w,random.uniform(-.035,.035)*s/h]
    if random.random()<.5:
        matrix=np.array([[-1,0,w],[0,1,0],[0,0,1]],dtype=np.float32)@matrix
    return matrix


def drop_modality(image,evidence):
    # Enumerar solo las modalidades que conservan evidencia de todas las cajas.
    verified=sorted(set(evidence)&{'rgb','thermal'})
    if not verified:
        return image
    result=image.copy()
    kept=random.choice(verified)
    result[:,:,3 if kept=='rgb' else slice(0,3)]=114
    return result


def planes(image, cfg):
    result=image.copy()
    s=cfg.strength
    if random.random()<cfg.rgb:
        plane=result[:,:,:3].astype(np.float32)/255
        plane=(plane-.5)*(1+random.uniform(-.15,.15)*s)+.5+random.uniform(-.08,.08)*s
        gray=np.mean(plane,axis=2,keepdims=True)
        plane=gray+(plane-gray)*(1+random.uniform(-.22,.22)*s)
        plane=np.uint8(np.rint(plane.clip(0,1)*255))
        result[:,:,:3]=cv2.GaussianBlur(plane,(3,3),.5+.45*s) if random.random()<.24*s else plane
    if random.random()<cfg.thermal:
        # Los límites fotométricos reutilizan el perfil térmico A1.
        gain,contrast,offset,gamma=(random.uniform(*r) for r in A1_LIMITS)
        plane=result[:,:,3].astype(np.float32)/255
        plane=((plane*(1+s*(gain-1))-.5)*(1+s*(contrast-1))+.5+s*offset).clip(0,1)**(1+s*(gamma-1))
        plane+=np.random.normal(0,.012*s,plane.shape)
        result[:,:,3]=np.uint8(np.rint(plane.clip(0,1)*255))
    return result


def mosaic(images):
    h,w=images[0][0].shape[:2]
    mid_x,mid_y=w//2,h//2
    result=np.full((h,w,4),114,dtype=np.uint8)
    boxed,classes=[],[]
    for (x1,y1,x2,y2),(img,boxes,cls) in zip(
        [(0,0,mid_x,mid_y),(mid_x,0,w,mid_y),(0,mid_y,mid_x,h),(mid_x,mid_y,w,h)],images,strict=True):
        sx,sy=(x2-x1)/w,(y2-y1)/h
        translated=boxes*[sx,sy,sx,sy]+[x1,y1,x1,y1]
        if len(boxes) and ((translated[:,2:]-translated[:,:2])<3).any():
            return None
        result[y1:y2,x1:x2]=cv2.resize(img,(x2-x1,y2-y1),interpolation=cv2.INTER_AREA)
        boxed.append(translated)
        classes.append(cls)
    return result,np.concatenate(boxed).astype(np.float32),np.concatenate(classes)


def hits(rect, boxes):
    a,b=np.maximum(rect[:2],boxes[:,:2]),np.minimum(rect[2:],boxes[:,2:])
    return ((b-a)>0).all(axis=1).any()


def paste(target,donor):
    image,boxes,classes=target
    source,other,labels=donor
    h,w=image.shape[:2]
    for j in random.sample(range(len(other)),len(other)):
        x1,y1,x2,y2=np.rint(other[j]).astype(int)
        ww,hh=x2-x1,y2-y1
        if min(ww,hh)<5 or ww*hh>.06*h*w or hits(np.array([x1,y1,x2,y2]),np.delete(other,j,axis=0)):
            continue
        for _ in range(12):
            x,y=random.randrange(w-ww+1),random.randrange(h-hh+1)
            dest=np.array([x,y,x+ww,y+hh])
            if not hits(dest,boxes):
                output=image.copy()
                output[y:y+hh,x:x+ww]=source[y1:y2,x1:x2]
                return output,np.vstack((boxes,dest)).astype(np.float32),np.concatenate((classes,labels[j:j+1]))
    return None


class PairedAugment:
    def __init__(self, dataset, config):
        self.data=dataset
        self.config=config
        self.letterbox=LetterBox(new_shape=(dataset.imgsz,dataset.imgsz),scaleup=False)

    def extract(self, labels):
        row=self.letterbox(labels)
        im,ins=row['img'],row['instances']
        ins.convert_bbox(format='xyxy')
        ins.denormalize(im.shape[1],im.shape[0])
        return row,(im,ins.bboxes.astype(np.float32),row['cls'])

    def __call__(self, labels):
        cfg=self.config
        labels,main=self.extract(labels)
        group=[Path(labels['im_file']).stem]
        primary=group[0]
        if len(self.data)>=4 and random.random()<cfg.mosaic:
            donors=[self.extract(self.data.get_image_and_label(i)) for i in random.sample(range(len(self.data)),4)
                    if Path(self.data.im_files[i]).stem!=primary][:3]
            if len(donors)==3 and (joined:=mosaic([main,*[d for _,d in donors]])) is not None:
                main=joined
                group.extend(Path(h['im_file']).stem for h,_ in donors)
        if len(self.data)>1 and random.random()<cfg.copy_paste:
            j=random.randrange(len(self.data))
            donor_id=Path(self.data.im_files[j]).stem
            if donor_id not in group:
                _,donor=self.extract(self.data.get_image_and_label(j))
                if (mixed:=paste(main,donor)) is not None:
                    main=mixed
                    group.append(donor_id)
        image,boxes,classes=main
        if random.random()<cfg.geometry:
            image,boxes=warp_pair(image,boxes,projective(*image.shape[:2],cfg.strength))
        image=planes(image,cfg)
        if random.random()<cfg.dropout and len(group)==1:
            image=drop_modality(image,self.data.pairs[primary].get('augmentation_evidence',[]))
        if random.random()<cfg.misregistration:
            size=min(2*cfg.strength,float(np.min(boxes[:,2:]-boxes[:,:2]))*.10) if len(boxes) else 2*cfg.strength
            h,w=image.shape[:2]
            mat=np.float32([[1,0,random.uniform(-size,size)],[0,1,random.uniform(-size,size)]])
            image[:,:,3]=cv2.warpAffine(image[:,:,3],mat,(w,h),borderValue=114)
        labels.update(img=image,cls=classes,mix_sources=tuple(group),
                      instances=Instances(boxes,np.zeros((0,1000,2),np.float32),bbox_format='xyxy',normalized=False))
        return labels


class ExperimentalDataset(PairedDataset):
    def __init__(self,*args,config=None,**kwargs):
        self.experimental_config=config
        super().__init__(*args,**kwargs)

    def build_transforms(self,hyp=None):
        if self.augment and self.experimental_config is not None:
            if self.experiment!='C':
                raise ValueError('Los aumentos experimentales necesitan cuatro canales')
            return Compose([PairedAugment(self,self.experimental_config),Format(bbox_format='xywh',
                                    normalize=True,batch_idx=True,bgr=0.)])
        return super().build_transforms(hyp)

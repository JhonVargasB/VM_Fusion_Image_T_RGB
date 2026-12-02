"""Evaluación de errores, activaciones e inventario de posibles escenas negativas."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.metrics import DetMetrics,box_iou

from datos import NAMES,build_dataset
from experiments.audit_rgbt_modalities import MODES,ModalityValidator
from experiments.multidomain import source
from experiments.train_transfer import device_for
from src.evaluate import CLASS_METRICS,write_table
from src.thermal_profile_trainer import operating_points
from src.thermal_profiles import ThermalProfile,process_batch
from src.transfer_data import DATA_ROOT
from src.transfer_metrics import area_group
from src.transfer_trainer import write_json


def errors(scores,labels,predicted,confidence,minimum=.50):
    matched=set()
    result=['']*len(predicted)
    for p in np.argsort(-np.asarray(confidence),kind='stable'):
        same=[t for t in np.argsort(-scores[p],kind='stable') if labels[t]==predicted[p]]
        hit=next((t for t in same if scores[p,t]>=minimum and t not in matched),None)
        if hit is not None:
            matched.add(hit)
            result[p]='correct'
        elif same and scores[p,same[0]]>=minimum:
            result[p]='duplicate'
        elif any(scores[p,t]>=minimum and labels[t]!=predicted[p] for t in range(len(labels))):
            result[p]='classification'
        elif same and scores[p,same[0]]>=.10:
            result[p]='localization'
        elif len(labels) and max(scores[p])>=.10:
            result[p]='class_and_location'
        else:
            result[p]='background'
    return result,matched


class ErrorValidator(ModalityValidator):
    def __init__(self,mode,profile,confidence,precision,budget,**kwargs):
        super().__init__(mode,**kwargs)
        self.profile,self.cut,self.precision,self.fp_budget=profile,confidence,precision,budget
        self.per_group=defaultdict(list)
        self.rows=[]
        self.events=defaultdict(list)
        self.targets=defaultdict(Counter)
        self.gallery={}

    def preprocess(self,batch):
        batch=super().preprocess(batch)
        return process_batch(batch,self.profile) if self.profile.name!='a0' else batch

    def update_metrics(self,preds,batch):
        super().update_metrics(preds,batch)
        for offset,pred in enumerate(preds):
            item=self._prepare_batch(offset,batch)
            sid=Path(item['im_file']).stem
            row=self.dataloader.dataset.pairs[sid]
            domain=row.get('dataset','rgbt3m')
            seq=str(row.get('sequence') or row['video_id'])
            event=str(row.get('event') or row.get('group') or seq)
            gt=self.scale_preds({'cls':item['cls'],'bboxes':item['bboxes']},item)
            det=self.scale_preds(pred,item)
            cls=gt['cls'].cpu().numpy()
            candidates=det['cls'].cpu().numpy()
            confidence=det['conf'].cpu().numpy()
            scores=box_iou(det['bboxes'],gt['bboxes']).cpu().numpy()
            selected=confidence>=self.cut
            kinds,matched=errors(scores[selected],cls,candidates[selected],confidence[selected])
            gs=gt['bboxes'].cpu().numpy()
            ds=det['bboxes'].cpu().numpy()[selected]
            h,w=item['ori_shape']
            sizes=[area_group(float(max(0,x2-x1)*max(0,y2-y1))/(h*w)) for x1,y1,x2,y2 in gs]
            any_stats=len(self.metrics.stats['target_cls'])-len(preds)+offset
            for group in ('domain='+domain,'sequence='+domain+'/'+seq,'event='+domain+'/'+event):
                self.per_group[group].append({**{key:values[any_stats] for key,values in self.metrics.stats.items()},
                                              'im_name':Path(item['im_file']).name})
            for cid,name in self.names.items():
                real=np.flatnonzero(cls==cid)
                chosen=np.flatnonzero(candidates==cid)
                consumed=set()
                self.targets[name].update(sizes[t] for t in real)
                for p in chosen[np.argsort(-confidence[chosen],kind='stable')]:
                    opts=sorted(real,key=lambda t:-scores[p,t])
                    hit=next((t for t in opts if scores[p,t]>=.50 and t not in consumed),None)
                    if hit is not None:
                        consumed.add(hit)
                    self.events[name].append((float(confidence[p]),sizes[hit] if hit is not None else 'fp'))
                f=Counter(tag for tag,p in zip(kinds,candidates[selected]) if p==cid)
                self.rows.append({'sample':sid,'domain':domain,'event':event,'sequence':seq,'class':name,
                                  **{k:f[k] for k in ('correct','duplicate','classification','localization','class_and_location','background')},
                                  **{f'{s}_{kind}':sum(sizes[t]==s and (kind=='targets' or t in matched) for t in real)
                                     for s in ('small','medium','large') for kind in ('targets','recovered')},
                                  'missed':sum(t not in matched for t in real)})
            for name in set(kinds)-{'correct'} | ({'missed'} if len(matched)<len(cls) else set()):
                self.gallery.setdefault(name,(item['im_file'],gs,cls,ds,candidates[selected],kinds))

    def save_report(self,out):
        write_table(out/'errors.csv',self.rows[0].keys(),self.rows)
        groups={}
        by_size=defaultdict(Counter)
        for row in self.rows:
            group_keys=('domain='+row['domain'],'sequence='+row['domain']+'/'+row['sequence'],
                        'event='+row['domain']+'/'+row['event'])
            for group in group_keys:
                by_size[group,row['class']].update({k:row[k] for k in row if k.endswith(('_targets','_recovered'))})
        for key,stats in self.per_group.items():
            stats_metric=DetMetrics(names=self.names)
            for row in stats:
                stats_metric.update_stats(row)
            stats_metric.process(plot=False)
            idx=stats_metric.ap_class_index
            areas={}
            for label in self.names.values():
                frequency=by_size[key,label]
                areas[label]={area:{'targets':frequency[area+'_targets'],'recovered':frequency[area+'_recovered'],
                                    'recall':frequency[area+'_recovered']/frequency[area+'_targets']
                                              if frequency[area+'_targets'] else None}
                              for area in ('small','medium','large')}
            groups[key]={'frames':len(stats),'recall_by_size_at_fixed_confidence':areas,
                         'classes':{self.names[int(cid)]:dict(zip(CLASS_METRICS,map(float,stats_metric.class_result(i))))
                                    for i,cid in enumerate(idx)}}
        write_json(out/'groups.json',groups)
        write_json(out/'operating_points.json',{name:operating_points(self.events[name],self.targets[name],
                                                self.seen,self.precision,self.fp_budget)
                                                for name in self.names.values()})
        for name,(path,gt,cl,pred,ids,tags) in self.gallery.items():
            rgb=cv2.imread(path)
            left,right=rgb.copy(),rgb.copy()
            for panel,boxes,classes,errorset in ((left,gt,cl,['GT']*len(gt)),(right,pred,ids,tags)):
                for (x1,y1,x2,y2),cid,tag in zip(boxes.astype(int),classes,errorset):
                    color=(100,225,80) if tag in ('correct','GT') else (55,65,250)
                    cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                    cv2.putText(panel,self.names[int(cid)]+' '+tag,(x1,max(12,y1-2)),
                                cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
            cv2.imwrite(str(out/f'{name}.jpg'),np.hstack((left,right)))


def profile_for(checkpoint):
    path=checkpoint.resolve().parent.parent/'stage.json'
    if path.is_file():
        thermal=json.loads(path.read_text()).get('thermal',{})
        if thermal:
            return ThermalProfile(thermal['profile'],thermal.get('window'))
    return ThermalProfile('a0')


def evaluate(a):
    device_for(a.device)
    _,_,rows=source(a.data,fold=True)
    ds=build_dataset(a.data,split='val',imgsz=a.imgsz,batch=2,augment=False)
    ds.pairs=rows
    a.output.mkdir(parents=True)
    profile=profile_for(a.weights)
    for mode in (MODES if a.modalities else ('rgbt',)):
        out=a.output/mode
        cfg=get_cfg(overrides={'data':str(a.data),'split':'val','imgsz':a.imgsz,'batch':2,
                               'device':a.device,'workers':0,'plots':False,'conf':.001})
        validator=ErrorValidator(mode,profile,a.confidence,a.precision,a.fp_budget,
                                 args=cfg,dataloader=build_dataloader(ds,2,0,shuffle=False),save_dir=out)
        validator(model=a.weights)
        validator.save_report(out)


def activations(a):
    device=device_for(a.device)
    source(a.data,fold=True)
    ds=build_dataset(a.data,split='val',imgsz=a.imgsz,batch=1,augment=False)
    model,_=load_checkpoint(a.weights,device=device,fuse=False)
    model.eval()
    item=ds[a.index]
    batch={'img':item['img'][None].to(device).float()/255,
           'ori_shape':[item['ori_shape']],'ratio_pad':[item['ratio_pad']]}
    sample=process_batch(batch,profile_for(a.weights))['img']
    a.output.mkdir(parents=True)
    rgb=np.ascontiguousarray(item['img'][:3].numpy().transpose(1,2,0)[:,:,::-1])
    for idx in a.nodes:
        def hook(_layer,_data,tensor):
            if not isinstance(tensor,torch.Tensor) or tensor.ndim!=4:
                raise ValueError('Elige un nodo con salida de mapa espacial')
            features=tensor[0].float().square().mean(0).sqrt().cpu().numpy()
            scaled=np.uint8(255*np.clip((features-features.min())/max(1e-8,np.ptp(features)),0,1))
            mask=cv2.applyColorMap(cv2.resize(scaled,(a.imgsz,a.imgsz)),cv2.COLORMAP_INFERNO)
            cv2.imwrite(str(a.output/f'node_{idx}.jpg'),cv2.addWeighted(rgb,.55,mask,.45,0))
        handle=model.model[idx].register_forward_hook(hook)
        try:
            with torch.inference_mode():
                model(sample)
        finally:
            handle.remove()
    write_json(a.output/'activation.json',{'sample':Path(item['im_file']).stem,'nodes':a.nodes,
                                          'measure':'RMS de canales. Visualización descriptiva no causal.'})


def negative_inventory(root,out):
    out.mkdir(parents=True)
    inventory=[]
    for video in (6,7):
        streams={}
        panels=[]
        for modality in ('rgb','t'):
            path=next(p for p in (root/'videos').iterdir() if p.stem.lower()==f'video{video}_{modality}')
            meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=width,height,r_frame_rate,start_time,duration,nb_frames','-of','json',str(path)],text=True))
            cap=cv2.VideoCapture(str(path))
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            stills=[]
            for fraction in (.1,.3,.5,.7,.9):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int((frame_count-1)*fraction))
                ok,img=cap.read()
                if not ok:
                    raise ValueError(f'No se pudo leer {path.name}')
                image=cv2.resize(img,(240,150))
                cv2.putText(image,f'{modality.upper()} {fraction:.0%}',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.53,
                            (250,250,250),2,cv2.LINE_AA)
                stills.append(image)
            cap.release()
            panels.append(np.hstack(stills))
            streams[modality]={'file':path.name,**meta['streams'][0]}
        extracted=sum(1 for _ in (root/'RGBT-3M').rglob(f'video{video}_frame_*'))
        cv2.imwrite(str(out/f'video{video}.jpg'),np.vstack(panels))
        inventory.append({'video':video,'streams':streams,'derived_files_with_prefix':extracted,
                          'negative_confirmed':False,'synchronization_verified':False,
                          'sample_fractions':[.1,.3,.5,.7,.9]})
    write_json(out/'inventory.json',inventory)


def alarm_statistics(frames,confidence=.25):
    clips=defaultdict(list)
    for row in frames:
        clips[row['clip']].append(row)
    reports={}
    for name in NAMES.values():
        durations,episodes=[],[]
        negatives=false_boxes=false_frames=0
        first_alarm={}
        first_detection={}
        for clip,rows in clips.items():
            rows.sort(key=lambda r:r['t'])
            start=None
            end=None
            first_alarm[clip]=None
            onset=None
            first_detection[clip]=None
            for row in rows:
                t,dt=float(row['t']),float(row['dt'])
                if not np.isfinite([t,dt]).all() or dt<=0 or (end is not None and t<end-1.e-6):
                    raise ValueError('Tiempos de fotograma inválidos o superpuestos')
                if row.get('confirmed_onset',{}).get(name,False):
                    onset=t
                if onset is not None and first_detection[clip] is None and any(
                    p['class']==name and p['confidence']>=confidence and p.get('matched_gt') is True
                    for p in row['predictions']
                ):
                    first_detection[clip]=t-onset
                known=name in row.get('confirmed_absent',[])
                if known:
                    negatives+=1
                    durations.append(dt)
                count=sum(p['class']==name and p['confidence']>=confidence for p in row['predictions']) if known else 0
                false_boxes+=count
                false_frames+=bool(count)
                if start is not None and (not count or t>end+1.e-6):
                    episodes.append(end-start)
                    start=None
                if count and start is None:
                    start=t
                    if first_alarm[clip] is None:
                        first_alarm[clip]=t-rows[0]['t']
                end=t+dt
            if start is not None:
                episodes.append(end-start)
        seconds=sum(durations)
        reports[name]={'confirmed_negative_frames':negatives,'confirmed_negative_seconds':seconds,
                       'false_boxes':false_boxes,'false_alarm_frames':false_frames,'false_alarm_episodes':len(episodes),
                       'episodes_per_minute':60*len(episodes)/seconds if seconds else None,
                       'false_boxes_per_100_frames':100*false_boxes/negatives if negatives else None,
                       'false_alarm_frames_per_100_frames':100*false_frames/negatives if negatives else None,
                       'episodes_per_100_frames':100*len(episodes)/negatives if negatives else None,
                       'episode_seconds':episodes,'first_false_alarm_from_clip_start_seconds':first_alarm,
                       'first_true_detection_from_confirmed_onset_seconds':first_detection}
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for mode in ('evaluate','activation'):
        q=sub.add_parser(mode)
        q.add_argument('--output',type=Path,required=True)
        q.add_argument('--data',type=Path,required=True)
        q.add_argument('--weights',type=Path,required=True)
        q.add_argument('--device',default='0')
        q.add_argument('--imgsz',type=int,default=640)
        if mode=='evaluate':
            q.add_argument('--modalities',action='store_true')
            q.add_argument('--confidence',type=float,default=.25)
            q.add_argument('--precision',type=float,default=.70)
            q.add_argument('--fp-budget',type=int,default=128)
        else:
            q.add_argument('--index',type=int,default=0)
            q.add_argument('--nodes',nargs='+',type=int,default=[2,16])
    negative=sub.add_parser('negative-inventory')
    negative.add_argument('--root',type=Path,default=DATA_ROOT)
    negative.add_argument('--output',type=Path,required=True)
    alarm=sub.add_parser('alarms')
    alarm.add_argument('frames',type=Path)
    alarm.add_argument('--output',type=Path,required=True)
    alarm.add_argument('--confidence',type=float,default=.25)
    a=p.parse_args()
    if a.command=='negative-inventory':
        negative_inventory(a.root,a.output)
    elif a.command=='evaluate':
        evaluate(a)
    elif a.command=='activation':
        activations(a)
    else:
        if a.output.exists():
            raise FileExistsError(a.output)
        write_json(a.output,alarm_statistics(json.loads(a.frames.read_text()),a.confidence))


if __name__=='__main__':
    main()

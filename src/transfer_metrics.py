"""Análisis adicional y benchmark reproducible sobre la validación RGBT-3M."""

from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.torch_utils import get_flops

from datos import build_dataset
from src.evaluate import write_table


CONFIDENCE = 0.25
IOU = 0.50


def area_group(fraction):
    return 'small' if fraction < .001 else 'medium' if fraction < .01 else 'large'


def match_at_threshold(pred, target):
    """Emparejar por confianza e IoU en la misma clase, una vez por objeto."""
    scores = box_iou(pred['bboxes'],target['bboxes']).cpu().numpy()
    pred_cls = pred['cls'].cpu().numpy()
    target_cls = target['cls'].cpu().numpy()
    found = set()
    errors = []
    for i in pred['conf'].argsort(descending=True).tolist():
        possible = [j for j in np.argsort(-scores[i])
                    if scores[i,j]>=IOU and pred_cls[i]==target_cls[j] and j not in found]
        if possible:
            found.add(possible[0])
        else:
            errors.append(i)
    return found, errors


class TransferValidator(DetectionValidator):
    classes_by_size = False

    def init_metrics(self, model):
        super().init_metrics(model)
        self.detection_rows = []
        self.size_counts = Counter()
        self.class_size_counts = Counter()
        self.examples = {}

    def update_metrics(self, preds, batch):
        super().update_metrics(preds,batch)
        if self.training:
            return
        for i, values in enumerate(preds):
            target = self._prepare_batch(i,batch)
            keep = values['conf']>=CONFIDENCE
            pred = {k:v[keep] for k,v in values.items()}
            matched, fp = match_at_threshold(pred,target)
            gt = self.scale_preds({k:target[k] for k in ('cls','bboxes')},target)
            detected = self.scale_preds(pred,target)
            count = Counter()
            for j,cid in enumerate(gt['cls'].tolist()):
                category = self.names[int(cid)]
                count[category,'tp' if j in matched else 'fn'] += 1
                if category=='fire' or self.classes_by_size:
                    x1,y1,x2,y2 = gt['bboxes'][j].tolist()
                    h,w = target['ori_shape']
                    group = area_group((x2-x1)*(y2-y1)/(h*w))
                    if category=='fire':
                        self.size_counts[group,'targets'] += 1
                        self.size_counts[group,'found'] += j in matched
                    if self.classes_by_size:
                        self.class_size_counts[category,group,'targets'] += 1
                        self.class_size_counts[category,group,'found'] += j in matched
            for j in fp:
                count[self.names[int(detected['cls'][j])],'fp'] += 1
            row = {'sample':Path(target['im_file']).stem}
            row.update({f'{cls}_{status}':count[cls,status] for cls in self.names.values()
                        for status in ('tp','fp','fn')})
            self.detection_rows.append(row)
            flags = [('missed_fire',row.get('fire_fn',0)),('missed_smoke',row.get('smoke_fn',0)),
                     ('false_fire',row.get('fire_fp',0)),('false_smoke',row.get('smoke_fp',0)),
                     ('matched_fire',row.get('fire_tp',0))]
            for tag,n in flags:
                if n and tag not in self.examples:
                    self.examples[tag] = (target['im_file'],gt['bboxes'].cpu().numpy(),gt['cls'].cpu().tolist(),
                                          detected['bboxes'].cpu().numpy(),detected['cls'].cpu().tolist())

    def save_transfer_analysis(self, output):
        write_table(output/'detection_errors.csv',self.detection_rows[0].keys(),self.detection_rows)
        size = {}
        for name in ('small','medium','large'):
            total, found = (self.size_counts[name,key] for key in ('targets','found'))
            size[name] = {'targets':total,'matched':found,'recall':found/total if total else None}
        (output/'fire_by_size.json').write_text(json.dumps({
            'confidence':CONFIDENCE,'iou':IOU,'size_thresholds_relative_to_source':[.001,.01], 'fire':size,
            'errors':{k:sum(row[k] for row in self.detection_rows) for k in self.detection_rows[0] if k!='sample'},
        },indent=2)+'\n')
        if self.classes_by_size:
            metrics={}
            for category in self.names.values():
                metrics[category]={}
                for group in ('small','medium','large'):
                    total,found=(self.class_size_counts[category,group,key] for key in ('targets','found'))
                    metrics[category][group]={'targets':total,'matched':found,'recall':found/total if total else None}
            (output/'classes_by_size.json').write_text(json.dumps(metrics,indent=2)+'\n')
        for name,(path,gt,gt_ids,pred,pred_ids) in self.examples.items():
            rgb=cv2.imread(path)
            left,right=rgb.copy(),rgb.copy()
            for panel,boxes,classes in ((left,gt,gt_ids),(right,pred,pred_ids)):
                for box,cid in zip(boxes,classes):
                    x1,y1,x2,y2=map(round,box)
                    color=((235,220,25),(0,150,255),(100,245,135))[int(cid)]
                    cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                    cv2.putText(panel,self.names[int(cid)],(x1,max(13,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            cv2.putText(left,'Anotacion',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv2.putText(right,'Prediccion',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv2.imwrite(str(output/f'visual_{name}.jpg'),np.concatenate((left,right),axis=1))


def benchmark(data_path, checkpoint, output, device, warmup=100, repeats=500):
    from ultralytics.cfg import get_cfg

    name = output/'efficiency.json'
    if name.exists():
        raise FileExistsError(f'Medición existente: {name}')
    model,_ = load_checkpoint(checkpoint,device=device,fuse=True)
    dataset = build_dataset(data_path,split='val',imgsz=640,batch=1)
    if any(row['video_id']!=1 for sid,row in dataset.pairs.items() if row['split']=='val'):
        raise ValueError('El benchmark requiere la validación de transferencia')
    validator = DetectionValidator(args=get_cfg(overrides={'conf':CONFIDENCE,'iou':.7,'device':str(device),'plots':False}),
                                   save_dir=output)
    validator.nc,validator.end2end = len(model.names),getattr(model,'end2end',False)

    def stamp():
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        return perf_counter()

    records=[]
    with torch.inference_mode():
        for i in range(warmup+repeats):
            if i==warmup and device.type=='cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start = stamp()
            data = dataset[i*len(dataset)//(warmup+repeats)]['img'][None].to(device,dtype=torch.float32)/255
            prepared = stamp()
            pred = model(data)
            inference = stamp()
            validator.postprocess(pred)
            end = stamp()
            if i>=warmup:
                records.append(np.diff([start,prepared,inference,end])*1000)
    peak = torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
    array = np.array(records)
    times = {}
    for name,column in zip(('preprocess','network','postprocess','total'), (*array.T,array.sum(axis=1))):
        times[name] = {'mean_ms':float(column.mean()),'median_ms':float(np.median(column)),
                       'p95_ms':float(np.percentile(column,95)),'fps_from_mean':float(1000/column.mean())}
    raw,_ = load_checkpoint(checkpoint,device=device,fuse=False)
    flops = get_flops(raw,640)
    summary = {'parameters':sum(p.numel() for p in raw.parameters()),'gflops':flops or None,
               'checkpoint_bytes':checkpoint.stat().st_size,'peak_gpu_allocated_bytes':peak,
               'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
               'torch':str(torch.__version__),'batch':1,'image_size':640,'precision':'FP32 fused',
               'warmup':warmup,'measured':repeats,'times':times}
    name.write_text(json.dumps(summary,indent=2)+'\n')
    return name


def compare_transfer(runs, reports):
    from src.evaluate import METRICS, compare_runs
    reports.mkdir(parents=True,exist_ok=True)
    summaries = [p for p in runs.glob('m2_p*/train_*/validation_summary.json')
                 if all((p.parent/name).is_file() for name in ('pipeline.json','complete.json'))]
    compare_runs(runs,reports,summaries=summaries)
    rows = []
    for summary in sorted(summaries):
        folder = summary.parent
        report = json.loads(summary.read_text())
        pipeline = json.loads((folder/'pipeline.json').read_text())
        final = json.loads((folder/'complete.json').read_text())
        aux = pipeline['auxiliary']
        entry = {'strategy':pipeline['strategy'],'run':folder.name,'fingerprint':report['dataset_fingerprint'],
                 'final_protocol':pipeline['final_protocol'],
                 'pretraining_seconds':sum(x['budget']['elapsed_seconds'] for x in aux),
                 'pretraining_examples':sum(x['budget']['samples'] for x in aux),
                 'pretraining_updates':sum(x['budget']['updates'] for x in aux),
                 'pretraining_seconds_not_reused':sum(x['budget']['elapsed_seconds'] for x in aux if not x.get('reused')),
                 'fine_tuning_seconds':final['budget']['elapsed_seconds'],
                 'fine_tuning_examples':final['budget']['samples'],'fine_tuning_updates':final['budget']['updates'],
                 **{k:report['global_metrics'][k] for k in METRICS}}
        recall={x['class_name']:x['recall'] for x in report['classes']}
        entry.update(fire_recall=recall['fire'],smoke_recall=recall['smoke'],person_recall=recall['person'])
        perf_file = folder/'efficiency.json'
        perf = json.loads(perf_file.read_text()) if perf_file.is_file() else {}
        entry.update(parameters=perf.get('parameters'),gflops=perf.get('gflops'),
                     checkpoint_bytes=perf.get('checkpoint_bytes'),
                     peak_gpu_bytes=perf.get('peak_gpu_allocated_bytes'),
                     benchmark_gpu=perf.get('gpu'),benchmark_device=perf.get('device'),
                     fps=perf.get('times',{}).get('total',{}).get('fps_from_mean'),
                     inference_ms=perf.get('times',{}).get('network',{}).get('mean_ms'))
        rows.append(entry)
    if not rows:
        return
    if len({(r['fingerprint'],r['final_protocol']) for r in rows})!=1:
        print('Hay protocolos distintos. Compara únicamente filas con el mismo final_protocol y fingerprint.')
    write_table(reports/'transfer_comparison.csv',rows[0].keys(),rows)

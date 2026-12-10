"""Compara M6 en imagen completa con inferencia de fuego por recortes solapados."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

import torch
from torch.nn import functional as F
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import TorchNMS

from datos import build_dataset
from experiments.train_transfer import device_for
from src.evaluate import CLASS_METRICS
from src.thermal_profile_trainer import ThermalValidator, operating_points
from src.thermal_profiles import ThermalProfile
from src.transfer_data import digest
from src.transfer_trainer import write_json


class TiledFireValidator(ThermalValidator):
    def __init__(self, tile_model=None, **kwargs):
        super().__init__(ThermalProfile('a0'), **kwargs)
        self.tile_model = tile_model

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        self.images = batch['img']
        return batch

    def postprocess(self, preds):
        full = super().postprocess(preds)
        if self.tile_model is None:
            return full
        h, w = self.images.shape[-2:]
        side = round(min(h, w) * .60)
        tile_detections = [[] for _ in full]
        for y in (0, h-side):
            for x in (0, w-side):
                crop = self.images[..., y:y+side, x:x+side]
                crop = F.interpolate(crop, size=(h, w), mode='bilinear', align_corners=False)
                for i, pred in enumerate(super().postprocess(self.tile_model(crop))):
                    keep = pred['cls'] == self.fire_id
                    boxes = pred['bboxes'][keep].clamp(0, max(h, w))
                    boxes *= boxes.new_tensor([side/w, side/h, side/w, side/h])
                    boxes += boxes.new_tensor([x, y, x, y])
                    tile_detections[i].append({'bboxes': boxes, 'conf': pred['conf'][keep], 'cls': pred['cls'][keep]})
        for i, pred in enumerate(full):
            other = pred['cls'] != self.fire_id
            fire = {k: pred[k][~other] for k in ('bboxes', 'conf', 'cls')}
            sources = [fire, *tile_detections[i]]
            merged = {k: torch.cat([row[k] for row in sources]) for k in fire}
            keep = TorchNMS.batched_nms(merged['bboxes'], merged['conf'], merged['cls'], .50)[:300]
            full[i] = {k: torch.cat((pred[k][other], merged[k][keep])) for k in fire}
        return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--split', choices=('val','test'), default='val')
    args = parser.parse_args()
    device = device_for(args.device)
    model, _ = load_checkpoint(args.weights, device=device, fuse=True)
    if model.yaml.get('rgbt_attention') != 'cpca_p3':
        parser.error('Se requiere un checkpoint M6 con CPCA')
    data = args.data.resolve(strict=True)
    split=args.split
    video,expected=(1,1623) if split=='val' else (3,130)
    ds=build_dataset(data,split=split,imgsz=640,batch=4,augment=False)
    if len(ds)!=expected or any(str(row['video_id']) not in (str(video),f'video{video}')
                                for row in ds.pairs.values() if row['split']==split):
        parser.error(f'Se esperaba únicamente el video {video} con {expected} pares')
    with TemporaryDirectory() as tmp:
        if split=='test':
            config=yaml.safe_load(data.read_text())
            config.update(train=config['test'],val=config['test'])
            data=Path(tmp)/'evaluation.yaml'
            data.write_text(yaml.safe_dump(config))
        compare(args,model,data,ds,video,expected)


def compare(args,model,data,ds,video,expected):
    args.output.mkdir(parents=True)
    summary = {'video': video, 'split': args.split, 'checkpoint': str(args.weights), 'sha256': digest(args.weights),
               'tile_fraction': .60, 'merge_iou': .50, 'modes': {}}
    for mode in ('full', 'hybrid'):
        out = args.output/mode
        cfg = get_cfg(overrides={'data': str(data), 'split': args.split, 'imgsz': 640, 'batch': 4,
                                 'device': args.device, 'workers': 0, 'plots': False,
                                 'conf': .001, 'iou': .7, 'half': False})
        validator = TiledFireValidator(model if mode=='hybrid' else None, args=cfg,
                                      dataloader=build_dataloader(ds, 4, 0, shuffle=False), save_dir=out)
        validator(model=args.weights)
        if validator.seen != expected:
            raise RuntimeError('Faltan fotogramas en la evaluación')
        validator.save_transfer_analysis(out)
        summary['modes'][mode] = {
            'classes': {validator.names[int(cid)]: dict(zip(CLASS_METRICS, map(float, validator.metrics.class_result(i))))
                        for i,cid in enumerate(validator.metrics.ap_class_index)},
            'ms_per_frame': sum(validator.speed.values()),
            'fire_targets': dict(validator.fire_targets),
            **operating_points(validator.fire_events, validator.fire_targets, validator.seen),
        }
    write_json(args.output/'comparison.json', summary)


if __name__ == '__main__':
    main()

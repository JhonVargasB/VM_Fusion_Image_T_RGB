"""Preprocesamiento común de entrenamiento e inferencia y métricas de fuego."""

from collections import Counter
from copy import copy

import numpy as np
import torch
from ultralytics.utils.metrics import box_iou

from src.evaluate import CLASS_METRICS
from src.mid_fusion_trainer import MidFusionTrainer
from src.models.mid_fusion_spatial_gate import install_spatial_gate
from src.thermal_profiles import ThermalProfile, process_batch, regions_for_batch
from src.transfer_metrics import IOU, TransferValidator, area_group
from src.transfer_trainer import write_json


def verify_profile(before, after):
    prev, new = before['img'], after['img']
    if not torch.equal(prev[:, :3], new[:, :3]) or not torch.isfinite(new).all():
        raise RuntimeError('El preprocesamiento debe conservar RGB y producir intensidades finitas')
    for i, (top, left, bottom, right) in enumerate(regions_for_batch(before)):
        outside = ((slice(None,top), slice(None)), (slice(bottom,None), slice(None)),
                   (slice(top,bottom),slice(None,left)), (slice(top,bottom),slice(right,None)))
        if any(not torch.equal(prev[i,3,y,x], new[i,3,y,x]) for y,x in outside):
            raise RuntimeError('El preprocesamiento térmico modificó el letterbox')
    return {'rgb_identical': True, 'padding_identical': True, 'shape': list(new.shape),
            'thermal_max_change': float((new[:,3]-prev[:,3]).abs().max()),
            'thermal_range': [float(new[:,3].amin()),float(new[:,3].amax())]}


def operating_points(events, targets, frames, min_precision=.70, fp_budget=128):
    """Buscar umbrales realizables. Los empates de confianza entran juntos."""
    buckets = {}
    for score, size in events:
        buckets.setdefault(score, Counter())[size] += 1
    all_targets = sum(targets.values())
    total = Counter()
    best_precision, best_budget = None, None
    for score in sorted(buckets, reverse=True):
        total.update(buckets[score])
        tp = sum(total[key] for key in targets)
        fp = total['fp']
        row = {'confidence': score, 'tp': tp, 'fp': fp, 'precision': tp/(tp+fp),
               'recall': tp/all_targets if all_targets else None,
               'small_recall': total['small']/targets['small'] if targets.get('small') else None,
               'fp_per_100_frames': 100*fp/frames}
        if row['precision'] >= min_precision and (best_precision is None or tp > best_precision['tp']):
            best_precision = row
        if fp <= fp_budget and (best_budget is None or tp > best_budget['tp']):
            best_budget = row
    return {'min_precision': min_precision, 'max_fire_fp_budget': fp_budget,
            'best_at_precision': best_precision, 'best_within_fp_budget': best_budget}


class ThermalValidator(TransferValidator):
    def __init__(self, profile, *, perturbation='clean', **kwargs):
        super().__init__(**kwargs)
        self.profile = profile
        self.perturbation = perturbation
        self.profile_check = None

    def init_metrics(self, model):
        super().init_metrics(model)
        self.profile_check = None
        self.fire_events = []
        self.fire_targets = Counter()
        self.fire_id = next(cid for cid, name in self.names.items() if name == 'fire')

    def preprocess(self, batch):
        raw = super().preprocess(batch)
        batch = process_batch(raw, self.profile, perturbation=self.perturbation)
        if self.profile_check is None:
            self.profile_check = verify_profile(raw, batch)
        return batch

    def get_stats(self):
        stats = super().get_stats()
        if self.training:
            positions = {int(cid): i for i, cid in enumerate(self.metrics.ap_class_index)}
            for cid, label in self.names.items():
                values = self.metrics.class_result(positions[cid]) if cid in positions else (0.,)*4
                stats.update({f'metrics/{label}_{name}': float(value) for name, value in zip(CLASS_METRICS, values)})
                if cid == self.fire_id and cid in positions:
                    stats['fitness'] = float(values[3])
        return stats

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        if self.training:
            return
        for i, pred in enumerate(preds):
            target = self._prepare_batch(i,batch)
            gt = target['bboxes'][target['cls'] == self.fire_id]
            gt_native = self.scale_preds({'bboxes':gt},target)['bboxes']
            h,w = target['ori_shape']
            sizes = [area_group(area/(h*w)) for area in (gt_native[:,2:] - gt_native[:,:2]).prod(1).tolist()]
            self.fire_targets.update(sizes)
            keep = pred['cls'] == self.fire_id
            conf = pred['conf'][keep]
            ious = box_iou(pred['bboxes'][keep],gt).cpu().numpy()
            matched = set()
            confidences = conf.tolist()
            for j in sorted(range(len(confidences)), key=confidences.__getitem__, reverse=True):
                group = 'fp'
                for k in np.argsort(-ious[j]):
                    if ious[j,k] < IOU:
                        break
                    if k not in matched:
                        matched.add(k)
                        group = sizes[k]
                        break
                self.fire_events.append((confidences[j], group))

    def save_transfer_analysis(self, output):
        super().save_transfer_analysis(output)
        write_json(output/'fire_operating_points.json', {
            'profile': self.profile.name, 'window': self.profile.window, 'perturbation': self.perturbation,
            'frames': self.seen, 'iou': IOU, 'targets': self.fire_targets, 'first_batch': self.profile_check,
            **operating_points(self.fire_events,self.fire_targets,self.seen),
        })


class ThermalM5Trainer(MidFusionTrainer):
    def __init__(self, *, metadata, **kwargs):
        settings = metadata['thermal']
        self.thermal_profile = ThermalProfile(settings['profile'], settings['window'])
        super().__init__(metadata=metadata, **kwargs)

    def get_validator(self):
        self.loss_names = ('box_loss','cls_loss','dfl_loss')
        return ThermalValidator(self.thermal_profile, dataloader=self.test_loader, save_dir=self.save_dir,
                                args=copy(self.args), _callbacks=self.callbacks)

    def preprocess_batch(self, batch):
        raw = super().preprocess_batch(batch)
        batch = process_batch(raw, self.thermal_profile, training=True)
        if not self.first_step_verified:
            self.report['thermal_train_check'] = verify_profile(raw, batch)
        return batch

    def finish_smoke(self):
        super().finish_smoke()
        self.report['thermal_val_check'] = self.validator.profile_check
        write_json(self.save_dir/'first_step.json',self.report)


class ThermalSpatialTrainer(ThermalM5Trainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return install_spatial_gate(super().get_model(cfg,weights,verbose))

    def optimizer_step(self):
        if self.first_step_verified:
            return super().optimizer_step()
        weight = self.model.model[0].gate.weight
        if weight.grad is None or not torch.isfinite(weight.grad).all() or not torch.any(weight.grad):
            raise RuntimeError('La compuerta espacial debe recibir gradiente')
        before = weight.detach().clone()
        try:
            super().optimizer_step()
        finally:
            if self.first_step_verified:
                change = float((weight.detach()-before).abs().max())
                if change <= 0:
                    raise RuntimeError('La compuerta espacial debe actualizarse')
                self.report['spatial_gate_max_weight_change'] = change
                write_json(self.save_dir/'first_step.json',self.report)

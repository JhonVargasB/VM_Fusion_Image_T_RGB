"""Medir la dependencia de un detector RGB-T respecto de cada modalidad en el video 1."""

import argparse
import json
from pathlib import Path

import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader
from ultralytics.nn.tasks import load_checkpoint

from datos import NAMES, build_dataset
from experiments.train_transfer import device_for, load_dataset_stage
from src.evaluate import CLASS_METRICS, write_table
from src.transfer_data import digest
from src.transfer_metrics import TransferValidator
from src.transfer_trainer import write_json


MODES = ('rgbt', 'flatten_thermal', 'flatten_rgb')


class ModalityValidator(TransferValidator):
    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if self.mode == 'rgbt':
            return batch
        channels = slice(3, 4) if self.mode == 'flatten_thermal' else slice(0, 3)
        images = batch['img']
        for index, ((rh, rw), (left, top)) in enumerate(batch['ratio_pad']):
            height, width = batch['ori_shape'][index]
            content = images[index, channels, top:top + round(height * rh), left:left + round(width * rw)]
            content.copy_(content.mean(dim=(1, 2), keepdim=True).expand_as(content))
        return batch


def audit(checkpoints, output, device):
    _, data, fingerprint, manifest = load_dataset_stage('rgbt3m')
    dataset = build_dataset(data, split='val', imgsz=640, batch=4)
    videos = {dataset.pairs[Path(path).stem]['video_id'] for path in dataset.im_files}
    if videos != {1} or len(dataset) != manifest['counts']['val']['pairs']:
        raise ValueError('La auditoría requiere únicamente el video 1')
    loader = build_dataloader(dataset, batch=4, workers=0, shuffle=False)
    rows = []
    for index, checkpoint in enumerate(checkpoints, 1):
        model, state = load_checkpoint(checkpoint)
        if model.names != NAMES or model.yaml.get('rgbt_fusion') != 'p2_concat':
            raise ValueError('Selecciona un checkpoint de fusión media RGB-T de tres clases')
        epoch, sha = state['epoch'] + 1, digest(checkpoint)
        del model, state
        for mode in MODES:
            folder = output / f'{index}_{checkpoint.parent.parent.parent.name}' / mode
            args = get_cfg(overrides={
                'data': str(data), 'split': 'val', 'imgsz': 640, 'batch': 4,
                'device': 'cpu' if device.type == 'cpu' else str(device.index),
                'workers': 0, 'plots': False, 'conf': .001, 'iou': .7, 'max_det': 300, 'half': False,
            })
            validator = ModalityValidator(mode, dataloader=loader, save_dir=folder, args=args)
            print(f'{checkpoint.parent.parent.parent.name} · {mode}', flush=True)
            validator(model=checkpoint)
            if validator.seen != len(dataset) or set(validator.metrics.ap_class_index) != set(NAMES):
                raise RuntimeError('La auditoría debe evaluar las tres clases del video 1')
            validator.save_transfer_analysis(folder)
            diagnostic = json.loads((folder/'fire_by_size.json').read_text())
            meta = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha, 'epoch': epoch,
                    'video': 1, 'frames': validator.seen, 'mode': mode, 'dataset_fingerprint': fingerprint,
                    'device': str(validator.device)}
            classes = []
            for i, cid in enumerate(validator.metrics.ap_class_index):
                label = NAMES[cid]
                instances = int(validator.metrics.nt_per_class[cid])
                if instances != manifest['counts']['val'][label]:
                    raise RuntimeError(f'Conteo inesperado de {label} en validación')
                classes.append({'class': label, 'instances': instances,
                                **dict(zip(CLASS_METRICS, map(float, validator.metrics.class_result(i)))),
                                'tp_conf025': diagnostic['errors'][f'{label}_tp'],
                                'fp_conf025': diagnostic['errors'][f'{label}_fp']})
            write_json(folder/'summary.json', {**meta, 'classes': classes, 'fire_by_size': diagnostic['fire']})
            rows.extend({**meta, **row} for row in classes)
    write_table(output/'comparison.csv', rows[0].keys(), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    try:
        device = device_for(args.device)
        args.output.mkdir(parents=True)
        audit([p.expanduser().resolve(strict=True) for p in args.checkpoints], args.output.resolve(), device)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

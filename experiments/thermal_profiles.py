"""Comparar tratamientos térmicos bajo una arquitectura M5 y el reparto congelado."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.torch_utils import get_flops

from datos import NAMES, build_dataset
from experiments.train_mid_fusion_cpca import environment, initial_weights, train_run
from experiments.train_transfer import SETTINGS, date_name, device_for, load_dataset_stage, stage_lock
from src.evaluate import CLASS_METRICS, METRICS
from src.models.mid_fusion import P2Fusion
from src.models.mid_fusion_spatial_gate import SpatialP2Fusion
from src.thermal_profile_trainer import ThermalM5Trainer, ThermalSpatialTrainer, ThermalValidator
from src.thermal_profiles import A1_LIMITS, CLIP, EPSILON, PERTURBATIONS, PROFILES, WINDOWS, ThermalProfile, process_batch
from src.train import PROJECT_DIR
from src.transfer_data import digest, json_digest, smoke_subset
from src.transfer_trainer import write_json

RUNS = PROJECT_DIR/'runs/m5_thermal_profiles'
EXTRA = ('experiments/thermal_profiles.py','src/thermal_profiles.py','src/thermal_profile_trainer.py',
         'src/models/mid_fusion_spatial_gate.py')
INFERENCE_PROFILES = [ThermalProfile('a0')] + [ThermalProfile(p,w) for p in ('a3','a4') for w in WINDOWS]


def thermal_spec(profile):
    return {'profile': profile.name, 'window': profile.window, 'epsilon': EPSILON,
            'z_clip': CLIP, 'a1_ranges_gain_contrast_offset_gamma': A1_LIMITS}


def profile_name(profile):
    return profile.name if profile.window is None else f'{profile.name}_w{profile.window}'


def validation_data(data, batch):
    dataset = build_dataset(data, split='val', imgsz=640, batch=batch, augment=False)
    if len(dataset) != 1623 or {dataset.pairs[Path(p).stem]['video_id'] for p in dataset.im_files} != {1}:
        raise ValueError('La evaluación comparativa utiliza solo los 1.623 pares del video 1')
    return dataset


def val_args(data, device, batch):
    return get_cfg(overrides={
        'data':str(data), 'split':'val', 'imgsz':640, 'batch':batch,
        'device':'cpu' if device.type == 'cpu' else str(device.index),
        'workers':0, 'plots':False, 'conf':.001, 'iou':.7, 'max_det':300, 'half':False,
    })


def checked_model(checkpoint, device=None, fuse=False):
    model, state = load_checkpoint(checkpoint,device=device,fuse=fuse)
    if (model.names != NAMES or type(model.model[0]) not in (P2Fusion, SpatialP2Fusion) or
            model.yaml.get('rgbt_attention') or model.yaml.get('rgbt_splicing')):
        raise ValueError('Se requiere M5 de tres clases con concatenación o compuerta P2')
    return model,state


def estimate_network_flops(model):
    flops = get_flops(model,640)
    if flops:
        return flops, 'Ultralytics/THOP'
    with torch.inference_mode(), torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True,
    ) as profiler:
        model(torch.zeros(1,4,640,640))
    return sum(event.flops for event in profiler.key_averages())/1e9, 'PyTorch profiler, supported operators'


def evaluate(args, data, fingerprint, device):
    checkpoint = args.evaluate.expanduser().resolve()
    model,state = checked_model(checkpoint)
    fusion = 'spatial' if isinstance(model.model[0],SpatialP2Fusion) else 'concat'
    del model
    epoch = state.get('epoch',-1)+1
    stage_path = checkpoint.parent.parent/'stage.json'
    stage = json.loads(stage_path.read_text()) if stage_path.is_file() else {}
    stored = stage.get('thermal', {'profile':'a0','window':None})
    trained = ThermalProfile(stored['profile'],stored['window'])
    profile = ThermalProfile(args.profile,args.window) if args.profile is not None else trained
    if profile != trained and not args.frozen_probe:
        raise ValueError('Usa el tratamiento del checkpoint o indica --frozen-probe para una sonda')
    if stage.get('dataset_fingerprint') != fingerprint:
        raise ValueError('El checkpoint requiere el mismo reparto de desarrollo')
    dataset = validation_data(data,4)
    args.output.mkdir(parents=True)
    del state
    for distortion in args.perturbations:
        folder = args.output/distortion
        loader = build_dataloader(dataset,batch=4,workers=0,shuffle=False)
        validator = ThermalValidator(profile, perturbation=distortion, dataloader=loader,
                                     args=val_args(data,device,4),save_dir=folder)
        validator(model=checkpoint)
        if validator.seen != len(dataset):
            raise RuntimeError('La evaluación no consumió todo el video 1')
        validator.save_transfer_analysis(folder)
        m = validator.metrics
        classes = {NAMES[cid]:dict(zip(CLASS_METRICS, map(float,m.class_result(i))))
                   for i,cid in enumerate(m.ap_class_index.tolist())}
        write_json(folder/'summary.json', {
            'video':1, 'pairs':len(dataset), 'perturbation':distortion,
            'checkpoint':str(checkpoint), 'checkpoint_sha256':digest(checkpoint), 'epoch':epoch,
            'device':str(validator.device), 'trained':asdict(trained), 'input':asdict(profile), 'fusion':fusion,
            'frozen_profile_override':profile != trained,
            'metrics':dict(zip(METRICS, map(float,m.mean_results()))), 'classes':classes,
        })


def benchmark(args, data, device):
    checkpoint = args.benchmark.expanduser().resolve()
    dataset = validation_data(data,1)
    raw,_ = checked_model(checkpoint,device=torch.device('cpu'))
    params = sum(p.numel() for p in raw.parameters())
    flops, flops_method = estimate_network_flops(raw)
    del raw
    model,_ = checked_model(checkpoint,device=device,fuse=True)
    args.output.mkdir(parents=True)
    validator = ThermalValidator(ThermalProfile('a0'),args=val_args(data,device,1),save_dir=args.output)
    validator.nc,validator.end2end = len(NAMES),getattr(model,'end2end',False)
    validator.args.conf = .25

    def stamp():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return perf_counter()

    warmup, repeats = 20, args.repeats
    rows = []
    for profile in INFERENCE_PROFILES:
        records = []
        with torch.inference_mode():
            for i in range(warmup+repeats):
                start = stamp()
                sample = dataset[i*len(dataset)//(warmup+repeats)]
                batch = {'img':sample['img'][None].to(device,dtype=torch.float32)/255,
                         'ori_shape':[sample['ori_shape']], 'ratio_pad':[sample['ratio_pad']]}
                loaded = stamp()
                received = process_batch(batch,profile)['img']
                processed = stamp()
                predictions = model(received)
                network = stamp()
                validator.postprocess(predictions)
                end = stamp()
                if i >= warmup:
                    records.append(np.diff([start,loaded,processed,network,end])*1000)
        array = np.array(records)
        measurements = {}
        for stage, values in zip(('load_and_normalize','thermal_profile','forward','nms','total'),
                                 (*array.T,array.sum(1))):
            measurements[stage] = {'median_ms':float(np.median(values)), 'p95_ms':float(np.percentile(values,95))}
        rows.append({'profile':asdict(profile), 'latency':measurements})
    write_json(args.output/'efficiency.json', {
        'video':1, 'checkpoint_sha256':digest(checkpoint), 'imgsz':640, 'batch':1, 'device':str(device),
        'gpu':torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'fp32_fused':True, 'warmup':warmup, 'repeats':repeats, 'nms_conf':.25, 'nms_iou':.7,
        'parameters':params, 'network_gflops':flops, 'flops_method':flops_method, 'results':rows,
    })


def train(args, directory, data, fingerprint, manifest, device):
    profile = ThermalProfile(args.profile or 'a0',args.window)
    weights = initial_weights(args.weights)
    smoke = args.epochs is None
    recipe = 'smoke' if smoke else 'train'
    fusion = args.fusion or 'concat'
    trainer_type = ThermalSpatialTrainer if fusion == 'spatial' else ThermalM5Trainer
    model = {'model':'yolo11n','channels':4,'fusion':fusion,'classes':list(NAMES.values())}
    variant = f'm5_thermal_{profile_name(profile)}'
    if fusion == 'spatial':
        variant += '_spatial'
    report = {
        'variant':variant, 'stage':recipe,
        'configuration':{'model':model,'settings':{**SETTINGS,'epochs':args.epochs or 1,'lr0':.001},
                         'augmentation':'baseline'},
        'thermal':thermal_spec(profile), 'checkpoint_selection':'video1_fire_ap50_95',
        'dataset_fingerprint':fingerprint, 'source_checkpoint':str(weights), 'source_sha256':digest(weights),
        'software':environment(EXTRA),'device':str(device),
        'gpu':torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
    }
    report['transfer_key'] = json_digest(report)
    if smoke:
        with stage_lock(RUNS/'_data',fingerprint[:20]):
            subset = smoke_subset(directory,RUNS/'_data'/fingerprint[:20],'rgbt3m')
        data = subset/'transfer.yaml'
        manifest = json.loads((subset/'preparation.json').read_text())
    run_label = profile_name(profile) if fusion == 'concat' else f'{profile_name(profile)}_spatial'
    target = RUNS/f'{recipe}_{run_label}_{date_name()}'
    train_run(target,data,manifest,report,device,smoke=smoke,trainer_type=trainer_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--epochs',type=int,help='Entrenar N épocas. Omitir para comprobar un paso.')
    modes.add_argument('--evaluate',type=Path,metavar='CHECKPOINT')
    modes.add_argument('--benchmark',type=Path,metavar='CHECKPOINT')
    parser.add_argument('--profile',type=str.lower,choices=PROFILES)
    parser.add_argument('--window',type=int,choices=WINDOWS)
    parser.add_argument('--fusion',choices=('concat','spatial'),help='Variante de entrenamiento posterior a A0–A4.')
    parser.add_argument('--device',default='0')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--perturbations',choices=PERTURBATIONS,nargs='+',default=list(PERTURBATIONS))
    parser.add_argument('--frozen-probe',action='store_true')
    parser.add_argument('--repeats',type=int,default=100)
    args = parser.parse_args()
    if (args.evaluate or args.benchmark) and args.output is None:
        parser.error('Indica una carpeta nueva con --output')
    if (args.evaluate or args.benchmark) and args.fusion is not None:
        parser.error('La evaluación y el benchmark usan la arquitectura guardada')
    if args.window is not None and args.profile is None:
        parser.error('--window requiere un perfil explícito')
    if len(set(args.perturbations)) != len(args.perturbations):
        parser.error('Cada perturbación se puede evaluar una sola vez')
    if (args.epochs is not None and args.epochs <= 0) or not 1 <= args.repeats <= 1600:
        parser.error('Cantidad de épocas o repeticiones inválida')
    try:
        device = device_for(args.device)
        directory,data,fingerprint,manifest = load_dataset_stage('rgbt3m')
        if manifest['train_videos'] != [2,3,4,5,8,10] or manifest['val_videos'] != [1]:
            raise ValueError('El reparto de desarrollo cambió')
        if args.evaluate:
            evaluate(args,data,fingerprint,device)
        elif args.benchmark:
            benchmark(args,data,device)
        else:
            train(args,directory,data,fingerprint,manifest,device)
    except (OSError,ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

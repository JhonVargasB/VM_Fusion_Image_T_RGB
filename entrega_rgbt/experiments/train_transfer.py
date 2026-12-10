"""Prepara, verifica y ejecuta las estrategias de transferencia P0–P5 para M2."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gc
import json
from pathlib import Path
import platform
import re
import shutil
from time import perf_counter

import torch
import ultralytics
from ultralytics.nn.tasks import load_checkpoint
import yaml

from datos import dataset_config, training_options
from src.augment import MODERATE_PROFILE
from src.evaluate import save_validation_summary
from src.train import BATCH_SIZE, IMAGE_SIZE, PROJECT_DIR, SEED
from src.transfer_data import (CHANNELS, DATA_ROOT, assert_development, dataset_path, digest,
                               json_digest, prepare_all, smoke_subset, verify_snapshot)
from src.transfer_metrics import benchmark, compare_transfer
from src.transfer_trainer import TransferTrainer, write_json


CONFIG = PROJECT_DIR/'configs/pretraining'
RUNS = PROJECT_DIR/'runs/transfer'
SETTINGS = {'imgsz':IMAGE_SIZE,'batch':BATCH_SIZE,'optimizer':'SGD','momentum':.937,
            'weight_decay':.0005,'seed':SEED,'amp':False,'deterministic':True,
            'nbs':BATCH_SIZE,'warmup_epochs':0,'patience':0,'workers':0}


def apply_settings(spec, values, field, cast):
    for set_value in values:
        stage, sep, raw = set_value.partition('=')
        if stage not in spec or not sep:
            raise ValueError(f'Usa ETAPA=VALOR para {field}: {set_value}')
        val = cast(raw)
        if field in ('epochs','lr') and not 0<val<float('inf'):
            raise ValueError(f'Valor inválido de {field}: {val}')
        spec[stage][field] = val


def stage_config(args):
    stages = yaml.safe_load((CONFIG/'stages.yaml').read_text())
    apply_settings(stages,args.epochs,'epochs',int)
    apply_settings(stages,args.lr,'lr',float)
    apply_settings(stages,args.augmentation,'augmentation',str)
    for name,item in stages.items():
        if item['channels']!=CHANNELS[name] or item['augmentation'] not in ('baseline',MODERATE_PROFILE):
            raise ValueError(f'Configuración de etapa inválida: {name}')
        if item['channels']!=4 and item['augmentation']==MODERATE_PROFILE:
            raise ValueError('El perfil moderado exige RGB-T')
    return stages


def software():
    paths = ['datos.py','src/models/yolo11n.py','src/augment.py','src/baseline.py','src/evaluate.py',
             'src/smoke_test.py','src/transfer_weights.py','src/transfer_trainer.py','src/transfer_metrics.py',
             'src/transfer_data.py','experiments/train_transfer.py','configs/models/m2_ef4.yaml']
    return {'python':platform.python_version(),'torch':str(torch.__version__),'cuda_build':torch.version.cuda,
            'ultralytics':ultralytics.__version__,'code_sha256':json_digest({p:digest(PROJECT_DIR/p) for p in paths})}


def device_for(value):
    if value=='cpu':
        torch.set_num_threads(min(torch.get_num_threads(),4))
        return torch.device('cpu')
    if not value.isascii() or not value.isdecimal():
        raise ValueError('Indica un índice CUDA o cpu')
    if not torch.cuda.is_available() or int(value)>=torch.cuda.device_count():
        raise ValueError('CUDA no está disponible para PyTorch en el dispositivo solicitado')
    return torch.device(f'cuda:{value}')


def date_name():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


@contextmanager
def stage_lock(folder, key):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/f'.{key}.lock').open('a') as file:
        try:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'Otra corrida está trabajando en {key}') from exc
        yield


def load_dataset_stage(stage):
    directory = dataset_path(stage)
    provenance = verify_snapshot(directory)
    assert_development(json.loads((directory/'pairs.json').read_text()))
    path = directory/('C.yaml' if stage=='rgbt3m' else 'transfer.yaml')
    ds = dataset_config(path)
    manifest = json.loads((directory/'preparation.json').read_text())
    if ds['channels']!=CHANNELS[stage] or set(manifest['counts'])!={'train','val'}:
        raise ValueError(f'El dataset preparado no corresponde a {stage}')
    return directory,path,provenance,manifest


def stage_run(runs, stage, strategy, spec, source, data, env, device, mode, run_id, final_protocol,
              training_metrics_every=0):
    directory,data_path,fingerprint,manifest = data
    diagnostic = stage!='rgbt3m'
    smoke = mode=='smoke'
    epochs = 1 if smoke else spec['epochs']
    configuration = {'stage':stage,'model':{'variant':'m2_ef4','channels':spec['channels'],'attention':None},
                     'dataset_fingerprint':fingerprint, 'dataset':str(data_path),
                     'software':env, 'device':str(device),
                     'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                     'settings':{**SETTINGS,'epochs':epochs,'lr0':spec['lr'],'augmentation':spec['augmentation'],
                                 'train_metrics_every':training_metrics_every},
                     'input_sha256':digest(source),'mode':'smoke' if smoke else 'train'}
    key = json_digest(configuration)
    if diagnostic:
        parent, base = runs/'_stages'/stage, key[:20]
    else:
        parent, base = runs/f'm2_{strategy}', f'train_{run_id}_{key[:12]}'
    with stage_lock(parent,base):
        attempts = sorted(parent.glob(base+'_retry_*'))
        target = attempts[-1] if attempts else parent/base
        completion = target/'complete.json'
        last = target/'weights/last.pt'
        if completion.is_file():
            done = json.loads(completion.read_text())
            if done['transfer_key']!=key or digest(last)!=done['checkpoint_sha256']:
                raise ValueError(f'Checkpoint reutilizable modificado: {last}')
            print(f'Reutilizado {stage}: {last}',flush=True)
            return last,dict(done,reused=True)
        resume = None
        completed_epochs = False
        if (target/'stage.json').is_file():
            if mode!='resume':
                raise ValueError(f'Etapa interrumpida en {target}; ejecuta el mismo comando con --resume')
            previous = json.loads((target/'stage.json').read_text())
            if previous['transfer_key']!=key:
                raise ValueError('La configuración solicitada no coincide con la etapa guardada')
            if last.is_file():
                _, checkpoint = load_checkpoint(last)
                if checkpoint.get('transfer_key')!=key or checkpoint.get('optimizer') is None:
                    raise ValueError(f'El checkpoint no permite reanudar: {last}')
                # Si la interrupción ocurrió al guardar best, last aún contiene el EMA elegido.
                if checkpoint['train_metrics']['fitness']==checkpoint['best_fitness']:
                    best = last.with_name('best.pt')
                    pending = best.with_suffix('.tmp')
                    shutil.copyfile(last,pending)
                    pending.replace(best)
                completed_epochs = checkpoint['epoch']+1==epochs
                resume = last
                del checkpoint
            else:
                # El avance anterior al primer guardado se conserva como diagnóstico.
                target = parent/f'{base}_retry_{date_name()}'
                completion,last = target/'complete.json',target/'weights/last.pt'

        if smoke:
            subset = smoke_subset(directory,runs/'_data'/stage/fingerprint[:20],stage)
            data_path = subset/'transfer.yaml'
            manifest = json.loads((subset/'preparation.json').read_text())
        metadata = {'variant':f'm2_{strategy}' if not diagnostic else stage,
                    'strategy':strategy if not diagnostic else None,
                    'stage':stage,'transfer_key':key,'dataset_fingerprint':fingerprint,
                    'source_checkpoint':str(source),'source_sha256':configuration['input_sha256'],
                    'configuration':configuration,'validation_kind':'diagnostic_probe' if diagnostic or smoke else 'rgbt3m_video1',
                    'final_protocol':final_protocol if not diagnostic else None}
        target.mkdir(parents=True,exist_ok=True)
        if not (target/'stage.json').is_file():
            write_json(target/'stage.json',metadata)
        overrides = {**training_options(),**SETTINGS,'data':str(data_path),
                     'model':'yolo11n.yaml','pretrained':str(source),'device':str(device.index) if device.type=='cuda' else 'cpu',
                     'epochs':epochs,'lr0':spec['lr'],'project':str(target.parent),'name':target.name,
                     'exist_ok':True,'save':not smoke,'plots':not smoke and not diagnostic,'val':not diagnostic}
        if resume and not completed_epochs:
            overrides['resume']=str(resume)
        trainer=TransferTrainer(overrides=overrides,manifest=manifest,metadata=metadata,
                                smoke_only=smoke,diagnostic_only=diagnostic,
                                train_metrics_every=training_metrics_every,
                                augmentation_profile=spec['augmentation'])
        if completed_epochs:
            # Un cierre anterior pudo haberse interrumpido después del último guardado.
            _, checkpoint=load_checkpoint(last)
            trainer.budget = checkpoint['transfer_budget']
            if not diagnostic:
                started=perf_counter()
                trainer.test_loader=trainer.get_dataloader(trainer.data['val'],batch_size=BATCH_SIZE*2,rank=-1,mode='val')
                trainer.validator=trainer.get_validator()
                trainer.finish_validation()
                trainer.budget['elapsed_seconds'] += perf_counter()-started
                save_validation_summary(trainer,trainer.budget['elapsed_seconds'])
        else:
            trainer.train()
        done={'stage':stage,'transfer_key':key,'checkpoint':str(last),'checkpoint_sha256':digest(last),
              'budget':trainer.budget,'first_step':str(target/'first_step.json')}
        if not smoke and trainer.budget['epochs_completed']!=epochs:
            raise RuntimeError('La etapa se interrumpió antes de completar las épocas; reanúdala con --resume')
        write_json(completion,done)
        return last,dict(done,reused=False)


def bind_plan(runs, strategy, run_id, plan, mode):
    folder = runs/'_plans'
    name = f'm2_{strategy}_{run_id}'
    with stage_lock(folder,name):
        file = folder/f'{name}.json'
        if file.exists():
            if json.loads(file.read_text()) != plan:
                raise ValueError(f'El plan {name} cambió. Para otra configuración usa un --run-id nuevo')
        elif mode=='resume':
            raise ValueError(f'No existe un plan guardado para reanudar: {name}')
        else:
            write_json(file,plan)


def run(args, mode):
    device = device_for(args.device)
    stages = stage_config(args)
    env = software()
    default = PROJECT_DIR/'yolo11n.pt'
    if not default.is_file():
        default = Path.home()/'yolo11n.pt'
    weights=(args.weights or default).expanduser().resolve()
    if not weights.is_file() or weights.suffix!='.pt':
        raise FileNotFoundError('Indica el YOLO11n COCO original local mediante --weights')
    checkpoint, _ = load_checkpoint(weights)
    if checkpoint.model[0].conv.in_channels!=3 or len(checkpoint.names)!=80 or checkpoint.names[0]!='person':
        raise ValueError('La inicialización debe ser el YOLO11n RGB preentrenado en COCO')
    del checkpoint
    strategies = (args.strategy,) if args.strategy else tuple(f'p{i}' for i in range(6))
    cache={}
    runs=RUNS/('smoke' if mode=='smoke' else '')
    coco_sha = digest(weights)
    common = {'settings':SETTINGS,'device':str(device),'coco_sha256':coco_sha,'software':env,
              'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None}
    started = perf_counter()
    for strategy in strategies:
        source = weights
        sequence=yaml.safe_load((CONFIG/f'{strategy}.yaml').read_text())['stages']
        if sequence[-1]!='rgbt3m' or len(set(sequence))!=len(sequence):
            raise ValueError(f'Estrategia inválida: {strategy}')
        for stage in sequence:
            if stage not in cache:
                cache[stage]=load_dataset_stage(stage)
        aux=[]
        final_protocol = json_digest({**common,'rgbt3m':stages['rgbt3m'],
                                      'train_metrics_every':args.train_metrics_every})
        bind_plan(runs,strategy,args.run_id, {
            **common,'sequence':sequence,'stages':{s:stages[s] for s in sequence},
            'datasets':{s:cache[s][2] for s in sequence},'final_protocol':final_protocol,
        }, mode)
        for stage in sequence:
            source,done=stage_run(runs,stage,strategy,stages[stage],source,cache[stage],env,
                                  device,mode,args.run_id,final_protocol,
                                  args.train_metrics_every if stage=='rgbt3m' else 0)
            if stage!='rgbt3m':
                aux.append(done)
            if device.type=='cuda':
                gc.collect()
                torch.cuda.empty_cache()
        result = source.parents[1]/'pipeline.json'
        if not result.exists():
            write_json(result,{'strategy':strategy,'stages':sequence,'auxiliary':aux,
                               'final':done,'final_protocol':final_protocol,'smoke':mode=='smoke'})
    print(f'{len(strategies)} estrategias procesadas en {perf_counter()-started:.1f} s',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    actions=ap.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--smoke',action='store_true',help='Un paso real por etapa; sin corrida larga')
    actions.add_argument('--train',action='store_true')
    actions.add_argument('--resume',action='store_true')
    actions.add_argument('--compare',action='store_true')
    actions.add_argument('--benchmark',type=Path,metavar='CARPETA_DE_CORRIDA')
    ap.add_argument('--strategy',choices=[f'p{i}' for i in range(6)])
    ap.add_argument('--root',type=Path,default=DATA_ROOT)
    ap.add_argument('--flame-thermal',type=Path,default=PROJECT_DIR/'artifacts/flame2_dt_thermal/png')
    ap.add_argument('--ignite',type=Path,default=PROJECT_DIR/'artifacts/ignite_candidate_v1')
    ap.add_argument('--device',default='0')
    ap.add_argument('--weights',type=Path)
    ap.add_argument('--run-id',default='default')
    ap.add_argument('--epochs',action='append',default=[],metavar='ETAPA=N')
    ap.add_argument('--lr',action='append',default=[],metavar='ETAPA=LR')
    ap.add_argument('--augmentation',action='append',default=[],metavar='ETAPA=PERFIL')
    ap.add_argument('--train-metrics-every',type=int,default=0, metavar='N')
    args=ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',args.run_id):
        ap.error('--run-id debe contener de 1 a 48 letras, números, guiones o guiones bajos')
    if (args.train or args.resume) and not args.strategy:
        ap.error('Especifica una estrategia para cada entrenamiento largo')
    if args.train_metrics_every<0 or args.train_metrics_every and not (args.train or args.resume):
        ap.error('--train-metrics-every requiere --train o --resume y un intervalo positivo')
    try:
        if args.prepare:
            prepare_all(args.root.resolve(),args.flame_thermal.resolve(),args.ignite.resolve())
        elif args.compare:
            compare_transfer(RUNS,PROJECT_DIR/'reports/transfer')
        elif args.benchmark:
            target=args.benchmark.resolve()
            artifact=json.loads((target/'pipeline.json').read_text())
            if artifact['smoke'] or target.parent.parent!=RUNS:
                raise ValueError('Selecciona una corrida final completa de runs/transfer')
            _,data_path,fingerprint,_=load_dataset_stage('rgbt3m')
            summary=json.loads((target/'validation_summary.json').read_text())
            if fingerprint!=summary['dataset_fingerprint']:
                raise ValueError('La validación actual no coincide con la corrida')
            print(benchmark(data_path,target/'weights/best.pt',target,device_for(args.device)))
        else:
            run(args,'smoke' if args.smoke else 'resume' if args.resume else 'train')
    except (OSError,ValueError) as exc:
        ap.error(str(exc))


if __name__=='__main__':
    main()

"""Estudios reproducibles y secuenciales de presupuesto acotado."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import optuna

from experiments.multidomain import source
from src.transfer_data import PROJECT_DIR,digest,json_digest
from src.transfer_trainer import write_json


def parameters(trial):
    return {'optimizer':trial.suggest_categorical('optimizer',['SGD','AdamW']),
            'lr0':trial.suggest_float('lr0',1.e-4,.012,log=True),
            'momentum':trial.suggest_float('momentum',.80,.97),
            'weight_decay':trial.suggest_float('weight_decay',1.e-5,.002,log=True),
            'warmup_epochs':trial.suggest_float('warmup_epochs',0.,1.),
            'cos_lr':trial.suggest_categorical('cos_lr',[False,True]),
            'lrf':trial.suggest_float('lrf',.01,.30,log=True),
            'box':trial.suggest_float('box',4.,9.),'cls':trial.suggest_float('cls',.25,.85),
            'dfl':trial.suggest_float('dfl',.8,2.),
            'augmentation_strength':trial.suggest_float('augmentation_strength',.35,1.),
            'augmentation_probability':trial.suggest_float('augmentation_probability',.30,1.)}


def fold_signature(paths):
    groups=set()
    signatures=[]
    for path in paths:
        _,_,rows=source(path,fold=True)
        val={str(r['video_id']) for r in rows.values() if r['split']=='val'}
        if not val or val&groups:
            raise ValueError('Los ensayos requieren folds con validación disjunta')
        groups.update(val)
        signatures.append(json_digest({sid:(r['split'],r['rgb'],r['ir'],digest(r['label'])) for sid,r in rows.items()}))
    return signatures


def run(args):
    if args.trials<1 or (not args.demo and len(args.folds)<2):
        raise ValueError('Usa al menos dos folds para una búsqueda real')
    if not args.demo and min(args.steps,args.epochs,args.batch)<1:
        raise ValueError('Presupuesto inválido')
    storage_path=args.db.resolve()
    storage_path.parent.mkdir(parents=True,exist_ok=True)
    storage=optuna.storages.RDBStorage(
        url=f'sqlite:///{storage_path}',heartbeat_interval=10,grace_period=90,
        engine_kwargs={'connect_args':{'timeout':45}},
        heartbeat_stale_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=1),
    )
    study=optuna.create_study(storage=storage,study_name=args.study,load_if_exists=True,direction='maximize')
    protocol={'demo':args.demo,'sampling':args.sampling,'seed':args.seed,'model':args.model,'device':args.device,
              'steps':args.steps,'epochs':args.epochs,'batch':args.batch,'imgsz':args.imgsz,
              'folds':[] if args.demo else fold_signature(args.folds),
              'weights':digest(args.weights) if args.weights.is_file() else None}
    if 'protocol' in study.user_attrs and study.user_attrs['protocol']!=protocol:
        raise ValueError('La configuración del estudio persistente cambió')
    study.set_user_attr('protocol',protocol)
    # Un flujo reproducible por número de ensayo, también al abrir el SQLite más tarde.
    class TrialRandom(optuna.samplers.RandomSampler):
        def sample_independent(self,study,frozen,param,distribution):
            import hashlib
            token=f'{args.seed}:{frozen.number}:{param}'.encode()
            seed=int.from_bytes(hashlib.sha256(token).digest()[:4],'little')
            return optuna.samplers.RandomSampler(seed=seed).sample_independent(study,frozen,param,distribution)
    study.sampler=TrialRandom(seed=args.seed)
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=True)

    def objective(trial):
        hp=parameters(trial)
        seed=args.seed
        trial.set_user_attr('seed',seed)
        if args.demo:
            return -(hp['lr0']-.002)**2-hp['weight_decay']
        target=folder/f'{args.study}_trial_{trial.number:05}'
        target.mkdir()
        config=target/'hyperparameters.json'
        write_json(config,hp)
        values=[]
        for i,path in enumerate(args.folds):
            out=target/f'fold_{i:02}'
            argv=[sys.executable,'-m','experiments.multidomain','fold','--data',str(path.resolve()),
                  '--model',args.model,'--device',args.device,'--hyp',str(config),
                  '--weights',str(args.weights.resolve()),'--output',str(out),'--seed',str(seed),
                  '--augmentation','combined','--sampling',args.sampling,
                  '--steps',str(args.steps),'--epochs',str(args.epochs),'--batch',str(args.batch),
                  '--imgsz',str(args.imgsz)]
            with (target/f'fold_{i:02}.log').open('x',encoding='utf-8') as log:
                result=subprocess.run(argv,cwd=PROJECT_DIR,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Ensayo fallido. Ver {log.name}')
            val=json.loads((out/'fold/validation_summary.json').read_text())
            fire=next(c for c in val['classes'] if c['class_name']=='fire')
            if not fire['instances']:
                raise RuntimeError('El escenario carece de objetos fire')
            values.append(float(fire['ap50_95']))
            trial.set_user_attr('fold_fire_ap50_95',values.copy())
        return .5*(sum(values)/len(values)+min(values))

    study.optimize(objective,n_trials=args.trials,n_jobs=1,gc_after_trial=True,catch=(RuntimeError,))
    gc.collect()
    print(json.dumps({'study':args.study,'trials':len(study.trials),'states':[t.state.name for t in study.trials]}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',required=True,type=Path)
    p.add_argument('--study',default='multidomain')
    p.add_argument('--output',type=Path,default=PROJECT_DIR/'runs/experimental_optuna')
    p.add_argument('--folds',type=Path,nargs='*',default=[])
    p.add_argument('--weights',type=Path,default=Path.home()/'yolo11n.pt')
    p.add_argument('--device',default='0')
    p.add_argument('--model',choices=('m2','m5'),default='m5')
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--trials',type=int,default=1)
    p.add_argument('--sampling',default='domain+event+temporal')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--demo',action='store_true',help='Objetivo numérico sintético sin entrenamiento')
    run(p.parse_args())


if __name__=='__main__':
    main()

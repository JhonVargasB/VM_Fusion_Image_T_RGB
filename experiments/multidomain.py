"""Entradas nuevas para controles, entrenamiento conjunto y folds de desarrollo."""

import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import yaml

from datos import NAMES,dataset_config
from experiments.train_mid_fusion_cpca import initial_weights,train_run
from experiments.train_transfer import SETTINGS,date_name,device_for,software
from src.experimental_augment import PROFILES
from src.experimental_trainer import ExperimentalTrainer
from src.harmonization_sources import REFERENCE,TRAIN_VIDEOS
from src.models.mid_fusion_small import SCALES
from src.transfer_data import PROJECT_DIR,assert_development,digest,json_digest,probe_ids
from src.transfer_trainer import write_json

ROOT=PROJECT_DIR/'runs/experimental_multidomain'
REG=REFERENCE/'C.yaml'
STAGES=('control','joint-original','p6','p7','p8','fold','partial')
OPTIONS={'lr0','optimizer','momentum','weight_decay','warmup_epochs','cos_lr','lrf','box','cls','dfl'}


def source(path,rgb=False,fold=False,allow_partial=False):
    path=Path(path).resolve()
    data=dataset_config(path)
    if data.get('partial_annotations') and not allow_partial:
        raise ValueError('Este derivado requiere el experimento partial y su manifiesto de supervisión')
    base=Path(data['path']).resolve()
    pairs=json.loads(Path(data['rgbt_pairs']).read_text())
    assert_development(pairs)
    if not pairs or any(r['split'] not in ('train','val') for r in pairs.values()):
        raise ValueError(f'Reparto no admitido: {path}')
    if data['channels']!=(3 if rgb else 4) or data['experiment']!=('A' if rgb else 'C'):
        raise ValueError(f'Modalidades incompatibles: {path}')
    if rgb and (any(row.get('ir') for row in pairs.values()) or not {'fire','smoke'}<=set(data['names'].values())):
        raise ValueError('D-Fire debe ser RGB auténtico')
    if not rgb and (data['names']!=NAMES or any(not r.get('ir') for r in pairs.values())):
        raise ValueError('Se requieren pares RGB–T y las tres clases')
    provenance=base/'manifest.jsonl'
    details={}
    if provenance.is_file():
        for line in provenance.read_text().splitlines():
            entry=json.loads(line)
            details[entry['id']]=entry
        if details.keys()!=pairs.keys():
            raise ValueError('El manifiesto de procedencia no cubre todos los pares')
    sides=defaultdict(set)
    rows={}
    for sid,r in pairs.items():
        aux=details.get(sid,{})
        identity={key:aux[key] for key in ('dataset','group','event','sequence','frame','augmentation_evidence')
                  if aux.get(key) is not None and r.get(key) is None}
        r={**r,**identity}
        if 'fireman' in str(r['rgb']).lower() or 'fireman' in str(r.get('ir')).lower():
            raise ValueError('FireMan permanece reservado')
        video=str(r.get('video_id') or '')
        is_rgbt=r.get('dataset','rgbt3m')=='rgbt3m'
        if is_rgbt and video in ('9','video9'):
            raise ValueError('El video 9 permanece reservado')
        if is_rgbt and video in ('1','video1') and (r['split']=='train' or fold):
            raise ValueError('El video 1 solo puede usarse como validación histórica')
        seq=str(r.get('sequence') or video or sid)
        event=str(r.get('event') or r.get('group') or seq)
        sides[('event' if r.get('event') else r.get('dataset','dfire' if rgb else 'rgbt3m'),event)].add(r['split'])
        label=base/'labels'/r['split']/f'{sid}.txt'
        if not label.is_file():
            raise FileNotFoundError(label)
        rows[sid]={**r,'label':str(label)}
    if not rgb and any(len(v)>1 for v in sides.values()):
        raise ValueError('Un mismo evento o secuencia cruza el reparto')
    if not rgb and not {'train','val'}<=data.keys():
        raise ValueError('Se requieren train y validación separadas')
    return path,data,rows


def same_images(a,b):
    if a.keys()!=b.keys():
        raise ValueError('Las dos cohortes tienen IDs distintos')
    for key,r in a.items():
        other=b[key]
        if r['split']!=other['split']:
            raise ValueError(f'Partición diferente en {key}')
        for modality in ('rgb','ir'):
            x,y=Path(r[modality]),Path(other[modality])
            if x.resolve()!=y.resolve() and digest(x)!=digest(y):
                raise ValueError(f'Imágenes diferentes en {key} ({modality})')


def inventory(rows,technical=False):
    groups=defaultdict(set)
    counts=Counter()
    for r in rows.values():
        counts[r['split']]+=1
        groups[r['split']].add(str(r.get('video_id','unknown')))
    if technical:
        counts['val']=counts['train']
        groups['val']=groups['train']
    return {'counts':{k:{'pairs':counts[k]} for k in ('train','val')},
            **{f'{k}_videos':sorted(groups[k]) for k in ('train','val')},'technical_validation':technical}


def write_view(out,cfg,rows,technical=False):
    out.mkdir(parents=True)
    pairs={}
    data={k:cfg[k] for k in ('channels','names','experiment')}
    for sid,r in sorted(rows.items()):
        split=r['split']
        rgb=Path(r['rgb']).resolve(strict=True)
        label=Path(r['label']).resolve(strict=True)
        img_dir=out/'images'/split
        label_dir=out/'labels'/split
        img_dir.mkdir(exist_ok=True,parents=True)
        label_dir.mkdir(exist_ok=True,parents=True)
        (img_dir/f'{sid}{rgb.suffix}').symlink_to(rgb)
        (label_dir/f'{sid}.txt').symlink_to(label)
        pairs[sid]={k:v for k,v in r.items() if k!='label'}
        data[split]=f'images/{split}'
    if technical:
        data['val']=data['train']
    data.update(path=str(out.resolve()),rgbt_pairs=str((out/'pairs.json').resolve()))
    write_json(out/'pairs.json',pairs)
    write_json(out/'preparation.json',inventory(rows,technical))
    (out/'dataset.yaml').write_text(yaml.safe_dump(data),encoding='utf-8')
    return out/'dataset.yaml'


def small_rows(rows):
    selected={}
    for split in ('train','val'):
        candidates=[(sid,[(line,None) for line in Path(row['label']).read_text().splitlines() if line])
                    for sid,row in rows.items() if row['split']==split]
        selected.update({sid:rows[sid] for sid in probe_ids(candidates,4)})
    return selected


def run_one(target,path,model,settings,spec,device,weights,smoke):
    p,cfg,rows=source(path,rgb=model=='rgb',fold=spec['fold'],allow_partial=bool(spec['partial']))
    technical=model=='rgb' and 'val' not in cfg
    if spec['partial'] and {sid for sid,r in rows.items() if r['split']=='train'} != set(spec['partial']):
        raise ValueError('El manifiesto parcial debe declarar explícitamente todos los IDs de entrenamiento')
    actual=small_rows(rows) if smoke else rows
    p=write_view(target.parent/f'{target.name}_data',cfg,actual,technical)
    manifest=inventory(actual,technical)
    info={**spec,'model':model}
    report={'variant':f'{model}_{spec["stage"]}','configuration':{'settings':settings,'augmentation':'baseline'},
            'dataset_fingerprint':json_digest({sid:(r['split'],r['rgb'],r['ir'],digest(r['label'])) for sid,r in actual.items()}),
            'experimental':info,'source_checkpoint':str(weights),'source_sha256':digest(weights),
            'software':software(),'device':str(device),'checkpoint_selection':'last' if model=='rgb' else 'native_validation_fitness'}
    experiment_files=('experiments/multidomain.py','src/experimental_trainer.py','src/experimental_sampling.py',
                      'src/experimental_augment.py','src/partial_detection.py','src/models/mid_fusion_small.py',
                      'src/transfer_metrics.py')
    report['software']['experimental_sha256']=json_digest({p:digest(PROJECT_DIR/p) for p in experiment_files})
    report['transfer_key']=json_digest(report)
    train_run(target,p,manifest,report,device,smoke=smoke,trainer_type=ExperimentalTrainer)
    if not smoke:
        result=json.loads((target/'budget.json').read_text())
        if result['updates']!=settings['epochs']*spec['steps']:
            raise RuntimeError('El presupuesto efectivo difiere del plan')
    return target/'weights/last.pt'


def plan(args):
    exp=args.experiment
    if exp in ('control','fold','partial'):
        path=args.data or REG
        _,_,rows=source(path,fold=exp=='fold',allow_partial=exp=='partial')
        if exp=='control' and any(row.get('dataset','rgbt3m')!='rgbt3m' for row in rows.values()):
            raise ValueError('El control usa exclusivamente RGBT-3M')
        return [(exp,path,args.model,args.epochs)]
    if args.joint is None or args.original is None:
        raise ValueError('Se requieren las dos cohortes emparejadas --joint y --original')
    _,_,a=source(args.joint)
    _,_,b=source(args.original)
    same_images(a,b)
    if exp=='joint-original':
        return [(exp,args.original,args.model,args.epochs)]
    stages=[]
    joint_epochs=args.epochs-args.aux_epochs if exp in ('p7','p8') and not args.smoke else args.epochs
    if joint_epochs<1:
        raise ValueError('--epochs es el total. La etapa conjunta necesita al menos una época además de --aux-epochs')
    if exp=='p7':
        if not args.dfire:
            raise ValueError('P7 requiere --dfire con un YAML RGB')
        source(args.dfire,rgb=True)
        stages.append(('dfire_rgb',args.dfire,'rgb',args.aux_epochs))
    stages.append(('joint_harmonized',args.joint,args.model,joint_epochs))
    if exp=='p8':
        _,_,fine=source(args.data or REG)
        if any(row.get('dataset','rgbt3m')!='rgbt3m' for row in fine.values()):
            raise ValueError('El fine-tuning usa solamente RGBT-3M')
        def validation(rows):
            return {(Path(r['rgb']).resolve(),Path(r['ir']).resolve()) for r in rows.values() if r['split']=='val'}
        if validation(a)!=validation(fine):
            raise ValueError('P8 debe conservar exactamente la misma validación en ambas etapas')
        stages.append(('rgbt_finetune',args.data or REG,args.model,args.aux_epochs))
    return stages


def run(args):
    transforms=PROFILES[args.augmentation]
    overrides=json.loads(args.hyp.read_text()) if args.hyp else {}
    if set(overrides)-OPTIONS-{'augmentation_strength','augmentation_probability'}:
        raise ValueError('Hiperparámetros no reconocidos')
    strength=overrides.pop('augmentation_strength',transforms.strength)
    probability=overrides.pop('augmentation_probability',1.)
    if not 0<=probability<=1:
        raise ValueError('Probabilidad de aumento inválida')
    aug={k:(strength if k=='strength' else v*probability) for k,v in asdict(transforms).items()}
    partial=json.loads(args.partial.read_text()) if args.partial else {}
    if args.experiment=='partial' and (not partial or args.augmentation!='control'):
        raise ValueError('La pérdida parcial requiere --partial y perfiles sin transformaciones espaciales')
    if args.partial and args.experiment!='partial':
        raise ValueError('El manifiesto parcial requiere el experimento partial')
    if min(args.steps,args.epochs,args.aux_epochs,args.batch)<1 or args.imgsz%32:
        raise ValueError('Presupuestos e imgsz incompatibles')
    stages=plan(args)
    if args.plan:
        print(json.dumps({'stages':[(n,str(p),m,e*args.steps) for n,p,m,e in stages],
                          'sampling':args.sampling.split('+'),'augmentation':aug},indent=2))
        return
    device=device_for(args.device)
    weights=initial_weights(args.weights)
    root=args.output or ROOT/f'{args.experiment}_{args.model}_{date_name()}'
    root=root.resolve()
    root.mkdir(parents=True)
    for name,data,model,epochs in stages:
        steps=1 if args.smoke else args.steps
        settings={**SETTINGS,'batch':args.batch,'nbs':args.batch,'imgsz':args.imgsz,'seed':args.seed,
                  'epochs':1 if args.smoke else epochs,'lr0':.001,'close_mosaic':0,
                  'val':model!='rgb',**overrides}
        if args.smoke:
            settings['warmup_epochs']=0.
        spec={'stage':name,'steps':steps,'fold':args.experiment=='fold','sampling':args.sampling.split('+'),
              'sequence_cap':args.sequence_cap,'aug':aug,'partial':partial}
        weights=run_one(root/name,data,model,settings,spec,device,weights,args.smoke)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=STAGES)
    p.add_argument('--model',choices=('m2','m5',*SCALES),default='m5')
    for field in ('data','joint','original','dfire','partial','weights','hyp','output'):
        p.add_argument('--'+field,type=Path)
    p.add_argument('--device',default='0')
    p.add_argument('--augmentation',choices=PROFILES,default='control')
    p.add_argument('--sampling',default='uniform')
    p.add_argument('--sequence-cap',type=float)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--epochs',type=int,default=1,help='Épocas totales de la estrategia')
    p.add_argument('--aux-epochs',type=int,default=1,help='Parte del total usada para preentrenamiento o fine-tuning')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--seed',type=int,default=42)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--plan',action='store_true')
    args=p.parse_args()
    try:
        if args.model in SCALES and args.experiment=='p7':
            raise ValueError('Compara P2 sin mezclar preentrenamiento D-Fire durante la primera etapa')
        run(args)
    except (ValueError,OSError) as error:
        p.error(str(error))


if __name__=='__main__':
    main()

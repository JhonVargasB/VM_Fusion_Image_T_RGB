"""Folds por evento declarado o por video de desarrollo y agregación de resultados."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,pstdev

from experiments.multidomain import REG,source,write_view
from src.harmonization_sources import TRAIN_VIDEOS
from src.transfer_trainer import write_json


def folds(rows,events=None):
    events=events or {}
    if set(events)-{str(x) for x in TRAIN_VIDEOS} or not all(str(v).strip() for v in events.values()):
        raise ValueError('Mapa de eventos inválido')
    groups=defaultdict(set)
    kept={}
    for sid,row in rows.items():
        v=int(row['video_id'])
        if v==1:
            continue
        if v not in TRAIN_VIDEOS or row['split']!='train':
            raise ValueError('Video fuera del desarrollo permitido')
        group=str(events.get(str(v),f'video{v}'))
        groups[group].add(v)
        kept[sid]={**row,'event':group,'sequence':str(v),'dataset':'rgbt3m'}
    if len(groups)<2:
        raise ValueError('Se necesitan dos grupos independientes como mínimo')
    for g,ids in sorted(groups.items()):
        val={k for k,v in kept.items() if v['video_id'] in ids}
        train=kept.keys()-val
        if not train or not val:
            raise ValueError('Fold vacío')
        yield g,sorted(ids),{k:{**v,'split':'val' if k in val else 'train'} for k,v in kept.items()}


def prepare(out,event_map,limit):
    _,data,rows=source(REG)
    if limit:
        pools=defaultdict(list)
        for sid,row in sorted(rows.items()):
            if row['video_id'] in TRAIN_VIDEOS:
                pools[row['video_id']].append(sid)
        wanted=set()
        for pool in pools.values():
            n=min(limit,len(pool))
            wanted.update(pool[round(i*(len(pool)-1)/max(1,n-1))] for i in range(n))
        rows={sid:r for sid,r in rows.items() if sid in wanted}
    out.mkdir(parents=True)
    files=[]
    for i,(event,videos,view) in enumerate(folds(rows,event_map),1):
        path=write_view(out/f'fold_{i:02}',data,view)
        files.append({'event':event,'val_videos':videos,'dataset':str(path.resolve()),
                      'pairs':{s:sum(r['split']==s for r in view.values()) for s in ('train','val')}})
    write_json(out/'folds.json',{'event_map_supplied':bool(event_map),'historical_video1_reserved':True,
                                 'per_video_limit':limit,'folds':files})


def summarize(records):
    if len(records)<2:
        raise ValueError('Se requieren resultados de al menos dos escenarios')
    all_values=defaultdict(list)
    for row in records:
        for name,value in row['metrics'].items():
            if value is not None:
                all_values[name].append((row['scenario'],float(value)))
    return {k:{'mean':mean(v for _,v in points),'std_population':pstdev(v for _,v in points),
               'worst_value':min(v for _,v in points),'worst_scenario':min(points,key=lambda x:x[1])[0],
               'scenarios_with_support':len(points)}
            for k,points in all_values.items()}


def report(folders,out):
    records=[]
    videos=set()
    for folder in folders:
        result=json.loads((folder/'validation_summary.json').read_text())
        if not (folder/'complete.json').is_file():
            raise ValueError(f'Corrida inconclusa: {folder}')
        val=set(map(int,result['videos']))
        if not val or not val<=set(TRAIN_VIDEOS) or val&videos:
            raise ValueError('Escenarios repetidos o fuera de desarrollo')
        videos.update(val)
        per_class={f'{c["class_name"]}_{k}':c[k] if c['instances'] else None
                   for c in result['classes'] for k in ('ap50','ap50_95','recall')}
        size_report=folder/'classes_by_size.json'
        by_size=json.loads(size_report.read_text()) if size_report.is_file() else {
            'fire':json.loads((folder/'fire_by_size.json').read_text())['fire']}
        records.append({'scenario':','.join(map(str,sorted(val))),
                        'metrics':{**result['global_metrics'],**per_class,
                                   **{f'{category}_recall_{key}_conf025':value['recall']
                                      for category,metrics in by_size.items() for key,value in metrics.items()}}})
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,{'fold_results':records,'across_scenarios':summarize(records)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='command',required=True)
    build=subs.add_parser('prepare')
    build.add_argument('--output',type=Path,required=True)
    build.add_argument('--event-map',type=Path)
    build.add_argument('--limit',type=int)
    agg=subs.add_parser('summarize')
    agg.add_argument('runs',type=Path,nargs='+')
    agg.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='prepare':
        if a.limit is not None and a.limit<1:
            p.error('--limit debe ser positivo')
        prepare(a.output.resolve(),json.loads(a.event_map.read_text()) if a.event_map else None,a.limit)
    else:
        report(a.runs,a.output)


if __name__=='__main__':
    main()

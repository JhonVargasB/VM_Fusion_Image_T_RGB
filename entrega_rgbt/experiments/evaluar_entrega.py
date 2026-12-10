"""Evalúa un checkpoint RGB-T sobre una partición preparada de la entrega."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader

from datos import build_dataset
from experiments.train_transfer import device_for
from src.evaluate import CLASS_METRICS
from src.thermal_profile_trainer import ThermalValidator
from src.thermal_profiles import ThermalProfile
from src.transfer_data import digest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--weights',type=Path,default=Path('modelos/m6_final.pt'))
    ap.add_argument('--split',choices=('train','val','test'),default='test')
    ap.add_argument('--scope',required=True,help='Describe la relación entre los datos y el checkpoint')
    ap.add_argument('--device',default='0')
    args=ap.parse_args()
    device_for(args.device)
    ds=build_dataset(args.data,args.split,640,4,False)
    args.output.mkdir(parents=True)
    with TemporaryDirectory() as directory:
        config=yaml.safe_load(args.data.read_text())
        # Ultralytics requiere estas claves aun si solo se ejecuta el test.
        config.setdefault('train',config[args.split])
        config.setdefault('val',config[args.split])
        adapter=Path(directory)/'evaluation.yaml'
        adapter.write_text(yaml.safe_dump(config))
        cfg=get_cfg(overrides={'data':str(adapter),'split':args.split,'imgsz':640,'batch':4,
                               'device':args.device,'workers':0,'plots':False,'conf':.001,'iou':.7})
        val=ThermalValidator(ThermalProfile('a0'),args=cfg,
                             dataloader=build_dataloader(ds,4,0,shuffle=False),save_dir=args.output)
        val(model=args.weights)
    if val.seen!=len(ds):
        raise RuntimeError('La evaluación no consumió todos los pares')
    val.save_transfer_analysis(args.output)
    classes={val.names[int(cid)]:dict(zip(CLASS_METRICS,map(float,val.metrics.class_result(i))))
             for i,cid in enumerate(val.metrics.ap_class_index)}
    result={'scope':args.scope,'split':args.split,'pairs':val.seen,'checkpoint_sha256':digest(args.weights),
            'classes':classes,'latency_ms':val.speed}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

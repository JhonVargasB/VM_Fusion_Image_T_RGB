"""Entrenador de sondas y ensayos controlados, separado de los entrenadores históricos."""

from copy import copy,deepcopy
from pathlib import Path

import torch
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.nn.tasks import load_checkpoint

from datos import FusionTrainer
from src.baseline import SmokeStepComplete
from src.experimental_augment import Augment,ExperimentalDataset
from src.experimental_sampling import BudgetSampler,distribution,sampler_records
from src.models.mid_fusion import build_mid_fusion
from src.models.mid_fusion_small import SCALES,build_small,verify_graph
from src.partial_detection import PartialDetectionLoss
from src.transfer_metrics import TransferValidator
from src.transfer_trainer import TransferTrainer,atomic_checkpoint,write_json
from src.transfer_weights import transfer_yolo11n


class ExperimentalValidator(TransferValidator):
    classes_by_size = True


class ExperimentalTrainer(TransferTrainer):
    def __init__(self,*,metadata,diagnostic_only=False,**kwargs):
        self.spec=metadata['experimental']
        self.partial=self.spec.get('partial',{})
        self.recorded=[]
        self.contributors=[]
        super().__init__(metadata=metadata,diagnostic_only=diagnostic_only or self.spec['model']=='rgb',**kwargs)
        self.add_callback('on_train_epoch_start',self.reset_distribution)
        self.add_callback('on_train_epoch_end',self.save_distribution)

    def get_model(self,cfg=None,weights=None,verbose=True):
        model=self.spec['model']
        if model in SCALES:
            return build_small(cfg,self.data['names'],weights,model,verbose)
        if model=='m5':
            return build_mid_fusion(cfg,self.data['names'],weights,verbose)
        return transfer_yolo11n(cfg,self.data['channels'],self.data['names'],weights,verbose)

    def build_dataset(self,img_path,mode='train',batch=None):
        cfg=Augment(**self.spec['aug']) if mode=='train' and self.data['channels']==4 else None
        args=copy(self.args)
        args.fliplr=0.  # Evitar flips adicionales a los declarados por perfil.
        return ExperimentalDataset(img_path=img_path,imgsz=args.imgsz,batch_size=batch or args.batch,
                                   augment=mode=='train',hyp=args,rect=False,stride=32,pad=0,
                                   task='detect',data=self.data,config=cfg)

    def get_dataloader(self,dataset_path,batch_size=16,rank=-1,mode='train'):
        if mode=='val':
            return super().get_dataloader(dataset_path,batch_size,rank,mode)
        if rank!=-1 or self.args.workers!=0:
            raise ValueError('El protocolo de presupuesto usa un proceso y workers=0')
        dataset=self.build_dataset(dataset_path,mode,batch_size)
        records=sampler_records(dataset)
        self.sample_attributes={Path(p).stem:r for p,r in zip(dataset.im_files,records,strict=True)}
        self.budget_sampler=BudgetSampler(records,self.spec['steps']*batch_size,self.args.seed,
                                          self.spec['sampling'],self.spec['sequence_cap'])
        return InfiniteDataLoader(dataset,batch_size=batch_size,num_workers=0,sampler=self.budget_sampler,
                                  collate_fn=dataset.collate_fn)

    def get_validator(self):
        if self.diagnostic_only:
            return super().get_validator()
        self.loss_names=('box_loss','cls_loss','dfl_loss')
        return ExperimentalValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)

    def reset_distribution(self,_trainer):
        self.recorded.clear()
        self.contributors.clear()
        self.budget_sampler.set_epoch(self.epoch)
        self.train_loader.reset()

    def save_distribution(self,_trainer):
        if len(self.recorded)!=self.spec['steps']*self.args.batch:
            raise RuntimeError('El número de ejemplos consumidos difiere del presupuesto')
        write_json(self.save_dir/f'sampling_epoch_{self.epoch+1:04}.json',self.sampling_report())

    def sampling_report(self):
        return {'draws':len(self.recorded),'unique_images':len(set(self.recorded)),
                'primary':distribution(self.sample_attributes[x] for x in self.recorded),
                'including_mosaic_and_copy_sources':distribution(self.sample_attributes[x] for x in self.contributors)}

    def check_setup(self,_trainer):
        for split,loader in (('train',self.train_loader),('val',self.test_loader)):
            if len(loader.dataset)!=self.manifest['counts'][split]['pairs']:
                raise ValueError(f'El cargador experimental perdió imágenes en {split}')
        if self.spec['model'] in SCALES:
            self.report['graph']=verify_graph(self.model,self.args.imgsz)
        if self.partial:
            self.model.criterion=PartialDetectionLoss(self.model,self.partial)
        self.model.train()
        self.report['transfer']=self.model.transfer_report
        self.report['strides']=self.model.model[-1].stride.tolist()
        self.report['dataset_inventory']=self.manifest
        if len(self.train_loader)!=self.spec['steps']:
            raise RuntimeError('Número inesperado de lotes')

    def preprocess_batch(self,batch):
        ids=[Path(p).stem for p in batch['im_file']]
        self.recorded.extend(ids)
        self.contributors.extend(sid for group in batch.get('mix_sources',[(x,) for x in ids]) for sid in group)
        if batch['img'].shape[1]!=self.data['channels'] or not torch.isfinite(batch['bboxes']).all():
            raise ValueError('Lote experimental incompatible')
        self.budget['samples']+=len(ids)
        return FusionTrainer.preprocess_batch(self,batch)

    def optimizer_step(self):
        if not self.first_step_verified:
            total_grad=sum(float(p.grad.detach().abs().sum()) for p in self.model.parameters() if p.grad is not None)
            if not torch.isfinite(self.loss) or not 0<total_grad<float('inf'):
                raise RuntimeError('Primer gradiente experimental inválido')
            layer=self.model.model[0]
            stems=(layer.rgb[0].conv.weight,layer.thermal[0].conv.weight) if hasattr(layer,'rgb') else (layer.conv.weight,)
            before=[p.detach().clone() for p in stems]
            FusionTrainer.optimizer_step(self)
            changes=[float((p.detach()-old).abs().max()) for p,old in zip(stems,before)]
            self.budget['updates']+=1
            if any(not torch.isfinite(stem).all() for stem in stems):
                raise RuntimeError('El optimizador produjo pesos no finitos')
            if not all(v>0 for v in changes):
                if self.smoke_only:
                    raise RuntimeError('El stem no se actualizó en la sonda')
                return  # Warmup puede fijar LR=0 al comienzo; comprobar el siguiente paso real.

            self.first_step_verified=True
            self.report.update(first_optimizer_step_verified=True,loss=float(self.loss.detach()),
                               first_stem_changes=changes,verified_at_step=self.budget['updates'],sampling=self.sampling_report())
            write_json(self.save_dir/'first_step.json',self.report)
            if self.smoke_only:
                raise SmokeStepComplete
        else:
            FusionTrainer.optimizer_step(self)
            self.budget['updates']+=1

    def validate(self):
        if self.diagnostic_only:
            # El preentrenamiento RGB transfiere last tras un presupuesto fijo.
            self.best_fitness=0.
            return {},0.
        return super().validate()

    def finish_smoke(self):
        model=deepcopy(self.model).float().cpu()
        model.criterion=None
        atomic_checkpoint(self.last,{'model':model,'train_args':vars(self.args)})
        restored,_=load_checkpoint(self.last,device=self.device)
        if restored.model[-1].stride.tolist()!=self.report['strides']:
            raise RuntimeError('El checkpoint no conserva las escalas')
        if not self.diagnostic_only:
            self.validator(model=self.last)
            if self.validator.seen!=self.manifest['counts']['val']['pairs']:
                raise RuntimeError('El validador no consumió toda la sonda')
        write_json(self.save_dir/'first_step.json',{**self.report,'checkpoint_roundtrip':True})

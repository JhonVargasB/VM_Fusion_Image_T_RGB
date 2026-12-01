"""Entrenador por etapas que conserva la carga y comprobaciones del baseline."""

from copy import copy, deepcopy
import csv
import json
import os
from time import perf_counter

import torch
from ultralytics.nn.tasks import load_checkpoint

from datos import FusionTrainer
from src.baseline import BaselineTrainer, SmokeStepComplete
from src.evaluate import save_validation_summary
from src.transfer_metrics import TransferValidator
from src.transfer_weights import transfer_yolo11n


def write_json(path, data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def atomic_checkpoint(path, state):
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(state,temp)
    os.replace(temp,path)


class TransferTrainer(BaselineTrainer):
    def __init__(self, *, diagnostic_only, **kwargs):
        self.diagnostic_only = diagnostic_only
        super().__init__(**kwargs)
        self.budget = {'samples':0,'updates':0,'epochs_completed':0,'elapsed_seconds':0.}
        self._started = None
        self._budget_base = 0.
        self._counters_before_epoch = None
        self.add_callback('on_train_epoch_start',self.remember_epoch_budget)

    def remember_epoch_budget(self, _trainer):
        self._counters_before_epoch = self.budget.copy()

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            # Debe cargar la etapa interrumpida, no su inicialización.
            self.args.pretrained = False

    def setup_model(self):
        checkpoint = super().setup_model()
        if self.resume:
            if checkpoint.get('transfer_key')!=self.report['transfer_key']:
                raise ValueError('El checkpoint no corresponde al protocolo de esta etapa')
            self.model.load_state_dict(checkpoint['transfer_live_state'],strict=True)
            self.budget = checkpoint['transfer_budget'].copy()
            self._budget_base = self.budget['elapsed_seconds']
            self.model.transfer_report = checkpoint['transfer_initialization']
            self.report['resume_epoch'] = int(checkpoint['epoch'])+1
            self.sync_epoch_history(checkpoint['train_results'])
        return checkpoint

    def sync_epoch_history(self, history):
        """Restaurar el CSV asociado al último guardado, incluso si la época siguiente quedó incompleta."""
        if not history or len(history['epoch'])!=self.budget['epochs_completed']:
            raise ValueError('El historial del checkpoint no coincide con la época guardada')
        temp=self.csv.with_suffix('.tmp')
        with temp.open('w',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n')
            writer.writerow(history)
            writer.writerows(zip(*history.values()))
        temp.replace(self.csv)

    def get_model(self, cfg=None, weights=None, verbose=True):
        return transfer_yolo11n(cfg,self.data['channels'],self.data['names'],weights,verbose)

    def get_validator(self):
        if self.diagnostic_only:
            return super().get_validator()
        self.loss_names = ('box_loss','cls_loss','dfl_loss')
        return TransferValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)

    def preprocess_batch(self, batch):
        if self.batch_size!=self.report['configuration']['settings']['batch']:
            raise RuntimeError('El entrenador cambió el batch del protocolo')
        result = super().preprocess_batch(batch)
        self.budget['samples'] += result['img'].shape[0]
        return result

    def optimizer_step(self):
        try:
            super().optimizer_step()
        except SmokeStepComplete:
            self.budget['updates'] += 1
            raise
        self.budget['updates'] += 1

    def _handle_nan_recovery(self, epoch):
        recovered = super()._handle_nan_recovery(epoch)
        if recovered:
            current = self._counters_before_epoch
            for k in ('updates','samples'):
                self.budget[k]=current[k]
        return recovered

    def elapsed(self):
        return round(self._budget_base+perf_counter()-self._started,3)

    def save_metrics(self, metrics):
        # El CSV nativo usa el inicio de la sesión actual. Acumular también la sesión anterior.
        self.train_time_start -= self._budget_base
        try:
            super().save_metrics(metrics)
        finally:
            self.train_time_start += self._budget_base

    def save_model(self):
        # EMA para transferencia/evaluación, parámetros vivos y optimizador FP32 para reanudar.
        ema = deepcopy(self.ema.ema).float().cpu()
        if not all(torch.isfinite(v).all() for v in ema.state_dict().values()):
            return False
        self.budget.update(epochs_completed=self.epoch+1, elapsed_seconds=self.elapsed())
        state = {
            'epoch':self.epoch,'model':None,'ema':ema,'updates':self.ema.updates,
            'optimizer':self.optimizer.state_dict(),'scaler':self.scaler.state_dict(),
            'best_fitness':self.best_fitness,'train_args':vars(self.args),
            'train_metrics':{**self.metrics,'fitness':self.fitness},'train_results':self.read_results_csv(),
            'transfer_live_state':{k:v.detach().cpu() for k,v in self.model.state_dict().items()},
            'transfer_key':self.report['transfer_key'],'transfer_budget':self.budget.copy(),
            'transfer_initialization':self.model.transfer_report,
        }
        atomic_checkpoint(self.last,state)
        if self.fitness==self.best_fitness or not self.best.exists():
            atomic_checkpoint(self.best,state)
        write_json(self.save_dir/'budget.json',self.budget)
        return True

    def final_eval(self):
        if not self.last.is_file():
            raise RuntimeError('La etapa no produjo un checkpoint')
        if not self.diagnostic_only:
            self.finish_validation()

    def finish_validation(self):
        self.validator.args.plots = self.args.plots
        self.validator.args.compile = False
        self.metrics = self.validator(model=self.best)
        self.metrics.pop('fitness',None)
        self.validator.save_transfer_analysis(self.save_dir)

    def train(self):
        self._started = perf_counter()
        if self.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        # Invocar el bucle nativo; el resumen de esta fase se escribe tras completar la etapa.
        try:
            FusionTrainer.train(self)
        except SmokeStepComplete:
            if not self.smoke_only:
                raise
            self.finish_smoke()
        if not self.first_step_verified:
            raise RuntimeError('La etapa no verificó su primer paso')
        self.budget['elapsed_seconds']=self.elapsed()
        self.budget['peak_gpu_allocated_bytes']=(torch.cuda.max_memory_allocated(self.device)
                                                if self.device.type=='cuda' else None)
        self.budget['nominal_epochs']=self.epochs
        write_json(self.save_dir/'budget.json',self.budget)
        if not self.smoke_only and not self.diagnostic_only:
            save_validation_summary(self,self.budget['elapsed_seconds'])

    def finish_smoke(self):
        # Guardar el modelo después del único paso para comprobar la transición real siguiente.
        updated = self.model.model[0].conv.weight.detach().cpu().clone()
        atomic_checkpoint(self.last,{'model':deepcopy(self.model).float().cpu(),'train_args':vars(self.args)})
        restored,_ = load_checkpoint(self.last,device=self.device)
        torch.testing.assert_close(restored.model[0].conv.weight.cpu(),updated,rtol=0,atol=0)
        self.validator.args.plots = False
        self.validator(model=self.last)
        if self.validator.seen != self.manifest['counts']['val']['pairs']:
            raise RuntimeError('El validador no consumió la sonda prevista')
        report = dict(self.report, checkpoint_roundtrip=True, validator_images=self.validator.seen,
                      smoke_seconds=self.elapsed())
        write_json(self.save_dir/'first_step.json',report)

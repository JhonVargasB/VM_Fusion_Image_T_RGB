"""M7 con PPAS en la fusión P2 y CPCA en P3."""

from experiments.train_mid_fusion_cpca import MODEL, main
from src.mid_fusion_ppas_trainer import MidFusionPPASTrainer
from src.models.mid_fusion_ppas import PATCH_SIZES, SPLICING
from src.train import PROJECT_DIR


if __name__ == '__main__':
    main(description=__doc__, runs=PROJECT_DIR/'runs/m7_mf_cpca_ppas',
         model={**MODEL, 'splicing': SPLICING, 'patch_sizes': list(PATCH_SIZES)},
         trainer_type=MidFusionPPASTrainer,
         extra_paths=('experiments/train_mid_fusion_ppas.py', 'src/mid_fusion_ppas_trainer.py',
                      'src/models/mid_fusion_ppas.py'))

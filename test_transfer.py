"""Regresiones de la partición y de los contratos de transferencia."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from datos import NAMES, split_by_video
from src.models.yolo11n import new_yolo11n
from src.transfer_data import assert_development, derived_boxes
from src.transfer_weights import transfer_yolo11n


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(),4))

    def test_new_development_split_keeps_holdout_out(self):
        videos={'train':[2,3,4,5,8,10],'val':[1]}
        rows=[{'video_id':x} for x in range(1,11) if x not in (6,7,9)]
        assigned=split_by_video(rows,videos,splits=('train','val'))
        self.assertEqual({r['video_id'] for r in assigned if r['split']=='val'},{1})
        with self.assertRaises(ValueError):
            split_by_video(rows,dict(videos,train=videos['train']+[9]),splits=('train','val'))
        with self.assertRaises(ValueError):
            assert_development({'id':{'video_id':9,'rgb':'sample.jpg'}})
        with self.assertRaises(ValueError):
            assert_development({'id':{'rgb':'/dataset/holdout_video9/rgb/abc.jpg'}})

    def test_clip_and_remap_do_not_change_the_source(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'sample.txt'
            original='0 1 0.5 0.2 0.2\n1 0.4 0.4 0 0.2\n'
            path.write_text(original)
            rows, corrections=derived_boxes(path,{0:1,1:0})
            self.assertEqual(path.read_text(),original)
            self.assertEqual([r['reason'] for r in corrections],['clipped','zero_area'])
            self.assertEqual(rows[0][0],'1 0.950000000 0.500000000 0.100000000 0.200000000')

    def test_transfer_copies_semantic_rows_and_preserves_thermal(self):
        source=new_yolo11n('yolo11n.yaml',3,2,verbose=False)
        source.names={0:'fire',1:'smoke'}
        names={0:'smoke',1:'fire'}
        with torch.no_grad():
            for branch in source.model[-1].cv3:
                branch[-1].bias.copy_(torch.tensor((1.,2.)))
        rgb=transfer_yolo11n('yolo11n.yaml',3,names,source,verbose=False)
        rgbt=transfer_yolo11n('yolo11n.yaml',4,names,source,verbose=False)
        for model in (rgb,rgbt):
            torch.testing.assert_close(model.model[-1].cv3[0][-1].bias,torch.tensor((2.,1.)))
            torch.testing.assert_close(model.model[-1].cv2[0][-1].weight,source.model[-1].cv2[0][-1].weight)
        expected=source.model[0].conv.weight
        torch.testing.assert_close(rgb.model[0].conv.weight,expected)
        torch.testing.assert_close(rgbt.model[0].conv.weight[:,:3],expected)
        torch.testing.assert_close(rgbt.model[0].conv.weight[:,3],expected.mean(dim=1))
        with torch.no_grad():
            rgbt.model[0].conv.weight[:,3].add_(3)
        final=transfer_yolo11n('yolo11n.yaml',4,NAMES,rgbt,verbose=False)
        self.assertTrue(final.transfer_report['learned_thermal_preserved'])
        torch.testing.assert_close(final.model[0].conv.weight,rgbt.model[0].conv.weight,rtol=0,atol=0)
        torch.testing.assert_close(final.model[-1].cv3[0][-1].bias[:2],torch.tensor((2.,1.)))

    def test_hotspot_id_is_not_fire(self):
        source=new_yolo11n('yolo11n.yaml',4,1,verbose=False)
        source.names={0:'foco_caliente_candidato'}
        with torch.no_grad():
            source.model[-1].cv3[0][-1].bias.fill_(100.)
        final=transfer_yolo11n('yolo11n.yaml',4,NAMES,source,verbose=False)
        self.assertEqual(final.transfer_report['classifier_rows'],{})
        self.assertFalse(torch.any(final.model[-1].cv3[0][-1].bias==100.))
        self.assertTrue(all(reason=='sin_correspondencia_semantica'
                            for reason in final.transfer_report['reinitialized'].values()))


if __name__=='__main__':
    unittest.main()

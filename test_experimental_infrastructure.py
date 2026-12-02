"""Pruebas pequeñas de las nuevas entradas experimentales."""

from collections import Counter
import random
import unittest

import numpy as np
import torch

from experiments.experimental_audit import alarm_statistics,errors
from experiments.grouped_validation import folds,summarize
from experiments.multidomain import same_images
from src.experimental_augment import Augment,drop_modality,mosaic,paste,planes,warp_pair
from src.experimental_sampling import BudgetSampler
from src.partial_detection import known_negatives,masked_bce,validate_entry


class ExperimentalTests(unittest.TestCase):
    def setUp(self):
        self.image=np.zeros((64,64,4),dtype=np.uint8)
        self.image[14:24,10:20]=210
        self.boxes=np.float32([[10,14,20,24]])
        self.classes=np.float32([[1]])

    def test_transform_moves_four_planes_and_boxes_and_reverts_lost_targets(self):
        matrix=np.float32([[1,0,7],[0,1,8],[0,0,1]])
        image,boxes=warp_pair(self.image,self.boxes,matrix)
        np.testing.assert_array_equal(boxes,[[17,22,27,32]])
        np.testing.assert_array_equal(image[22:32,17:27],np.full((10,10,4),210))
        matrix[0,2]=60
        reverted,boxes=warp_pair(self.image,self.boxes,matrix)
        self.assertIs(reverted,self.image)
        np.testing.assert_array_equal(boxes,self.boxes)

    def test_photometry_preserves_the_other_modality(self):
        random.seed(40)
        np.random.seed(40)
        thermal=planes(self.image,Augment(thermal=1))
        rgb=planes(self.image,Augment(rgb=1))
        np.testing.assert_array_equal(thermal[:,:,:3],self.image[:,:,:3])
        np.testing.assert_array_equal(rgb[:,:,3],self.image[:,:,3])
        self.assertFalse(np.array_equal(thermal[:,:,3],self.image[:,:,3]))
        self.assertFalse(np.array_equal(rgb[:,:,:3],self.image[:,:,:3]))

    def test_mix_geometry_and_labels(self):
        image,boxes,labels=mosaic([(self.image,self.boxes,self.classes)]*4)
        np.testing.assert_array_equal(boxes,[[5,7,10,12],[37,7,42,12],[5,39,10,44],[37,39,42,44]])
        self.assertEqual(len(labels),4)
        self.assertTrue(np.all(image[8,6]==210))
        random.seed(2)
        target=np.zeros_like(self.image)
        new,boxes,labels=paste((target,np.zeros((0,4)),np.zeros((0,1))),
                               (self.image,self.boxes,self.classes))
        x,y,x2,y2=boxes[0].astype(int)
        np.testing.assert_array_equal(new[y:y2,x:x2],self.image[14:24,10:20])
        np.testing.assert_array_equal(labels,self.classes)

    def test_dropout_preserves_verified_modality(self):
        self.assertIs(drop_modality(self.image,[]),self.image)
        for keep,remove,evidence in [(slice(0,3),3,'rgb'),(3,slice(0,3),'thermal')]:
            image=drop_modality(self.image,[evidence])
            np.testing.assert_array_equal(image[:,:,keep],self.image[:,:,keep])
            self.assertTrue(np.all(image[:,:,remove]==114))

    def test_sampler_epoch_reproducibility_and_sequence_cap(self):
        rows=[{'domain':'d','event':str(i%2),'sequence':str(i%2),'class':(1,),
               'size':('small',),'temporal':str(i//3)} for i in range(36)]
        sampler=BudgetSampler(rows,30,42,('domain','event','size','temporal'),.60)
        first=list(sampler)
        self.assertEqual(first,list(sampler))
        self.assertEqual(len(set(first)),len(first))
        self.assertLessEqual(max(Counter(rows[i]['sequence'] for i in first).values()),18)
        sampler.set_epoch(1)
        self.assertNotEqual(first,list(sampler))

    def test_partial_bce_only_suppresses_unknown_negatives(self):
        batch={'im_file':['one.jpg'],'cls':torch.tensor([[0]]),'batch_idx':torch.tensor([0]),
               'ori_shape':[(32,64)],'ratio_pad':[((1,1),(0,16))]}
        table={'one':{'states':['positive_only','absent','unknown'],
                      'ignore':[{'xyxy':[0.,0.,.5,.5],'classes':[1]}]}}
        allowed=known_negatives(batch,table,3,torch.tensor([[8.,20.],[44.,40.]]))
        self.assertEqual(allowed.tolist(),[[[False,False,False],[False,True,False]]])
        logits=torch.zeros(1,2,3,requires_grad=True)
        truth=torch.tensor([[[.8,0.,0.],[0.,0.,0.]]])
        raw=torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,reduction='none')
        masked_bce(raw,truth,allowed).sum().backward()
        self.assertEqual((logits.grad!=0).tolist(),[[[True,False,False],[False,True,False]]])
        with self.assertRaises(ValueError):
            validate_entry({'states':['absent']},1,{0})

    def test_folds_block_video_one_and_group_events(self):
        rows={str(v):{'video_id':v,'split':'val' if v==1 else 'train'} for v in [1,2,3,4,5,8,10]}
        groups=list(folds(rows,{'2':'burn','3':'burn'}))
        by_event=next(items for name,_,items in groups if name=='burn')
        self.assertNotIn('1',by_event)
        self.assertEqual({sid for sid,r in by_event.items() if r['split']=='val'},{'2','3'})
        scores=summarize([{'scenario':'x','metrics':{'fire':.1}},{'scenario':'y','metrics':{'fire':.5}}])
        self.assertEqual(scores['fire']['worst_scenario'],'x')
        self.assertAlmostEqual(scores['fire']['std_population'],.2)
        with self.assertRaisesRegex(ValueError,'IDs'):
            same_images({'x':{}},{'y':{}})

    def test_error_taxonomy_and_confirmed_negative_duration(self):
        tags,recovered=errors(np.array([[.8],[.9],[.7],[.3],[.0]]),[1],[1,1,2,1,1],[.9,.8,.7,.6,.5])
        self.assertEqual(tags,['correct','duplicate','classification','localization','background'])
        self.assertEqual(recovered,{0})
        frames=[{'clip':'shot','t':i,'dt':1,'predictions':[{'class':'fire','confidence':.9}],
                 'confirmed_absent':['fire'] if i!=2 else []} for i in range(4)]
        report=alarm_statistics(frames)['fire']
        self.assertEqual(report['confirmed_negative_frames'],3)
        self.assertEqual(report['episode_seconds'],[2,1])
        self.assertEqual(report['episodes_per_minute'],40)
        self.assertEqual(report['false_alarm_frames_per_100_frames'],100)


if __name__=='__main__':
    unittest.main()

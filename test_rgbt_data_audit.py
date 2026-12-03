"""Controles sintéticos del piloto. No leen los videos reservados."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scripts.audit_rgbt_data import authorized_offset, representative, topology
from src.rgbt_data_audit import candidates, compare_boxes, estimate, gate_registration


class DataAuditTests(unittest.TestCase):
    def test_independent_points_are_required_and_can_veto_registration(self):
        report={'matrix_ir_to_rgb':[[1,0,8],[0,1,-5]],'max_method_translation_disagreement_preview_px':1}
        points=[[[x+.08,y-.05],[x,y]] for x,y in ((.15,.15),(.75,.15),(.70,.75),(.2,.8))]
        self.assertEqual(gate_registration(report,False,points,(100,100)),(False,'sin_sincronia_verificada'))
        self.assertEqual(gate_registration(report,True,[],(100,100)),(False,'sin_puntos_independientes'))
        self.assertTrue(gate_registration(report,True,points,(100,100))[0])
        self.assertFalse(gate_registration(report,True,[[ir,ir] for _,ir in points],(100,100))[0])
        self.assertTrue(authorized_offset({'temporal':{'video2':{'reviewer':'fixture',
                 'independent_landmarks_seconds':[[1,1],[4,4],[8,8.01]]}}},'video2'))

    def test_spatial_search_improves_synthetic_translation(self):
        rng=np.random.default_rng(3)
        fixed=rng.integers(20,230,(120,160),dtype=np.uint8)
        fixed=cv2.GaussianBlur(fixed,(3,3),0)
        moving=cv2.warpAffine(255-fixed,np.float32([[1,0,5],[0,1,4]]),(160,120))
        report=estimate(fixed,moving)
        self.assertGreater(report['after']['mutual_information'],report['before']['mutual_information'])
        self.assertAlmostEqual(report['translation_full_px'][0],-5,delta=3)
        self.assertAlmostEqual(report['translation_full_px'][1],-4,delta=3)

    def test_ignite_candidates_stay_indeterminate_and_find_geometry(self):
        plane=np.full((64,80),70,np.uint8)
        raw=np.full_like(plane,7500,dtype=np.uint16)
        raw[10:13,20:24]=9500
        raw[11,20]=10000
        proposals=candidates(plane,'ignite',raw)
        self.assertEqual(len(proposals),1)
        self.assertEqual(proposals[0]['pixels'],12)
        self.assertEqual(proposals[0]['decision'],'indeterminate')
        self.assertEqual(proposals[0]['max_c'],126.85)
        metrics=compare_boxes(proposals,[],[])
        self.assertEqual(metrics['possible_uncovered_thermal_regions'],1)

    def test_blocked_temporal_sampling_and_split_merge_hypotheses(self):
        rows=[{'frame':i,'rank':i%3} for i in range(40)]
        selected=representative(rows,20)
        self.assertEqual(len(selected),20)
        self.assertLess(selected[0]['frame'],2)
        def box(a,b): return {'class':'fire','xyxy':[a,0,b,1]}
        self.assertEqual(topology([box(0,1)],[box(0,.5),box(.5,1)])['possible_divisions'],1)
        self.assertEqual(topology([box(0,.5),box(.5,1)],[box(0,1)])['possible_unions'],1)


if __name__=='__main__':
    unittest.main()

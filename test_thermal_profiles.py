import unittest
from collections import Counter

import torch
from torch import nn

from src.models.mid_fusion import P2Fusion
from src.models.mid_fusion_spatial_gate import SpatialP2Fusion
from src.thermal_profile_trainer import operating_points, verify_profile
from src.thermal_profiles import EPSILON, WINDOWS, ThermalProfile, local_contrast, process_batch, process_channel


class ThermalProfileTests(unittest.TestCase):
    def test_local_moments_match_direct_window(self):
        x = torch.arange(15*15, dtype=torch.float32).reshape(1,1,15,15)/225
        values = local_contrast(x,15)
        expected = (x[0,0,7,7] - x.mean())/(x.std(unbiased=False)+EPSILON)
        torch.testing.assert_close(values[0,0,7,7], expected,atol=1e-5,rtol=0)
        torch.testing.assert_close(local_contrast(torch.full_like(x,.5),15),torch.zeros_like(x))

    def test_a4_is_polarity_invariant_and_a3_preserves_sign(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.rand(2,1,17,19)
        for window in WINDOWS:
            z = process_channel(x,ThermalProfile('a3',window))
            inverted = process_channel(1-x,ThermalProfile('a3',window))
            torch.testing.assert_close(inverted,1-z,atol=1e-4,rtol=0)
            a4 = ThermalProfile('a4',window)
            torch.testing.assert_close(process_channel(1-x,a4),process_channel(x,a4),atol=1e-4,rtol=0)

    def test_profile_touches_only_valid_thermal_pixels(self):
        x = torch.linspace(0,1,2*4*16*20).reshape(2,4,16,20)
        labels = torch.tensor([[1.]])
        batch = {'img':x,'cls':labels,'ori_shape':[(12,20),(8,16)],
                 'ratio_pad':[((1.,1.),(0,2)),((1.,1.),(2,4))]}
        self.assertIs(process_batch(batch,ThermalProfile('a0')),batch)
        self.assertIs(process_batch(batch,ThermalProfile('a1')),batch)
        for profile, training in [(ThermalProfile('a1'),True),(ThermalProfile('a3',15),False),
                                  (ThermalProfile('a4',15),False)]:
            actual = process_batch(batch,profile,training=training)
            self.assertGreater(verify_profile(batch,actual)['thermal_max_change'],0)
            self.assertIs(actual['cls'],labels)
            self.assertEqual(actual['img'].dtype,x.dtype)
            self.assertGreaterEqual(actual['img'].amin().item(),0)
            self.assertLessEqual(actual['img'].amax().item(),1)

    def test_unconfirmed_polarity_is_only_a_stress_test(self):
        with self.assertRaises(ValueError):
            ThermalProfile('a2')
        x = torch.tensor([[[[.3,.7]]]])
        torch.testing.assert_close(process_channel(x,ThermalProfile('a0'),perturbation='invert'),1-x)

    def test_operating_points_respect_ties_and_false_alarms(self):
        events = [(.9,'small'),(.8,'fp'),(.8,'medium'),(.6,'small'),(.5,'fp')]
        result = operating_points(events, Counter(small=2,medium=2), 100, min_precision=.7, fp_budget=0)
        self.assertEqual(result['best_at_precision']['recall'],.75)
        self.assertEqual(result['best_at_precision']['precision'],.75)
        self.assertEqual(result['best_within_fp_budget']['confidence'],.9)
        self.assertEqual(result['best_within_fp_budget']['small_recall'],.5)

    def test_spatial_gate_matches_original_before_learning(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            original = P2Fusion(nn.Conv2d(3,32,1),nn.Conv2d(1,32,1),32)
            adaptive = SpatialP2Fusion(original)
            x = torch.rand(2,4,12,12)
        torch.testing.assert_close(adaptive(x),original(x),rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in adaptive.gate.parameters()),65)
        adaptive(x).sum().backward()
        self.assertGreater(adaptive.gate.weight.grad.norm().item(),0.)


if __name__ == '__main__':
    unittest.main()

"""Comprobar la trazabilidad y las reglas de comparación de la matriz térmica."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments import thermal_matrix as matrix


class ThermalMatrixTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def make_run(self, treatment, fusion='concat', ap=.2, updates=44190, complete=True):
        folder = self.root/f'{treatment}-{fusion}'
        checkpoint = folder/'weights/best.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'fixture only')
        profile, window = matrix.PROFILES[treatment]
        stage = {
            'stage': 'train', 'checkpoint_selection': 'video1_fire_ap50_95',
            'configuration': {'model': {'model': 'yolo11n', 'channels': 4, 'fusion': fusion,
                                         'classes': ['smoke', 'fire', 'person']},
                              'settings': {'epochs': 10, 'imgsz': 640}, 'augmentation': 'baseline'},
            'thermal': {'profile': profile, 'window': window, 'epsilon': .02},
            'dataset_fingerprint': 'dataset', 'source_sha256': 'weights',
            'device': 'cuda:0', 'gpu': 'test', 'software': {'python': 'test'},
            'transfer_key': folder.name,
        }
        scores = dict(zip(matrix.METRICS, (.5, .3, ap, ap/2)))
        summary = {
            'checkpoint': 'weights/best.pt', 'videos': [1], 'images': 1623, 'split': 'val',
            'dataset_fingerprint': 'dataset', 'epochs_completed': 10,
            'classes': [{'class_name': name, **scores} for name in ('fire', 'smoke', 'person')],
        }
        self.size = {'iou': .5, 'confidence': .25, 'size_thresholds_relative_to_source': [.001, .01],
                     'errors': {'fire_fp': 162}, 'fire': {'small': {'recall': .1}}}
        self.points = {'frames': 1623, 'iou': .5, 'min_precision': .7, 'max_fire_fp_budget': 128,
                       'targets': {'small': 10},
                       'best_at_precision': None, 'best_within_fp_budget': {'recall': .2}}
        self.write(folder/'stage.json', stage)
        self.write(folder/'validation_summary.json', summary)
        self.write(folder/'fire_by_size.json', self.size)
        self.write(folder/'fire_operating_points.json', self.points)
        if complete:
            self.write(folder/'complete.json', {'transfer_key': folder.name, 'budget': {
                'epochs_completed': 10, 'samples': 88370, 'updates': updates}})
        return folder

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_compare_and_preserve_previous_results(self):
        runs = [self.make_run('a0'), self.make_run('a1')]
        output = self.root/'comparison'
        matrix.compare(runs, output)
        with (output/'metrics.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['profile'] for row in rows], ['a0', 'a1'])
        self.assertAlmostEqual(float(rows[0]['fire_fp_per_100_at_fixed_conf']), 16200/1623)
        self.assertEqual(rows[0]['fire_recall_at_min_precision'], '')
        self.assertEqual(matrix.read_json(output/'protocol.json')['missing_robustness'], list(map(str, runs)))
        with self.assertRaises(FileExistsError):
            matrix.compare(runs, output)

    def test_reject_partial_runs_and_different_update_budgets(self):
        base = self.make_run('a0')
        output = self.root/'rejected'
        with self.assertRaisesRegex(ValueError, 'Falta completar'):
            matrix.compare([base, self.make_run('a1', complete=False)], output)
        with self.assertRaisesRegex(ValueError, 'updates'):
            matrix.compare([base, self.make_run('a3-w63', updates=44000)], output)
        self.assertFalse(output.exists())

    def test_adaptive_effects_and_interaction(self):
        runs = [self.make_run('a0', ap=.2), self.make_run('a3-w63', ap=.25),
                self.make_run('a0', 'spatial', ap=.21), self.make_run('a3-w63', 'spatial', ap=.28)]
        output = self.root/'adaptive'
        matrix.compare(runs, output, adaptive='a3-w63')
        effect = matrix.read_json(output/'protocol.json')['adaptive_effects']['clean']['fire_ap50']
        self.assertAlmostEqual(effect['thermal_with_concat'], .05)
        self.assertAlmostEqual(effect['gate_with_a0'], .01)
        self.assertAlmostEqual(effect['gate_with_treatment'], .03)
        self.assertAlmostEqual(effect['interaction'], .02)

    def test_robustness_and_a1_latency_use_the_trained_checkpoint(self):
        run = self.make_run('a1')
        identity, _, summary = matrix.completed_run(run)
        sha = matrix.checkpoint_digest(run/'weights/best.pt')
        profile = {'name': 'a1', 'window': None}
        for condition in matrix.DISTORTIONS:
            folder = run/matrix.EVALUATION/condition
            folder.mkdir(parents=True)
            self.write(folder/'summary.json', {
                'checkpoint_sha256': sha, 'video': 1, 'pairs': 1623, 'perturbation': condition,
                'fusion': 'concat', 'trained': profile, 'input': profile, 'frozen_profile_override': False,
                'classes': {row['class_name']: row for row in summary['classes']},
            })
            self.write(folder/'fire_by_size.json', self.size)
            self.write(folder/'fire_operating_points.json', self.points)
        folder = run/matrix.BENCHMARK
        folder.mkdir()
        self.write(folder/'efficiency.json', {
            'checkpoint_sha256': sha, 'video': 1, 'device': 'cuda:0', 'gpu': 'test',
            'imgsz': 640, 'batch': 1, 'fp32_fused': True, 'warmup': 20, 'repeats': 100,
            'nms_conf': .25, 'nms_iou': .7, 'flops_method': 'test', 'parameters': 2597321,
            'network_gflops': 6.74, 'results': [{'profile': {'name': 'a0', 'window': None},
                                                 'latency': {'total': {'median_ms': 13, 'p95_ms': 14}}}],
        })
        rows, _, cost = matrix.collect_metrics(run, identity, summary)
        self.assertEqual([row['condition'] for row in rows], ['clean', 'photometric', 'invert'])
        self.assertEqual(cost['total_median_ms'], 13)
        path = run/matrix.EVALUATION/'invert'/'summary.json'
        self.write(path, {**matrix.read_json(path), 'video': 9})
        with self.assertRaisesRegex(ValueError, 'Evaluación fuera del protocolo'):
            matrix.collect_metrics(run, identity, summary)

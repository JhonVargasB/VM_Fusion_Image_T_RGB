"""Pruebas pequeñas de geometría, canales y limpieza; sin leer el holdout."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
import yaml
from ultralytics.utils.instance import Instances

from datos import CHANNELS, NAMES, build_dataset, clean_label, random_split_by_video, split_by_video
from src.augment import ModerateRGBTAugment


class DataPreparationTests(unittest.TestCase):
    def test_moderate_augmentation_moves_modalities_and_boxes_together(self):
        image = np.full((32, 32, 4), 40, dtype=np.uint8)
        image[9:13, 9:13] = 180
        instances = Instances(np.array([[9, 9, 13, 13], [2, 0, 4, 1]], dtype=np.float32),
                              segments=np.empty((0, 0, 2)), bbox_format='xyxy', normalized=False)
        labels = {'img': image, 'instances': instances, 'cls': np.array([[1], [2]])}
        with patch('src.augment.random.uniform', side_effect=(1.0, 1 / 32, -1 / 32, 1.0, 10.0)):
            output = ModerateRGBTAugment(32)(labels)

        expected = np.full((32, 32, 4), 114, dtype=np.uint8)
        expected[:-1, 1:, :3] = image[1:, :-1, :3] + 10
        expected[:-1, 1:, 3] = image[1:, :-1, 3]
        np.testing.assert_array_equal(output['img'], expected)
        np.testing.assert_allclose(output['instances'].bboxes, [[10, 8, 14, 12]])
        np.testing.assert_array_equal(output['cls'], [[1]])

    def test_random_split_is_reproducible_and_stratified(self):
        rows = [{'sample_id': f'video{v}_frame_{i:05d}', 'video_id': v,
                 'rgb': f'{v}/{i}.jpg', 'ir': f'{v}/{i}_T.jpg'}
                for v, n in ((1, 23), (2, 34), (8, 16)) for i in range(n)]
        a, counts = random_split_by_video(rows, seed=42)
        b, _ = random_split_by_video(list(reversed(rows)), seed=42)
        c, _ = random_split_by_video(rows, seed=43)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(sum(r['split'] == 'val' for r in a), round(len(rows)*0.2))
        self.assertTrue(all(n['train'] > 0 and n['val'] > 0 for n in counts.values()))
        train = {r['sample_id'] for r in a if r['split'] == 'train'}
        val = {r['sample_id'] for r in a if r['split'] == 'val'}
        self.assertFalse(train & val)
        self.assertEqual(len(train | val), len(rows))
        self.assertTrue(all('split' not in row for row in rows))

    def test_reserved_video_cannot_enter_random_split(self):
        with self.assertRaises(ValueError):
            random_split_by_video([{'sample_id': 'video9_frame_0', 'video_id': 9}])

    def test_complete_video_split(self):
        rows = [{'video_id': video} for video in (1, 1, 2, 3)]
        config = {'train': [1], 'val': [2], 'test': [3]}
        result = split_by_video(rows, config)
        self.assertEqual([row['split'] for row in result], ['train', 'train', 'val', 'test'])
        for test_videos in ([1, 3], [3, 9], [8]):
            with self.subTest(test_videos=test_videos), self.assertRaises(ValueError):
                split_by_video(rows, dict(config, test=test_videos))

    def test_cleaning_preserves_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'labels.txt'
            original = '1 0.5 0.5 0 0.1\n2 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n'
            path.write_text(original)
            text, dropped, counts = clean_label(path)
            self.assertEqual(path.read_text(), original)
            self.assertEqual(len(text.splitlines()), 1)
            self.assertEqual([r['reason'] for r in dropped], ['zero_area', 'duplicate_annotation'])
            self.assertEqual(counts['person'], 1)

    def test_bad_coordinates_are_not_silently_repaired(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'labels.txt'
            path.write_text('0 1.5 0.5 0.1 0.1\n')
            with self.assertRaises(ValueError):
                clean_label(path)

    def test_modalities_and_letterbox(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'images/val').mkdir(parents=True)
            (root / 'labels/val').mkdir(parents=True)
            rgb_path = root / 'images/val/video1_frame_00000.jpg'
            ir_path = root / 'thermal.png'
            cv2.imwrite(str(rgb_path), np.full((24, 32, 3), (10, 80, 180), np.uint8))
            cv2.imwrite(str(ir_path), np.full((24, 32), 200, np.uint8))
            (root / 'labels/val/video1_frame_00000.txt').write_text('2 0.25 0.5 0.25 0.5\n')
            pairs = {'video1_frame_00000': {'rgb': str(rgb_path), 'ir': str(ir_path)}}
            index = root / 'pairs.json'
            index.write_text(json.dumps(pairs))
            outputs = {}
            for experiment, channels in CHANNELS.items():
                config = root / f'{experiment}.yaml'
                config.write_text(yaml.safe_dump({'path': str(root), 'val': 'images/val',
                    'names': NAMES, 'channels': channels, 'rgbt_pairs': str(index),
                    'experiment': experiment}))
                ds = build_dataset(config, split='val', imgsz=32, batch=1)
                sample = ds[0]
                self.assertEqual(tuple(sample['img'].shape), (channels, 32, 32))
                self.assertEqual(sample['img'].dtype, torch.uint8)
                # 24 -> 32: cuatro píxeles de padding arriba/abajo, sin estiramiento.
                torch.testing.assert_close(sample['bboxes'], torch.tensor([[0.25, 0.5, 0.25, 0.375]]))
                self.assertEqual(int(sample['img'][0, 0, 0]), 114)
                outputs[experiment] = sample['img']
            a, b, c, d = (outputs[k] for k in 'ABCD')
            self.assertTrue(torch.equal(a, c[:3]))
            self.assertTrue(torch.equal(a, d[:3]))
            self.assertTrue(torch.equal(b, c[3:4]))
            self.assertTrue(torch.equal(d[3:], b.repeat(3, 1, 1)))


if __name__ == '__main__':
    unittest.main()

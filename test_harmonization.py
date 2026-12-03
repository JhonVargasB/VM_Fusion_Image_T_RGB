"""Regresiones del piloto y de la exportación. Los datos de estas pruebas son sintéticos."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from scripts.review_harmonized import (
    audit_boundaries, auxiliary_rows, confirmed_boxes, load_review, measure_matches, partial_supervision,
    serialize_yolo, validate_entry, write_release,
)
from scripts.harmonize_datasets import dump
from scripts.serve_harmonization import radiometric_samples, resolve_media, training_png
from src.harmonization_sources import PROTOCOL
from src.transfer_data import json_digest


class HarmonizationTests(unittest.TestCase):
    def setUp(self):
        stage = TemporaryDirectory()
        self.addCleanup(stage.cleanup)
        self.root = Path(stage.name)
        self.sample = {'id':'dfire__fixture','dataset':'dfire','paths':{'thermal':None},
                       'orientation':1,'proposals':[], 'originals':{}}
        self.person = {'class':'person','kind':'visible','xyxy':[.1,.1,.3,.5],'sources':[]}
        self.review={'decision':'verified','annotation_complete':True,'reviewer':'fixture',
                     'reviewed_at':'2026-12-02T00:00:00Z','alignment':'na','boxes':[self.person],
                     'notes':'fixture'}

    def test_empty_negative_requires_exhaustive_review_and_known_registration(self):
        with self.assertRaisesRegex(ValueError,'incompleta'):
            validate_entry(self.sample,{**self.review,'annotation_complete':False,'boxes':[]},'edits')
        validate_entry(self.sample,{**self.review,'boxes':[]},'edits')
        with self.assertRaisesRegex(ValueError,'espacial'):
            validate_entry({**self.sample,'paths':{'thermal':'fixture.png'}},self.review,'edits')

    def test_thermal_proposal_and_duplicate_cannot_be_verified(self):
        with self.assertRaisesRegex(ValueError,'inválida'):
            validate_entry(self.sample,{**self.review,'boxes':[{**self.person,'class':'hot_region'}]},'edits')
        with self.assertRaisesRegex(ValueError,'Duplicado'):
            validate_entry(self.sample,{**self.review,'boxes':[self.person,self.person]},'edits')

    def test_manual_match_counts_omissions_and_duplicate_predictions(self):
        pos={**self.person,'xyxy':[.15,.15,.25,.45]}
        wrong={**self.person,'class':'fire'}
        scores=measure_matches([self.person,self.person,wrong],[self.person,pos])
        self.assertEqual(scores['person']['matched'],1)
        self.assertEqual(scores['person']['extra'],1)
        self.assertEqual(scores['person']['missed'],1)
        self.assertEqual(scores['fire']['extra'],1)

    def test_reviews_bound_to_manifest(self):
        p=self.root/'pilot.json'
        data={'protocol':PROTOCOL,'items':[self.sample]}
        dump(p,{**data,'fingerprint':json_digest(data)})
        r=self.root/'review.json'
        dump(r,{'protocol':PROTOCOL,'pilot_fingerprint':'wrong','edits':{},'reference':{}})
        with self.assertRaisesRegex(ValueError,'corresponde'):
            load_review(p,r)

    def test_viewer_channel_matches_loader_for_color_encoded_thermal(self):
        path = self.root/'thermal.jpg'
        cv2.imwrite(str(path), np.array([[[0, 40, 250], [200, 80, 20]]], dtype=np.uint8))
        original = path.read_bytes()
        image = training_png({'width':2, 'height':1, 'paths':{'thermal':str(path)}})
        actual = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(actual, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
        self.assertEqual(path.read_bytes(), original)

    def test_viewer_can_restore_relocated_media_without_changing_manifest(self):
        previous=self.root/'old'
        current=self.root/'new'
        image=current/'rgb'/'fixture.jpg'
        image.parent.mkdir(parents=True)
        image.write_bytes(b'fixture')
        item={'paths':{'rgb':str(previous/'rgb'/'fixture.jpg')},'viewer':{'rgb':'media/old.jpg'}}
        with patch('scripts.serve_harmonization.OLD_ROOT',previous):
            self.assertEqual(resolve_media(item,self.root,'rgb',current),image)
            with self.assertRaises(FileNotFoundError):
                resolve_media(item,self.root,'rgb')
        self.assertEqual(item['paths']['rgb'],str(previous/'rgb'/'fixture.jpg'))

    def test_viewer_radiometry_preserves_full_pixel_values_and_validates_grid(self):
        path = self.root/'thermal.tiff'
        plane = np.array([[7000, 9000], [12000, 16000]], dtype=np.uint16)
        Image.fromarray(plane).save(path)
        item = {'dataset':'ignite','width':2,'height':2,'paths':{'tiff':str(path)}}
        original = path.read_bytes()
        self.assertEqual(radiometric_samples(item), plane.astype('<u2').tobytes())
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(ValueError):
            radiometric_samples({**item, 'height':1})
        with self.assertRaises(FileNotFoundError):
            radiometric_samples({**item, 'dataset':'flame2_dt'})

    def test_fire_evidence_and_partial_export_keep_three_original_classes(self):
        item = {**self.sample,'dataset':'ignite','paths':{'thermal':'fixture.png'}}
        fire = {'class':'fire','kind':'active_embers','xyxy':[.1,.2,.3,.4],'sources':[],'thermal_ids':['T8000-0']}
        unsure = {'class':'fire','kind':'indeterminate','xyxy':[.4,.5,.6,.7],'sources':[]}
        review = {**self.review,'decision':'partial','annotation_complete':False,'alignment':'ok',
                  'boxes':[fire,unsure], 'thermal_reviews':{'T8000-0':{'decision':'accepted','xyxy':fire['xyxy']}},
                  'supervision':{'states':['absent','positive_only','unknown']}}
        validate_entry(item, review, 'edits')
        self.assertEqual(partial_supervision(review),{'states':['absent','positive_only','unknown'],
                                                      'ignore':[{'xyxy':unsure['xyxy'],'classes':[1]}]})
        self.assertEqual([s.split()[0] for s in serialize_yolo(confirmed_boxes(review)).splitlines()],['1'])
        with self.assertRaises(ValueError):
            validate_entry(item,{**review,'decision':'verified','annotation_complete':True},'edits')
        old = {**review,'decision':'verified','annotation_complete':True,
               'boxes':[{**fire,'kind':'confirmed_thermal_fire','thermal_ids':[]}]}
        del old['supervision'], old['thermal_reviews']
        validate_entry(item,old,'edits')

    def test_duplicate_in_validation_blocks_same_rgb_and_flags_close_auxiliary(self):
        val=self.root/'val.png'
        val.write_bytes(b'validation fixture')
        other=self.root/'other.png'
        other.write_bytes(b'training fixture')
        make=lambda image,dataset,split: dict(rgb=image,dataset=dataset,split=split,id=f'{dataset}:{split}',
                                             group=f'{dataset}:{split}',hashes={},phash='0000000000000001')
        valid=make(val,'rgbt3m','val')
        with patch('scripts.review_harmonized.phash',return_value=0):
            result=audit_boundaries([valid,make(other,'flame2_dt','train')],[])
            self.assertEqual(result[0]['reason'],'near_duplicate_val_under_review')
            with self.assertRaisesRegex(ValueError,'entre conjuntos'):
                audit_boundaries([valid,make(val,'flame2_dt','train')],[])

    def test_compatible_original_excludes_a_missing_person_of_existing_class(self):
        raw = {'id':'rgb:1','class':'person','xywh':[.2,.3,.2,.4]}
        prop = {'id':'person:1','class':'person','sources':[]}
        item = {**self.sample,'primary_ids':[raw['id']],'originals':{'rgb':[raw]},
                'proposals':[prop],'hashes':{}}
        decision = {**self.review,'original_compatible':True,
                    'boxes':[{**self.person,'sources':['person:1']}]}
        with self.assertRaisesRegex(ValueError,'Original insuficiente'):
            list(auxiliary_rows({item['id']:item},{'edits':{item['id']:decision}},'matched_reviewed'))

    def test_rgb_and_rgbt_release_contracts(self):
        rgb=self.root/'rgb.png'
        thermal=self.root/'thermal.png'
        cv2.imwrite(str(rgb),np.full((64,96,3),114,np.uint8))
        cv2.imwrite(str(thermal),np.full((64,96),87,np.uint8))
        protocol=self.root/'protocol.md'
        protocol.write_text('fixture',encoding='utf-8')
        row=dict(id='fixture',split='train',dataset='flame2_dt',sequence='x',event=None,
                 group='fixture',rgb=rgb,thermal=thermal,label_path=None,boxes=[self.person],hashes={})
        supervision={'states':['unknown','absent','positive_only'],'ignore':[]}
        with patch('scripts.review_harmonized.PROTOCOL_FILE',protocol):
            write_release(self.root/'rgbt',[row],4)
            write_release(self.root/'rgbonly',[{**row,'thermal':None,'dataset':'dfire'}],3)
            write_release(self.root/'partial',[{**row,'supervision':supervision}],4,include_partial=True)
        self.assertTrue((self.root/'rgbt/thermal/train/fixture.png').is_symlink())
        self.assertFalse((self.root/'rgbonly/thermal').exists())
        self.assertTrue((self.root/'rgbt/labels/train/fixture.txt').read_text().startswith('2 '))
        self.assertTrue((self.root/'partial/dataset_partial.yaml').is_file())
        self.assertFalse((self.root/'partial/dataset.yaml').exists())
        self.assertEqual(json.loads((self.root/'partial/partial_supervision.json').read_text()),
                         {'fixture':supervision})

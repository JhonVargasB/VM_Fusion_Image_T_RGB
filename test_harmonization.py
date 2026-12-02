"""Regresiones del piloto y de la exportación. Los datos de estas pruebas son sintéticos."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.review_harmonized import (
    audit_boundaries, auxiliary_rows, load_review, measure_matches, validate_entry, write_release,
)
from scripts.harmonize_datasets import dump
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
        with patch('scripts.review_harmonized.PROTOCOL_FILE',protocol):
            write_release(self.root/'rgbt',[row],4)
            write_release(self.root/'rgbonly',[{**row,'thermal':None,'dataset':'dfire'}],3)
        self.assertTrue((self.root/'rgbt/thermal/train/fixture.png').is_symlink())
        self.assertFalse((self.root/'rgbonly/thermal').exists())
        self.assertTrue((self.root/'rgbt/labels/train/fixture.txt').read_text().startswith('2 '))

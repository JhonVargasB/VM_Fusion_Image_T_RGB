"""Regresiones de seguimiento y separación de la aprobación manual."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scripts.harmonize_datasets import dump
from scripts.review_harmonized import load_review
from src.harmonization_automation import revise_fire
from src.harmonization_sources import PROTOCOL, iou
from src.harmonization_temporal import frame_compatible, tracks_for_interval
from src.transfer_data import json_digest


class AutomationTests(unittest.TestCase):
    def test_tracking_requires_independent_box_at_destination(self):
        image=np.zeros((360,480),dtype=np.uint8)
        rng=np.random.default_rng(555)
        for _ in range(100):
            x,y=map(int,rng.integers((10,10),(470,350)))
            cv2.rectangle(image,(x,y),(x+8,y+10),int(rng.integers(60,240)),-1)
        translated=cv2.warpAffine(image,np.float32([[1,0,5],[0,1,2]]),(480,360))
        self.assertTrue(frame_compatible(image,translated)[0])
        source={'id':'start','class':'smoke','xyxy':[.22,.21,.60,.61]}
        target={**source,'id':'end','xyxy':[v+d for v,d in zip(source['xyxy'],(5/480,2/360,5/480,2/360))]}
        a={'suggested':[source]}
        b={'suggested':[target]}
        tracks,errors,_=tracks_for_interval(a,b,[image,translated])
        self.assertEqual(errors,{})
        self.assertEqual(len(tracks),1)
        self.assertGreater(iou(tracks[0]['xyxy_by_frame'][-1],target['xyxy']),.95)
        tracks,errors,change=tracks_for_interval(a,{'suggested':[]},[image,translated])
        self.assertEqual(tracks,[])
        self.assertEqual(errors['no_corrob_at_destination'],1)
        self.assertEqual(change['possible_disappearances_or_lost_tracks'],1)

    def test_visual_cut_cannot_be_used_for_propagation(self):
        gray=np.random.default_rng(124).integers(0,256,(180,240),dtype=np.uint8)
        self.assertFalse(frame_compatible(gray,np.zeros_like(gray))[0])

    def test_fire_merge_needs_continuous_visible_component(self):
        img=np.zeros((100,100,3),dtype=np.uint8)
        flame=(0,120,235)
        img[32:55,18:40]=flame
        img[32:55,60:82]=flame
        base=[{'id':'a','class':'fire','xyxy':[.15,.28,.43,.57],'sources':['rgb:1']},
              {'id':'b','class':'fire','xyxy':[.57,.28,.85,.57],'sources':['rgb:2']}]
        det=[{'id':'r3e6:1','class':'fire','xyxy':[.1,.2,.9,.65],'confidence':.85}]
        self.assertFalse(any(p['kind']=='merge' for p in revise_fire(img,base,det)))
        img[43:47,32:67]=flame
        self.assertEqual([p['kind'] for p in revise_fire(img,base,det)],['merge'])

    def test_reviewing_a_track_preserves_unverified_frame_state(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            member={'item_id':'frame_a','proposal_id':'p1'}
            group={'id':'track1','class':'smoke','context_length':5,'members':[member]}
            data={'protocol':PROTOCOL,'items':[{'id':'frame_a'}],'groups':[group]}
            fingerprint=json_digest(data)
            pilot=root/'pilot.json'
            dump(pilot,{**data,'fingerprint':fingerprint})
            partial={'decision':'pending','boxes':[{'temporal_group':'track1','sources':['p1']}]}
            review={'protocol':PROTOCOL,'pilot_fingerprint':fingerprint,'edits':{'frame_a':partial},'reference':{}}
            invalid=root/'unconfirmed.json'
            dump(invalid,review)
            with self.assertRaisesRegex(ValueError,'Procedencia temporal'):
                load_review(pilot,invalid)
            review['group_reviews']={'track1':{'decision':'reviewed','reviewer':'fixture','reviewed_at':'fixture',
                                               'kind':'thin','checked_frames':5}}
            reviewed=root/'reviewed.json'
            dump(reviewed,review)
            _,parsed=load_review(pilot,reviewed)
            self.assertEqual(parsed['edits']['frame_a']['decision'],'pending')

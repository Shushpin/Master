from __future__ import annotations

import copy
import random
import tomllib
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.cnn_lstm.dataset import (
    frame_cache_fingerprint,
    photometric_augment_clip,
    resize_rgb_letterbox,
    rgb_clip_to_tensor,
    validate_spatial_resize,
)

ROOT=Path(__file__).resolve().parents[1]
AUG_CONFIG=tomllib.loads((ROOT/"experiments/cnn_lstm/config_augmentation.toml").read_text())
CONFIG=tomllib.loads((ROOT/"experiments/cnn_lstm/config_letterbox.toml").read_text())


class LetterboxPreprocessingTests(unittest.TestCase):
    def source_frame(self):
        return np.full((480,640,3),(210,50,20),dtype=np.uint8)

    def test_640_by_480_is_resized_to_112_by_84_and_center_padded(self):
        frame=self.source_frame()
        result=resize_rgb_letterbox(frame,112,112,(114,114,114))
        self.assertEqual(result.shape,(112,112,3))
        self.assertEqual(result.dtype,np.uint8)
        self.assertTrue(np.all(result[:14,:,:]==114))
        self.assertTrue(np.all(result[98:,:,:]==114))
        self.assertTrue(np.all(result[14:98,:,:]==np.array([210,50,20],dtype=np.uint8)))
        self.assertTrue(np.array_equal(frame,self.source_frame()))

    def test_output_dimensions_and_padding_are_valid_for_wide_and_tall_frames(self):
        wide=resize_rgb_letterbox(np.full((100,300,3),[20,40,200],dtype=np.uint8),112,112,[7,8,9])
        tall=resize_rgb_letterbox(np.full((300,100,3),[20,40,200],dtype=np.uint8),112,112,[7,8,9])
        self.assertEqual(wide.shape,(112,112,3))
        self.assertEqual(tall.shape,(112,112,3))
        self.assertTrue(np.all(wide[0,:,:]==[7,8,9]))
        self.assertTrue(np.all(tall[:,0,:]==[7,8,9]))
        self.assertTrue(np.all(wide[40,10,:]==[20,40,200]))
        self.assertTrue(np.all(tall[10,40,:]==[20,40,200]))

    def test_cache_fingerprint_isolated_from_stretch_cache(self):
        self.assertNotEqual(frame_cache_fingerprint(AUG_CONFIG),frame_cache_fingerprint(CONFIG))
        self.assertEqual(AUG_CONFIG["cache"]["algorithm_version"],"rgb_frames_v2")
        self.assertEqual(CONFIG["cache"]["algorithm_version"],"rgb_frames_letterbox_v1")
        self.assertEqual(validate_spatial_resize(CONFIG)["padding_rgb"],[114,114,114])

    def test_train_augmentation_follows_letterbox_and_is_seed_reproducible(self):
        rgb=resize_rgb_letterbox(self.source_frame(),112,112,[114,114,114])
        clip=np.repeat(rgb[None,...],12,axis=0)
        cfg=copy.deepcopy(CONFIG)
        random.seed(991)
        first=photometric_augment_clip(clip,cfg)
        random.seed(991)
        second=photometric_augment_clip(clip,cfg)
        self.assertTrue(np.array_equal(first,second))
        self.assertTrue(np.all(clip[:,:14,:,:]==114))
        tensor=rgb_clip_to_tensor(first,cfg,augment=False)
        self.assertEqual(tuple(tensor.shape),(12,3,112,112))
        self.assertEqual(tensor.dtype,torch.float32)
        self.assertTrue(torch.isfinite(tensor).all())

    def test_validation_uses_identical_letterbox_resize_without_augmentation(self):
        source=self.source_frame()
        letterboxed=resize_rgb_letterbox(source,112,112,[114,114,114])
        clip=np.repeat(letterboxed[None,...],12,axis=0)
        expected=rgb_clip_to_tensor(clip,CONFIG,augment=False)
        baseline=rgb_clip_to_tensor(clip,AUG_CONFIG,augment=False)
        torch.testing.assert_close(expected,baseline,rtol=0,atol=0)

    def test_invalid_letterbox_config_is_rejected(self):
        bad=copy.deepcopy(CONFIG)
        bad["preprocessing"]["padding_rgb"]=[0,300,0]
        with self.assertRaisesRegex(ValueError,"padding_rgb"):
            validate_spatial_resize(bad)


if __name__=="__main__":
    unittest.main()

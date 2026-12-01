from __future__ import annotations

import copy
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.cnn_lstm.common import seed_worker
from experiments.cnn_lstm.dataset import (
    photometric_augment_clip,
    rgb_clip_to_tensor,
    validate_photometric_augmentation,
)

ROOT=Path(__file__).resolve().parents[1]
BASE_CONFIG=__import__("tomllib").loads((ROOT/"experiments/cnn_lstm/config.toml").read_text())
FT_CONFIG=__import__("tomllib").loads((ROOT/"experiments/cnn_lstm/config_finetune.toml").read_text())
AUG_CONFIG=__import__("tomllib").loads((ROOT/"experiments/cnn_lstm/config_augmentation.toml").read_text())


class PhotometricAugmentationTests(unittest.TestCase):
    def make_clip(self):
        yy,xx=np.mgrid[0:112,0:112]
        frame=np.stack(((xx*2)%256,(yy*2)%256,((xx+yy)*3)%256),axis=-1).astype(np.uint8)
        return np.repeat(frame[None,...],12,axis=0)

    def test_one_shared_triplet_is_sampled_for_all_frames(self):
        clip=self.make_clip()
        original=clip.copy()
        with patch("experiments.cnn_lstm.dataset.random.uniform",side_effect=[1.05,0.95,1.10]) as draw:
            result=photometric_augment_clip(clip,AUG_CONFIG)
        self.assertEqual(draw.call_count,3)
        self.assertTrue(all(np.array_equal(result[0],result[i]) for i in range(1,12)))
        self.assertTrue(np.array_equal(clip,original))
        self.assertEqual(result.shape,clip.shape)

    def test_pixel_range_and_uint8_are_preserved(self):
        result=photometric_augment_clip(self.make_clip(),AUG_CONFIG)
        self.assertEqual(result.dtype,np.uint8)
        self.assertGreaterEqual(int(result.min()),0)
        self.assertLessEqual(int(result.max()),255)

    def test_validation_path_is_unchanged(self):
        clip=self.make_clip()
        baseline=rgb_clip_to_tensor(clip,FT_CONFIG,augment=False)
        val_with_aug_config=rgb_clip_to_tensor(clip,AUG_CONFIG,augment=False)
        torch.testing.assert_close(baseline,val_with_aug_config,rtol=0,atol=0)

    def test_old_configs_remain_unaugmented_even_if_train_path_requests_augmentation(self):
        clip=self.make_clip()
        with patch("experiments.cnn_lstm.dataset.random.uniform") as draw:
            baseline=rgb_clip_to_tensor(clip,BASE_CONFIG,augment=True)
        self.assertEqual(draw.call_count,0)
        expected=rgb_clip_to_tensor(clip,BASE_CONFIG,augment=False)
        torch.testing.assert_close(baseline,expected,rtol=0,atol=0)
        self.assertFalse(validate_photometric_augmentation(BASE_CONFIG)["enabled"])

    def test_config_requires_shared_clip_factors_and_bounded_strengths(self):
        bad=copy.deepcopy(AUG_CONFIG)
        bad["augmentation"]["shared_across_clip"]=False
        with self.assertRaisesRegex(ValueError,"share factors"):
            validate_photometric_augmentation(bad)
        bad=copy.deepcopy(AUG_CONFIG)
        bad["augmentation"]["brightness_delta"]=1.1
        with self.assertRaisesRegex(ValueError,"between 0 and 1"):
            validate_photometric_augmentation(bad)

    def test_worker_seed_reinitializes_python_and_numpy_rngs(self):
        with patch("torch.initial_seed",return_value=424242):
            seed_worker(0)
            first=(random.random(),float(np.random.random()))
            seed_worker(1)
            second=(random.random(),float(np.random.random()))
        self.assertEqual(first,second)


if __name__=="__main__":
    unittest.main()

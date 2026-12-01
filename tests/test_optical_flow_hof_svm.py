from __future__ import annotations

import copy
import logging
import sys
import tempfile
import unittest
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.optical_flow_hof_svm.experiment import (  # noqa: E402
    assert_no_split_leakage,
    load_config,
    load_saved_extraction_config,
    load_video_cache,
    save_video_cache,
    validate_evaluation_preflight,
    validate_runtime_fold_config,
)
from experiments.optical_flow_hof_svm.features import (  # noqa: E402
    calculate_farneback,
    cell_mean_magnitude,
    feature_fingerprint,
    hof_feature_length,
    hof_histogram,
    pool_temporal_hof,
    pool_temporal_motion_energy,
    temporal_hof_descriptor,
)
from experiments.optical_flow_hof_svm.video_stream import (  # noqa: E402
    VideoDecodeError,
    iter_handsh_frames,
)
from src.ipnhands import sample_frame_indices  # noqa: E402


CONFIG_PATH = ROOT / "experiments/optical_flow_hof_svm/config.toml"
TEMPORAL_BINS_CONFIG_PATH = ROOT / "experiments/optical_flow_hof_svm/config_hof_temporal_bins.toml"
MOTION_ENERGY_CONFIG_PATH = ROOT / "experiments/optical_flow_hof_svm/config_hof_motion_energy.toml"
LOGGER = logging.getLogger("hof-tests")
LOGGER.addHandler(logging.NullHandler())


class TemporalSamplingTests(unittest.TestCase):
    def test_one_based_inclusive_uniform_samples(self):
        self.assertEqual(sample_frame_indices(10, 20, 3), [10, 15, 20])
        self.assertEqual(sample_frame_indices(1, 1, 4), [1, 1, 1, 1])

    def test_cached_artifact_extraction_config_overrides_current_config(self):
        current = load_config(CONFIG_PATH)
        saved = copy.deepcopy(current)
        saved["farneback"]["winsize"] = 17
        saved["hof"]["direction_bins"] = 8
        artifact = {
            "extraction_config": {
                key: saved[key]
                for key in ("preprocessing", "temporal", "farneback", "hof", "cache")
            },
            "feature_fingerprint": feature_fingerprint(saved),
        }
        current["farneback"]["winsize"] = 31
        restored = load_saved_extraction_config(current, artifact)
        self.assertEqual(restored["farneback"]["winsize"], 17)
        self.assertEqual(restored["farneback"]["winsize"], saved["farneback"]["winsize"])


class OpticalFlowAndHofTests(unittest.TestCase):
    def test_zero_motion_has_zero_hof_and_fixed_dimension(self):
        flow = np.zeros((120, 160, 2), dtype=np.float32)
        descriptor = hof_histogram(flow, 8, 4, 4, "l1")
        self.assertEqual(descriptor.shape, (4 * 4 * 8,))
        self.assertTrue(np.isfinite(descriptor).all())
        self.assertEqual(float(descriptor.sum()), 0.0)

    def test_horizontal_motion_maps_to_rightward_bin(self):
        flow = np.zeros((120, 160, 2), dtype=np.float32)
        flow[..., 0] = 2.0
        descriptor = hof_histogram(flow, 8, 4, 4, "l1").reshape(4, 4, 8)
        self.assertTrue(np.all(descriptor[..., 0] > 0))
        self.assertTrue(np.all(descriptor[..., 4] == 0))

    def test_vertical_motion_uses_image_coordinate_direction(self):
        down = np.zeros((120, 160, 2), dtype=np.float32)
        down[..., 1] = 1.0
        down_hof = hof_histogram(down, 8, 4, 4, "l1").reshape(4, 4, 8)
        self.assertTrue(np.all(down_hof[..., 2] > 0))  # +y is down, 90 degrees

        up = np.zeros_like(down)
        up[..., 1] = -1.0
        up_hof = hof_histogram(up, 8, 4, 4, "l1").reshape(4, 4, 8)
        self.assertTrue(np.all(up_hof[..., 6] > 0))  # -y is up, 270 degrees

    def test_farneback_detects_synthetic_rightward_translation(self):
        previous = np.zeros((120, 160), dtype=np.uint8)
        current = np.zeros_like(previous)
        rng = np.random.default_rng(10)
        texture = rng.integers(0, 256, (60, 50), dtype=np.uint8)
        previous[30:90, 30:80] = texture
        current[30:90, 34:84] = texture
        config = load_config(CONFIG_PATH)
        flow = calculate_farneback(previous, current, config["farneback"])
        roi = flow[40:85, 40:75, 0]
        self.assertTrue(np.isfinite(flow).all())
        self.assertGreater(float(np.median(roi)), 0.25)

    def test_temporal_descriptor_has_configured_size_and_is_finite(self):
        config = load_config(CONFIG_PATH)
        config["temporal"]["sample_count"] = 3
        blank = np.zeros((120, 160), dtype=np.uint8)
        vector, elapsed = temporal_hof_descriptor([blank, blank.copy(), blank.copy()], config)
        self.assertEqual(vector.shape, (hof_feature_length(config),))
        self.assertTrue(np.isfinite(vector).all())
        self.assertEqual(float(vector.sum()), 0.0)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_legacy_pooled_mode_remains_256_and_matches_original_pooling(self):
        config = load_config(CONFIG_PATH)
        self.assertEqual(config["hof"]["temporal_mode"], "pooled")
        self.assertEqual(hof_feature_length(config), 256)
        sequence = np.arange(11 * 128, dtype=np.float32).reshape(11, 128)
        expected = np.concatenate((sequence.mean(axis=0), sequence.std(axis=0))).astype(np.float32)
        actual = pool_temporal_hof(sequence, config)
        np.testing.assert_array_equal(actual, expected)

    def test_temporal_bins_have_768_features_and_preserve_chronological_order(self):
        config = load_config(TEMPORAL_BINS_CONFIG_PATH)
        self.assertEqual(hof_feature_length(config), 768)
        sequence = np.repeat(np.arange(11, dtype=np.float32)[:, None], 128, axis=1)
        descriptor = pool_temporal_hof(sequence, config)
        self.assertEqual(descriptor.shape, (768,))
        self.assertTrue(np.isfinite(descriptor).all())

        # np.array_split(11, 3) yields ordered blocks of 4, 4, and 3 steps.
        blocks = descriptor.reshape(3, 2, 128)
        means = blocks[:, 0, 0]
        np.testing.assert_allclose(means, [1.5, 5.5, 9.0], rtol=0, atol=1e-7)
        self.assertTrue(np.all(np.diff(means) > 0))
        np.testing.assert_allclose(blocks[:, 1, 0], [np.std(np.arange(4)), np.std(np.arange(4, 8)), np.std(np.arange(8, 11))])

    def test_repeated_indices_for_short_segment_produce_nonempty_finite_bins(self):
        config = load_config(TEMPORAL_BINS_CONFIG_PATH)
        short_indices = sample_frame_indices(100, 101, config["temporal"]["sample_count"])
        self.assertLess(len(set(short_indices)), len(short_indices))
        repeated_frame = np.zeros((120, 160), dtype=np.uint8)
        descriptor, _ = temporal_hof_descriptor([repeated_frame.copy() for _ in short_indices], config)
        self.assertEqual(descriptor.shape, (768,))
        self.assertTrue(np.isfinite(descriptor).all())
        self.assertEqual(float(descriptor.sum()), 0.0)

    def test_temporal_bins_reject_sequence_that_cannot_fill_each_bin(self):
        config = load_config(TEMPORAL_BINS_CONFIG_PATH)
        sequence = np.zeros((2, 128), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "non-empty temporal bins"):
            pool_temporal_hof(sequence, config)

    def test_temporal_bin_count_changes_fingerprint_but_pooled_extensions_do_not(self):
        pooled = load_config(CONFIG_PATH)
        legacy = copy.deepcopy(pooled)
        legacy["hof"].pop("temporal_mode")
        legacy["hof"].pop("temporal_bins")
        self.assertEqual(feature_fingerprint(pooled), feature_fingerprint(legacy))

        binned = load_config(TEMPORAL_BINS_CONFIG_PATH)
        self.assertNotEqual(feature_fingerprint(pooled), feature_fingerprint(binned))
        changed_bins = copy.deepcopy(binned)
        changed_bins["hof"]["temporal_bins"] = 4
        self.assertNotEqual(feature_fingerprint(binned), feature_fingerprint(changed_bins))

    def test_motion_energy_extends_hof03_to_816_features_and_changes_fingerprint(self):
        base = load_config(TEMPORAL_BINS_CONFIG_PATH)
        energy = load_config(MOTION_ENERGY_CONFIG_PATH)
        self.assertEqual(hof_feature_length(base), 768)
        self.assertEqual(hof_feature_length(energy), 816)
        self.assertNotEqual(feature_fingerprint(base), feature_fingerprint(energy))

    def test_static_video_has_zero_motion_energy_and_finite_816_vector(self):
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        frame = np.zeros((120, 160), dtype=np.uint8)
        descriptor, _ = temporal_hof_descriptor([frame.copy() for _ in range(12)], config)
        self.assertEqual(descriptor.shape, (816,))
        self.assertTrue(np.isfinite(descriptor).all())
        np.testing.assert_array_equal(descriptor[768:], np.zeros(48, dtype=np.float32))

    def test_motion_energy_addition_preserves_hof03_prefix_exactly(self):
        base_config = load_config(TEMPORAL_BINS_CONFIG_PATH)
        energy_config = load_config(MOTION_ENERGY_CONFIG_PATH)
        rng = np.random.default_rng(23)
        texture = rng.integers(0, 256, (50, 60), dtype=np.uint8)
        frames = []
        for shift in range(12):
            frame = np.zeros((120, 160), dtype=np.uint8)
            frame[30:80, 20 + shift:80 + shift] = texture
            frames.append(frame)
        baseline, _ = temporal_hof_descriptor(frames, base_config)
        extended, _ = temporal_hof_descriptor(frames, energy_config)
        self.assertEqual(extended.shape, (816,))
        np.testing.assert_array_equal(extended[:768], baseline)

    def test_synthetic_flow_magnitude_is_added_as_log1p_cell_mean(self):
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        flow = np.zeros((120, 160, 2), dtype=np.float32)
        flow[..., 0] = 3.0
        flow[..., 1] = 4.0  # magnitude is 5 in every pixel/cell
        per_cell = cell_mean_magnitude(flow, 4, 4)
        np.testing.assert_allclose(per_cell, np.full(16, 5.0), rtol=0, atol=1e-6)
        sequence = np.repeat(per_cell[None, :], 11, axis=0)
        energy = pool_temporal_motion_energy(sequence, config)
        self.assertEqual(energy.shape, (48,))
        np.testing.assert_allclose(energy, np.full(48, np.log1p(5.0)), rtol=0, atol=1e-6)

    def test_motion_energy_rejects_nan_and_infinity(self):
        flow_nan = np.zeros((120, 160, 2), dtype=np.float32)
        flow_nan[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            cell_mean_magnitude(flow_nan, 4, 4)
        flow_inf = np.zeros((120, 160, 2), dtype=np.float32)
        flow_inf[0, 0, 1] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            cell_mean_magnitude(flow_inf, 4, 4)
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        bad_sequence = np.zeros((11, 16), dtype=np.float32)
        bad_sequence[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            pool_temporal_motion_energy(bad_sequence, config)

    def test_short_repeated_frame_segment_has_nonempty_816_feature_vector(self):
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        short_indices = sample_frame_indices(100, 101, config["temporal"]["sample_count"])
        self.assertLess(len(set(short_indices)), len(short_indices))
        frame = np.zeros((120, 160), dtype=np.uint8)
        descriptor, _ = temporal_hof_descriptor([frame.copy() for _ in short_indices], config)
        self.assertEqual(descriptor.shape, (816,))
        self.assertTrue(np.isfinite(descriptor).all())

    def test_motion_energy_config_preserves_hof03_base_feature_layout(self):
        base = load_config(TEMPORAL_BINS_CONFIG_PATH)
        energy = load_config(MOTION_ENERGY_CONFIG_PATH)
        base["hof"].pop("motion_energy_enabled", None)
        base["hof"].pop("motion_energy_transform", None)
        base["hof"].pop("motion_energy_interval_normalization", None)
        self.assertEqual(
            {key: energy[key] for key in ("preprocessing", "temporal", "farneback")},
            {key: base[key] for key in ("preprocessing", "temporal", "farneback")},
        )
        for key in ("direction_bins", "grid_x", "grid_y", "cell_normalization", "temporal_pooling", "temporal_mode", "temporal_bins"):
            self.assertEqual(energy["hof"][key], base["hof"][key])
        self.assertEqual(energy["svm"], base["svm"])


class CacheAndSplitTests(unittest.TestCase):
    def test_feature_cache_fingerprint_invalidates_flow_parameters_but_not_svm(self):
        config = load_config(CONFIG_PATH)
        original = feature_fingerprint(config)
        changed_c = copy.deepcopy(config)
        changed_c["svm"]["C"] = 100.0
        self.assertEqual(original, feature_fingerprint(changed_c))
        changed_flow = copy.deepcopy(config)
        changed_flow["farneback"]["winsize"] += 2
        self.assertNotEqual(original, feature_fingerprint(changed_flow))

    def test_cache_roundtrip_and_signature_invalidation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "video.npz"
            X = np.arange(12, dtype=np.float32).reshape(3, 4)
            y = np.asarray([1, 2, 3], dtype=np.int64)
            keys = ["v:0", "v:1", "v:2"]
            save_video_cache(path, "sig-a", keys, X, y, {"frames_decoded": 10})
            loaded = load_video_cache(path, "sig-a", keys)
            self.assertIsNotNone(loaded)
            np.testing.assert_array_equal(loaded[0], X)
            np.testing.assert_array_equal(loaded[1], y)
            self.assertIsNone(load_video_cache(path, "sig-b", keys))

    @unittest.skipUnless((ROOT / "results/audit/train_validation_split.csv").is_file(), "local split registry not prepared; see README")
    def test_train_validation_test_split_has_no_overlap(self):
        config = load_config(CONFIG_PATH)
        assert_no_split_leakage(config)

    def test_hof05_test_runtime_counts_are_defined_and_valid(self):
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        validate_runtime_fold_config(config, "train")
        validate_runtime_fold_config(config, "validation")
        validate_runtime_fold_config(config, "test")
        self.assertEqual(config["runtime"]["expected_test_videos"], 52)
        self.assertEqual(config["runtime"]["expected_test_segments"], 1380)

    def test_missing_test_runtime_key_fails_during_preflight_validation(self):
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        config["runtime"].pop("expected_test_videos")
        with self.assertRaisesRegex(ValueError, "expected_test_videos"):
            validate_runtime_fold_config(config, "test")

    def test_model_preflight_checks_feature_dimension_before_lock(self):
        config = load_config(MOTION_ENERGY_CONFIG_PATH)
        model_path = ROOT / "experiments/optical_flow_hof_svm/outputs/20261125_183822_hof_energy_05/model.joblib"
        if not model_path.exists():
            self.skipTest("saved HOF 05 model is not installed")
        import joblib

        artifact = joblib.load(model_path)
        saved_config = load_saved_extraction_config(config, artifact)
        result = validate_evaluation_preflight(saved_config, artifact, model_path, "test")
        self.assertEqual(result["feature_dimension"], 816)
        self.assertEqual(result["expected_videos"], 52)
        self.assertEqual(result["expected_segments"], 1380)
        self.assertEqual(result["temporal_mode"], "bins")
        self.assertEqual(result["temporal_bins"], 3)
        self.assertTrue(result["motion_energy_enabled"])
        self.assertEqual(result["svm"]["kernel"], "rbf")
        self.assertEqual(result["svm"]["C"], 10.0)
        self.assertEqual(result["svm"]["gamma"], "scale")
        self.assertTrue(result["standard_scaler_present"])


class VideoStreamTests(unittest.TestCase):
    def test_stream_reads_handsh_frame_shape_without_random_seek(self):
        video = ROOT / "data/raw/videos/videos/1CM1_3_R_#225.avi"
        if not video.exists():
            self.skipTest("local IPN HandS AVI is not installed")
        diagnostics = {}
        frames = iter_handsh_frames(video, 640, 480, LOGGER, diagnostics)
        try:
            sample = list(islice(frames, 2))
        finally:
            frames.close()
        self.assertEqual([index for index, _ in sample], [1, 2])
        self.assertEqual(sample[0][1].shape, (480, 640, 3))
        self.assertEqual(sample[0][1].dtype, np.uint8)

    def test_invalid_video_is_reported(self):
        diagnostics = {}
        frames = iter_handsh_frames(ROOT / "missing-video.avi", 640, 480, LOGGER, diagnostics)
        with self.assertRaises(VideoDecodeError):
            next(frames)
        self.assertIn("video_not_found", diagnostics["error"])


if __name__ == "__main__":
    unittest.main()

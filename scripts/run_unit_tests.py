"""Run synthetic unit tests; never open local dataset or saved study models."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# These legacy integration tests depend on private local data/model artifacts.
INTEGRATION_TESTS = {
    "test_video_frame_reader_uses_one_based_index",
    "test_handsh_reader_applies_fps30_timeline",
    "test_split_video_counts_and_train_validation_are_disjoint",
    "test_test_preflight_checks_only_video_and_annotation_file_metadata",
    "test_official_test_manifest_counts_classes_and_nog_exclusion_without_frames",
    "test_train_validation_test_split_has_no_overlap",
    "test_model_preflight_checks_feature_dimension_before_lock",
    "test_stream_reads_handsh_frame_shape_without_random_seek",
}


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def main():
    discovered = list(flatten(unittest.defaultTestLoader.discover(str(ROOT / "tests"))))
    selected = [test for test in discovered if test.id().split(".")[-1] not in INTEGRATION_TESTS]
    print(f"Excluded {len(discovered) - len(selected)} local-data/model integration tests; no dataset frames or study models will be loaded.", flush=True)
    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selected)).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the reviewed Moodle code bundle; never read dataset or output directories.

Run from a GitHub checkout: python scripts/package_moodle.py
Only Python's standard library is needed. Existing ZIP/package are backed up.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = "2026_elct_f3_magister_velychko_d_code.zip"
# Explicit reviewed allowlist: changes require a new publication review.
FILES = (
    'CREDITS.md',
    'README.md',
    'configs/experiment_protocol.json',
    'docs/RESULTS.md',
    'docs/screenshots/03_validation_confusion_matrix.png',
    'docs/verified_results.json',
    'experiments/cnn_lstm/common.py',
    'experiments/cnn_lstm/config.toml',
    'experiments/cnn_lstm/config_augmentation.toml',
    'experiments/cnn_lstm/config_finetune.toml',
    'experiments/cnn_lstm/config_letterbox.toml',
    'experiments/cnn_lstm/config_weighted_ce.toml',
    'experiments/cnn_lstm/dataset.py',
    'experiments/cnn_lstm/evaluate.py',
    'experiments/cnn_lstm/losses.py',
    'experiments/cnn_lstm/model.py',
    'experiments/cnn_lstm/optim.py',
    'experiments/cnn_lstm/reproduction/01.toml',
    'experiments/cnn_lstm/reproduction/02.toml',
    'experiments/cnn_lstm/reproduction/03.toml',
    'experiments/cnn_lstm/reproduction/04.toml',
    'experiments/cnn_lstm/reproduction/05.toml',
    'experiments/cnn_lstm/train.py',
    'experiments/landmarks_svm/config.toml',
    'experiments/landmarks_svm/evaluate.py',
    'experiments/landmarks_svm/experiment.py',
    'experiments/landmarks_svm/reproduction/01.toml',
    'experiments/landmarks_svm/reproduction/02.toml',
    'experiments/landmarks_svm/reproduction/03.toml',
    'experiments/landmarks_svm/reproduction/04.toml',
    'experiments/landmarks_svm/reproduction/05.toml',
    'experiments/landmarks_svm/reproduction/06.toml',
    'experiments/landmarks_svm/train.py',
    'experiments/optical_flow_hof_svm/config.toml',
    'experiments/optical_flow_hof_svm/config_hof_grid5.toml',
    'experiments/optical_flow_hof_svm/config_hof_motion_energy.toml',
    'experiments/optical_flow_hof_svm/config_hof_temporal_bins.toml',
    'experiments/optical_flow_hof_svm/evaluate.py',
    'experiments/optical_flow_hof_svm/experiment.py',
    'experiments/optical_flow_hof_svm/features.py',
    'experiments/optical_flow_hof_svm/reproduction/01.toml',
    'experiments/optical_flow_hof_svm/reproduction/02.toml',
    'experiments/optical_flow_hof_svm/reproduction/03.toml',
    'experiments/optical_flow_hof_svm/reproduction/04.toml',
    'experiments/optical_flow_hof_svm/reproduction/05.toml',
    'experiments/optical_flow_hof_svm/train.py',
    'experiments/optical_flow_hof_svm/video_stream.py',
    'protocol/README.md',
    'protocol/dataset_contract.json',
    'protocol/experiment_registry.json',
    'protocol/train_validation_split.csv',
    'protocol/video_timeline_counts.csv',
    'requirements.txt',
    'scripts/prepare_dataset.py',
    'scripts/run_unit_tests.py',
    'src/ipnhands.py',
    'tests/test_cnn_lstm.py',
    'tests/test_cnn_lstm_augmentation.py',
    'tests/test_cnn_lstm_finetune.py',
    'tests/test_cnn_lstm_letterbox.py',
    'tests/test_cnn_lstm_weighted_loss.py',
    'tests/test_ipnhands.py',
    'tests/test_landmarks_svm.py',
    'tests/test_optical_flow_hof_svm.py',
    'tests/test_publication_protocol.py',
 )


def build(output_dir):
    output_dir = Path(output_dir).absolute()
    if output_dir.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    # Validate before creating output or modifying an existing package.
    payload = {}
    for name in FILES:
        source = ROOT / name
        if source.resolve() != source.absolute() or not source.is_file():
            raise ValueError(f"Missing file or symlink: {name}")
        if source.stat().st_size > 2_000_000:
            raise ValueError(f"Unexpectedly large publication file: {name}")
        payload[name] = source.read_bytes()
    if len(payload) != len(FILES) or "README.md" not in payload:
        raise ValueError("Invalid publication manifest")
    if b"https://github.com/Shushpin/Master.git" not in payload["README.md"]:
        raise ValueError("README must contain the repository link")
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / ARCHIVE_NAME
    package = output_dir / "moodle_package"
    if archive.is_symlink() or package.is_symlink():
        raise ValueError("Refusing to replace a symlink")
    backup = None
    with tempfile.TemporaryDirectory(prefix=".moodle_build_", dir=output_dir) as temp:
        temp = Path(temp)
        new_package = temp / "moodle_package"
        new_package.mkdir()
        for name, contents in payload.items():
            target = new_package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
        new_zip = temp / ARCHIVE_NAME
        with zipfile.ZipFile(new_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name in sorted(payload):
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, payload[name], compresslevel=9)
        with zipfile.ZipFile(new_zip) as z:
            if z.testzip() is not None or sorted(z.namelist()) != sorted(payload):
                raise ValueError("ZIP verification failed")
            for name, contents in payload.items():
                if z.read(name) != contents:
                    raise ValueError(f"ZIP content mismatch: {name}")
        if archive.exists() or package.exists():
            backup = output_dir / "backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            backup.mkdir(parents=True)
            if archive.exists():
                shutil.copy2(archive, backup / ARCHIVE_NAME)
            audit = output_dir / "MOODLE_PACKAGE_AUDIT.md"
            if audit.is_file():
                shutil.copy2(audit, backup / audit.name)
            if package.exists():
                # Rename rather than delete; preserve the entire previous copy.
                package.rename(backup / "moodle_package")
        new_package.rename(package)
        os.replace(new_zip, archive)
    return {
        "archive": str(archive), "files": len(payload),
        "bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "backup": str(backup) if backup else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist",
                        help="Output directory (default: project dist/)")
    args = parser.parse_args()
    print(json.dumps(build(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

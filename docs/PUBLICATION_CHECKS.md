# Publication checks — 2026-12-01

The publication was prepared without training on IPN HandS or running official-test inference.

- Fresh isolated Python 3.14.4 virtual environment: all `requirements.txt` dependencies installed successfully from PyPI. `pip check`: no broken requirements. The original `.venv` was not modified. This checks the current resolution of transitive dependencies, not a fully locked dependency graph.
- Synthetic tests: **69 passed**, with **8 local-data/model integration tests excluded** by `scripts/run_unit_tests.py`. Forward/backward tests use synthetic tensors. Pretrained weights are not downloaded by these unit tests.
- CLI: `--help` exited successfully for all six training/evaluation entrypoints and for `scripts/prepare_dataset.py`. This validates imports and argument interfaces, not a new end-to-end training run.
- Metadata-only bootstrap was checked against the local study data: 7,763 total annotation rows; eligible folds exactly 3,188 / 603 / 1,380 segments and 124 / 24 / 52 videos. The sorted eligible-segment projection matches the frozen study hash. No frames or landmark coordinates were loaded.
- All 16 configuration snapshots were compared with the actual saved run configs. All non-runtime sections match. Five HOF copies add the two test-count runtime keys needed by the current evaluator; original saved files remain unchanged.
- The safe test runner and dataset bootstrap are publication support utilities. Existing numerical algorithms, model code, original configs and completed artifacts were not edited. Two test files received missing-local-metadata skip guards for fresh clones.
- A scoped secret/path scan found no credential signatures, private filesystem paths or personal email addresses in the selected publishable files. Raw data, model weights, logs, diagnostic results, thesis documents and the local third-party reference tree are excluded by `.gitignore`.
- A normalized 12-consecutive-nonempty-line comparison found no identical Python chunks against the local `reference/IPN-hand-master/` tree. This limited check is not proof of complete source originality or a license clearance for arbitrary reuse.
- MPS is built into the installed torch package but unavailable in the restricted verification process. These publication tests ran on CPU; no new MPS training or inference claim is made. Historical CNN runs used MPS as recorded in their existing metadata.

Remaining limits: no full clean-machine dataset download or scientific rerun was performed; video/landmark byte identity is not checked by metadata bootstrap; archive-version mismatch must be resolved if checks fail; Linux/Windows execution is not validated; no integration-code license has been selected. Dataset and dependency licenses remain separate. See README and CREDITS for the experimental and provenance limitations.

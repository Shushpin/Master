# MasterTEST — hand gesture recognition experiments

## Project overview

MasterTEST is a research project for the master's thesis **“Comparative analysis of computer vision methods for hand gesture recognition.”** It compares three pipelines on IPN Hand videos with the corrected **IPN HandS** temporal annotations. The task is classification of **pre-segmented gestures into 14 classes (IDs 1–14)**; NOG (ID 0) is excluded. This is not a deployed real-time application or continuous gesture detector.

The study contains 16 validation configurations and one selected official-test model per method. Code and configuration snapshots are published here; videos, landmark JSONs, trained models, caches, individual predictions and private thesis documents are not distributed.

## Implemented methods

1. **MediaPipe Hands landmarks + temporal features + SVM.** Reads the dataset authors' precomputed MediaPipe Hands JSON predictions; constructs wrist-relative shape, trajectory, detection-mask and temporal descriptors; fits a scikit-learn StandardScaler/SVC pipeline. It does **not** run MediaPipe inference, and `mediapipe` is not an installation dependency.
2. **Farneback optical flow + HOF + SVM.** Uses OpenCV flow between sampled grayscale frames, spatial direction histograms, temporal pooling and an optional motion-energy descriptor; classification uses StandardScaler and SVC.
3. **MobileNetV3-Small + LSTM.** Uses torchvision's pretrained CNN and PyTorch temporal classifier. The selected configuration partially fine-tunes the last two CNN feature blocks, uses letterbox resizing and train-only clip-consistent photometric augmentation.

## Project structure

```text
Master/
├── src/ipnhands.py                  # annotation, temporal and landmark helpers
├── experiments/
│   ├── landmarks_svm/              # train.py, evaluate.py, experiment.py
│   ├── optical_flow_hof_svm/        # flow/HOF features and SVM pipeline
│   └── cnn_lstm/                    # dataset, model, training and evaluation
│       └── reproduction/           # each method has saved-run config copies
├── protocol/                       # frozen split, timeline counts, checksums, run registry
├── scripts/prepare_dataset.py       # metadata-only bootstrap for a fresh clone
├── scripts/run_unit_tests.py        # safe synthetic tests, no local-data integration tests
├── tests/
├── configs/                        # original project protocol record
├── docs/verified_results.json       # small aggregate result extract with provenance hashes
├── data/                           # local only; obtain from dataset authors
├── results/audit/                  # local manifest and split produced by bootstrap
├── requirements.txt
└── CREDITS.md
```

`experiments/*/outputs/` and frame/feature caches are created locally. `configs/experiment_protocol.json` is the original preparation-stage record, not a current completion-status report. The frozen publication protocol is in `protocol/`.

## Requirements and supported environment

The original environment inspected for publication was **Python 3.14.4, macOS 27.2.1, Apple M2 Pro, 16 GB RAM**, with **FFmpeg 7.1.1**. The pinned Python dependencies are:

| Package | Version | Purpose |
|---|---|---|
| NumPy | 2.5.4 | Numeric descriptors and arrays |
| opencv-python | 5.0.0.93 | Video/image operations and Farneback flow |
| scikit-learn | 1.9.1 | SVC, scaling and classification metrics |
| torch | 2.15.0 | CNN/LSTM training and inference |
| torchvision | 0.29.2 | MobileNetV3-Small and pretrained weights |
| Pillow | 13.0.0 | RGB resizing and photometric preprocessing |
| Matplotlib | 3.11.2 | Confusion-matrix plots |
| joblib | 1.6.0 | SVM serialization |
| tqdm | 4.70.1 | Progress reporting |
| SciPy | 1.18.1 | Numerical dependency used by scikit-learn |

`requirements.txt` pins these project dependencies, not every transitive package. Installability was checked in an independent Python 3.14.4 environment on this Mac; this is not a cross-platform compatibility guarantee. The pinned macOS NumPy/PyTorch wheels require macOS 14 or newer. Use the tested Python release when reproducing the environment.

CNN `device = "auto"` selects MPS when available and otherwise CPU. Availability must be checked in the actual terminal/PyCharm process; it may differ in sandboxed processes. The CLI does not provide a validated CUDA training path. Linux CPU execution is an **untested adaptation**; check wheel availability and FFmpeg first. Native Windows is not supported unchanged because some experiment utilities import the Unix `resource` module. WSL/Linux would also require separate validation.

## Installation (macOS)

Install Python 3.14.4 separately and ensure `python3.14 --version` reports the intended interpreter. With Git and Homebrew available:

```bash
git clone https://github.com/Shushpin/Master.git
cd Master
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
# Only if FFmpeg is not already installed:
brew install ffmpeg
ffmpeg -version
ffprobe -version
python -c "import sys, cv2, numpy, sklearn, torch, torchvision; print(sys.version); print(cv2.__version__, numpy.__version__, sklearn.__version__, torch.__version__, torchvision.__version__); print('MPS built:', torch.backends.mps.is_built(), 'available:', torch.backends.mps.is_available())"
python scripts/run_unit_tests.py
```

Homebrew installs its currently available FFmpeg release, which may differ from the historical 7.1.1. Record the installed version; identical results across decoding/library versions are not guaranteed. No dependency installer modifies the existing study environment. In PyCharm, open the cloned root, choose `.venv/bin/python` as the project interpreter and set the run configuration working directory to that root. Use the script paths and parameters below.

The safe test runner excludes eight legacy integration tests that access local videos, manifests or saved study models. It runs synthetic tests, including small forward/backward checks; it does not train on IPN data or perform official-test evaluation. A raw `unittest discover` on a data-populated working copy can access local videos, including an official-test example, so use the safe runner for readiness checks.

## Dataset setup

Obtain the data from the authors, not from this repository:

- [IPN Hand repository](https://github.com/GibranBenitez/IPN-hand) and [original dataset page](https://gibranbenitez.github.io/IPN_Hand/) for the **200 original 640×480 AVI videos**.
- [IPN HandS release instructions](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md) for `IPN_HandS_annotations.zip` and `IPN_HandS_landmarks_MPHands.zip`.

The GT and MPHolistic landmark archives are not needed by these three pipelines. Follow the authors' download links, license and attribution requirements. Extract and place files exactly as follows, avoiding an extra archive-wrapper directory:

```text
data/
├── raw/videos/videos/<video_id>.avi                     # 200 original videos
├── landmarks/mp_hands/landmarks_mp_hands/<video_id>.json # 200 MPHands files
└── annotations/
    ├── classes.txt
    ├── frame_counts.csv
    ├── splits/train_list.txt
    ├── splits/test_list.txt
    └── temporal_annotations/<video_id>.txt               # 200 temporal annotations
```

Preserve IDs, including `#`, and filename case. Do not substitute the original `Annot_List.txt` or the older extracted-frame release: HandS uses **1-based inclusive intervals on FFmpeg `fps=30` output**. The pipelines perform the required temporal sampling themselves.

On a fresh clone, after placing all files:

```bash
python scripts/prepare_dataset.py --check-only
python scripts/prepare_dataset.py
```

This checks file presence, the 204 annotation/metadata checksums, official split coverage, class IDs, frozen split/timeline hashes and the eligible-segment projection. It creates `results/audit/dataset_manifest.csv` and `results/audit/train_validation_split.csv`, refusing to overwrite either existing audit file. On an existing prepared project use only `--check-only`.

| Fold | Videos | Eligible gesture segments |
|---|---:|---:|
| Train | 124 | 3,188 |
| Validation | 24 | 603 |
| Official test | 52 | 1,380 |
| Total | 200 | 5,171 |

The regenerated manifest retains all 7,763 annotation rows, including NOG and audit flags; experiment loaders select the 5,171 valid gesture rows. Timeline availability counts come from the historical audit. Bootstrap does **not** decode videos, load landmark coordinates, validate video/JSON byte identity or run inference. It therefore verifies metadata compatibility, not full content integrity. The study's annotations archive had a checksum discrepancy relative to the author's README; the published contract records the extracted metadata actually used. If checks fail, investigate the release/version mismatch instead of editing the frozen split or hashes to bypass it.

The existing `run_full_audit.py` and `verify_video_timelines.py` scripts are retained as historical research tools. They are not bootstrap commands: they can process videos and rewrite local audit outputs. Do not run them casually on the completed study.

## Running the project

Run commands from the repository root with the virtual environment active. The following commands **start full training only when you execute them**. Each run gets a separate timestamped output directory; record the printed path. Use `--help` to inspect available flags. The `reproduction/` copies preserve the saved study configurations; the editable root experiment configs may represent a different point in the configuration sequence.

### MediaPipe Hands landmarks + SVM

Code: `experiments/landmarks_svm/`. Selected configuration: `reproduction/03.toml`.

```bash
python experiments/landmarks_svm/train.py --config experiments/landmarks_svm/reproduction/03.toml --run-name svm_c100_03_reproduction
```

Training also evaluates validation. To evaluate a saved local run again, replace the directory below with the actual newly created run:

```bash
RUN_DIR="experiments/landmarks_svm/outputs/REPLACE_WITH_YOUR_RUN"
python experiments/landmarks_svm/evaluate.py --model "$RUN_DIR/model.joblib" --config experiments/landmarks_svm/reproduction/03.toml --split validation
```

Outputs include `model.joblib`, saved config/metadata, metrics, confusion matrices and predictions. Re-evaluation is stored under the model run's `evaluations/` directory. Per-class metrics are contained in `metrics.json`; do not assume a separate classification-report filename for every pipeline.

### Farneback + HOF + SVM

Code: `experiments/optical_flow_hof_svm/`. Selected configuration: `reproduction/05.toml` (816 features).

```bash
python experiments/optical_flow_hof_svm/train.py --config experiments/optical_flow_hof_svm/reproduction/05.toml --run-name hof_energy_05_reproduction
RUN_DIR="experiments/optical_flow_hof_svm/outputs/REPLACE_WITH_YOUR_RUN"
python experiments/optical_flow_hof_svm/evaluate.py --model "$RUN_DIR/model.joblib" --config experiments/optical_flow_hof_svm/reproduction/05.toml --split validation --preflight
python experiments/optical_flow_hof_svm/evaluate.py --model "$RUN_DIR/model.joblib" --config experiments/optical_flow_hof_svm/reproduction/05.toml --split validation
```

Outputs are under `experiments/optical_flow_hof_svm/outputs/`; validation evaluation uses a separate timestamped evaluation directory and split subdirectory. Feature caches have their own fingerprints. Do not merge caches for different feature configurations.

### MobileNetV3-Small + LSTM

Code: `experiments/cnn_lstm/`. Selected configuration: `reproduction/05.toml`.

```bash
python experiments/cnn_lstm/train.py --config experiments/cnn_lstm/reproduction/05.toml --preflight
python experiments/cnn_lstm/train.py --config experiments/cnn_lstm/reproduction/05.toml --run-name cnn_lstm_05_reproduction
RUN_DIR="experiments/cnn_lstm/outputs/REPLACE_WITH_YOUR_RUN"
python experiments/cnn_lstm/evaluate.py --checkpoint "$RUN_DIR/best_checkpoint.pt" --config experiments/cnn_lstm/reproduction/05.toml --split validation --preflight
python experiments/cnn_lstm/evaluate.py --checkpoint "$RUN_DIR/best_checkpoint.pt" --config experiments/cnn_lstm/reproduction/05.toml --split validation
```

Full training may download torchvision's pretrained MobileNetV3-Small weights. It stores `best_checkpoint.pt`, epoch history, configuration/metadata and best-validation artifacts; the checkpoint is selected **only by validation Macro F1**. Train metrics are online training metrics, not a separate final-model pass over train. Evaluation creates a new output directory with split metrics, classification report, confusion matrix and `<split>_predictions.csv`. Photometric augmentation applies only to train. Preflight validates configuration/files without decoding data or performing model inference.

### Official test discipline

Use validation for configuration selection. After freezing a method's configuration, official-test evaluation is explicitly gated by `--split test --confirm-official-test`; it is not a tuning command. HOF/CNN support `--preflight` before lock acquisition and maintain a persistent once-per-model attempt lock. The landmark evaluator has confirmation and leakage checks but **no persistent once-only lock**; one-time use there remains a procedural responsibility. Never delete locks to repeat evaluation for tuning. Evaluation uses saved feature/model settings; retain each checkpoint's associated metadata and pass the matching configuration. Only load trusted locally produced serialized models.

No training or official-test evaluation was run as part of publication preparation.

## Reproducing the 16 configurations

`protocol/experiment_registry.json` maps every configuration to its historical run and source/published SHA-256 hashes. Choose the relevant numbered TOML in the same training command above; keep outputs separate. All five HOF reproduction copies add the previously missing `runtime.expected_test_videos=52` and `runtime.expected_test_segments=1380` keys required by the current preflight. These are runtime metadata only; original saved configs and algorithm/model parameters were not changed.

| Family | Config in that family's `reproduction/` | Study change / role |
|---|---|---|
| Landmarks SVM | `01.toml` | Baseline, C=10 |
| Landmarks SVM | `02.toml` | C=1 |
| Landmarks SVM | `03.toml` | C=100; selected model |
| Landmarks SVM | `04.toml` | 24 sampled frames |
| Landmarks SVM | `05.toml` | Without wrist trajectory |
| Landmarks SVM | `06.toml` | Without temporal statistics |
| HOF SVM | `01.toml` | 4×4 grid, pooled mean/std, C=10 |
| HOF SVM | `02.toml` | C=100 |
| HOF SVM | `03.toml` | Three ordered temporal bins |
| HOF SVM | `04.toml` | 5×5 spatial grid |
| HOF SVM | `05.toml` | 4×4 plus motion energy; selected model |
| CNN LSTM | `01.toml` | Frozen pretrained CNN, unweighted CE |
| CNN LSTM | `02.toml` | Train-count weighted CE |
| CNN LSTM | `03.toml` | Partial CNN fine-tuning, unweighted CE |
| CNN LSTM | `04.toml` | Clip-consistent train photometric augmentation |
| CNN LSTM | `05.toml` | Letterbox resize; selected model |

Reproducing training requires downloading the data and running each configuration yourself. Published aggregate JSON values are a **record of completed runs**, not fresh measurements or a substitute for rerunning training. Trained checkpoints and original per-example reports are not in this repository. Seeds and saved configs support reproducibility but do not guarantee bitwise-identical MPS/CPU results across versions or hardware. Dataset partitions must stay fixed; do not create a new random split for each method.

## Verified results and limitations

| Selected method | Official-test Accuracy | Official-test Macro F1 |
|---|---:|---:|
| MediaPipe Hands + SVM | 83.70% | 79.41% |
| Farneback HOF + SVM | 41.67% | 39.97% |
| MobileNetV3-Small + LSTM | 30.14% | 24.82% |

These values were checked against the existing official-test `metrics.json` artifacts. Exact values and source hashes are in [docs/verified_results.json](docs/verified_results.json). No results were recomputed for publication.

The split is **video-level**. A recording-prefix proxy was used in partitioning, but a confirmed subject-disjoint protocol is not established. The conclusions apply to this fixed dataset/protocol and these configurations. The CNN's low test score is not evidence that CNN/LSTM architectures generally underperform. Flow magnitude in HOF 05 is not divided by sampled-frame time gaps. Timing boundaries differ: the landmarks method reads precomputed predictions and excludes the cost of generating MediaPipe landmarks; video decoding, feature extraction, cache state and model inference are not interchangeable timing measures. Do not rank end-to-end runtime from isolated inference measurements.

## References and acknowledgments

See [CREDITS.md](CREDITS.md) for algorithm, library, dataset and code-provenance distinctions and license limits. Key sources are the [IPN HandS author release](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md), [MediaPipe Hands](https://arxiv.org/abs/2006.10214), [Farnebäck](https://doi.org/10.1007/3-540-45103-X_50), [support-vector networks](https://doi.org/10.1007/BF00994018), [MobileNetV3](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html) and [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735).

**OpenAI Codex assisted with creating, editing, testing and documenting integration and experimental code.** The project does not claim that its author invented these algorithms or manually wrote every line. No repository-wide license has yet been selected for the integration code; public availability should not be interpreted as an MIT or other blanket reuse grant. Third-party software and datasets retain their respective terms.

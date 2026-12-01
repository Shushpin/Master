# Scientific and software provenance

## Algorithms and external implementations

| Component | Scientific source / upstream | Actual use in MasterTEST |
|---|---|---|
| IPN Hand / HandS | [Author repository](https://github.com/GibranBenitez/IPN-hand); [HandS release](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md); [HandS paper](https://doi.org/10.3390/app15116321) | Original video identifiers, temporal annotations, class definitions and author-generated MediaPipe Hands predictions; dataset files are obtained separately. |
| MediaPipe Hands | Zhang et al., *MediaPipe Hands: On-device Real-time Hand Tracking*, 2020, [arXiv](https://arxiv.org/abs/2006.10214) | Precomputed author-supplied JSON landmarks, not a new tracker implementation or locally measured detector runtime. |
| Dense flow | Farnebäck, *Two-Frame Motion Estimation Based on Polynomial Expansion*, 2003, [DOI](https://doi.org/10.1007/3-540-45103-X_50); [OpenCV](https://opencv.org/) | `cv2.calcOpticalFlowFarneback`; spatial/temporal histogram assembly is project integration code. |
| SVM | Cortes and Vapnik, *Support-vector networks*, 1995, [DOI](https://doi.org/10.1007/BF00994018); [scikit-learn SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) | Library SVC, StandardScaler, Pipeline and metrics; no custom solver is claimed. |
| CNN | Howard et al., *Searching for MobileNetV3*, ICCV 2019, [paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html); [torchvision](https://docs.pytorch.org/vision/stable/index.html) | Ready-made MobileNetV3-Small architecture and pretrained weights. Weights are downloaded by torchvision when requested, not redistributed here. |
| Temporal network | Hochreiter and Schmidhuber, *Long Short-Term Memory*, 1997, [DOI](https://doi.org/10.1162/neco.1997.9.8.1735); [PyTorch](https://pytorch.org/) | `torch.nn.LSTM`, losses and AdamW; integration with the frame encoder is project code. |
| Supporting tools | [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Pillow](https://python-pillow.org/), [Matplotlib](https://matplotlib.org/), [joblib](https://joblib.readthedocs.io/), [tqdm](https://tqdm.github.io/), [FFmpeg](https://ffmpeg.org/) | Arrays, image processing, numeric runtime, plotting, serialization, progress and decoding. Installed separately under upstream licenses. |

## Integration and experimental code

The published Python code organizes annotation parsing, fixed video-level partitioning, feature assembly, preprocessing, cache keys, model configuration, training/evaluation orchestration, result export and tests. It uses the algorithms and library implementations above. These integration components are not presented as newly invented scientific algorithms.

OpenAI Codex assisted with generating, editing, testing and documenting project code and publication materials. Responsibility for experiment design, execution decisions and interpretation remains with the researcher. The pre-publication local repository had no commits, so there is no line-by-line historical attribution record. No claim is made that every line was manually written or independently invented, or that Codex copied a particular external repository.

A local `reference/IPN-hand-master/` copy was present for reference. Its LICENSE identifies an MIT-licensed upstream project (Copyright 2020 Gibran Benitez). That directory, other extracted upstream code and dataset archives are excluded from publication. The upstream license does not automatically license this research project's integration code or replace the dataset's terms. Similar scientific functionality or shared API calls alone do not establish copied-source provenance.

## Dataset-derived protocol files

`protocol/train_validation_split.csv` contains the study's frozen partition using the authors' video IDs; it does not contain images or landmark coordinates. `video_timeline_counts.csv` contains historical local audit counts. `dataset_contract.json` contains checksums of author-supplied metadata and the eligible-segment projection, not the annotation files themselves. `experiment_registry.json` records the study's configuration provenance. These files must remain attributed to the dataset authors where identifiers/metadata originate from their release.

The HandS author README states that annotations and landmarks are under **CC BY 4.0**, like IPN Hand. Consult the linked author release for current download terms and citation instructions. No dataset mirror or bundled raw data is provided. The separate integration-code license remains undecided; no MIT, GPL or other repository-wide grant is asserted by this publication. Contact the repository owner before relying on a reuse permission not otherwise granted.

## Scope of the publication checks

Dependency installation, synthetic unit tests, CLI help and metadata-only compatibility checks are distinct from scientific replication. No new training, official-test inference or hyperparameter selection was performed for publication. Aggregate result provenance is recorded in `docs/verified_results.json`. Existing private checkpoints, experiments and thesis documents are preserved locally and are outside the published tree.

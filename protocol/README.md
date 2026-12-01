# Frozen study protocol

These small files make an independently downloaded dataset usable with the published experiment scripts. They do not redistribute videos, landmarks or temporal annotations.

- `train_validation_split.csv`: exact study split; 124 train, 24 validation, 52 official-test videos. Video IDs originate from [IPN Hand / HandS](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md). `group_prefix_proxy` is a recording-prefix proxy, **not verified participant identity**.
- `video_timeline_counts.csv`: the expected HandS timeline length and historically decoded FFmpeg `fps=30` length per video. Importing these counts is not a new decoding-integrity test.
- `dataset_contract.json`: SHA-256 checksums of the split, timeline file, 204 source annotation/metadata files, and the sorted eligible segment projection `(video_id, segment_index, class_id, start_frame, end_frame, fold)`. NOG and non-eligible rows are excluded from this projection, not erased from the manifest.
- `experiment_registry.json`: 16 canonical completed study configs; both source and published config hashes. Additional local repeat/diagnostic runs are not extra scientific configurations. HOF reproduction copies add only the two required runtime test-count keys.

After downloading and organizing the author data as described in the root README, run `python scripts/prepare_dataset.py --check-only`, then `python scripts/prepare_dataset.py` on a fresh clone. The script validates metadata and file presence, but never reads video frames or landmark coordinates. It refuses to overwrite an existing manifest or split. A mismatch requires investigation of the data release or file placement, not silent regeneration of the study split.

Attribution and license distinctions: see [CREDITS.md](../CREDITS.md). Results/model folders and author data remain local. Do not infer subject-disjoint evaluation from a video-level partition.

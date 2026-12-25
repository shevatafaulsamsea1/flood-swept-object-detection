# Flood-Swept Object Detection

Repository for dataset curation metadata, annotations, extracted features, experiment scripts, and evaluation code for handheld citizen-recorded flood-swept object detection in Indonesia.

## Overview

This repository accompanies our research on detecting objects or people swept by flood currents from handheld citizen-recorded YouTube videos. To comply with GitHub file size limits and third-party copyright, raw videos and trimmed clips are not distributed here; instead, this repository provides the full curation pipeline, CVAT label schema, merged annotations, extracted tabular features, baseline/ablation scripts, and statistical evaluation code.

## Repository Structure

```text
flood-swept-object-detection/
├── configs/
├── data/
│   ├── annotations/       # dataset_annotations_merged.csv, cvat_labels.json
│   ├── features/          # features_windows_1.0s.csv, features_ablation_A5.csv,
│   │                      # features_b2_botsort.csv, features_b4_ecc.csv,
│   │                      # cam_shift_A2/A3/A6/A9/A11.csv
│   ├── metadata/          # clips_with_events.csv, native_metadata.csv,
│   │                      # final_clips_summary.csv, duplicate_candidates.csv
│   └── splits/
├── docs/                  # annotation_guidelines.md, experiment_protocol.md,
│                          # methodology.md, research_overview.md,
│                          # protokol_dataset_banjir_gabungan.xlsx
├── notebooks/
├── paper/
├── results/
│   ├── figures/
│   └── tables/            # table5_results.csv
├── scripts/
├── src/
│   ├── 01_curation/       # Video download, resampling, deduplication, event sync
│   ├── 02_annotation/     # CVAT merge, verification, Cohen's kappa diagnostics
│   ├── 03_experiments/    # Main experiments, BoT-SORT, ECC, CoTracker, RF-DETR, ablations
│   └── 04_evaluation/     # Component C, camera-shift, sensitivity/latency, stats
├── tests/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/shevatafaulsamsea1/flood-swept-object-detection.git
cd flood-swept-object-detection
pip install -r requirements.txt
```

## Reproducibility Pipeline

> Note: Scripts under `src/01_curation/` and `src/03_experiments/` require local access to the video clips (`clips_15fps/`) and may need path adjustments to match the repository layout. Evaluation scripts in `src/04_evaluation/` consume the precomputed CSV files in `data/`.

1. **Data Curation (`src/01_curation/`)**: `download.py`, `resample_clips.py`, `check_dups.py`, `group_events.py`, `sync_events.py`.
2. **Annotation & Agreement (`src/02_annotation/`)**: `merge_and_check.py`, `verify_cvat.py`, `verify_sync.py`, `hitung_kappa.py`, `diagnostik_kappa.py`.
3. **Experiments & Baselines (`src/03_experiments/`)**: `run_main_experiments.py`, `run_b2_botsort.py`, `run_b4_ecc.py`, `run_b6_cotracker.py`, `run_a5.py`, `run_a7_rfdetr.py`, `run_ablation_step2.py`, `run_ablation_video_fast.py`.
4. **Evaluation & Statistics (`src/04_evaluation/`)**: `eval_component_c.py`, `eval_cam_ablation.py`, `eval_rfdetr_c.py`, `eval_tracker_c.py`, `eval_table5_ivd.py`, `eval_a5_ci.py`, `eval_sensitivity_latency.py`, `stats_n3.py`, `stats_table3.py`, `final_dataset_stats.py`, `error_analysis_review.py`.

## Data & Artifacts

* **Metadata (`data/metadata/`)**: Event groupings (`clips_with_events.csv`), native video properties (`native_metadata.csv`), final clip summaries (`final_clips_summary.csv`), and perceptual-hash duplicate candidates (`duplicate_candidates.csv`).
* **Annotations (`data/annotations/`)**: CVAT label schema (`cvat_labels.json`) and merged ground-truth annotations (`dataset_annotations_merged.csv`).
* **Extracted Features (`data/features/`)**: 1.0 s window features (`features_windows_1.0s.csv`), baseline/ablation features (`features_ablation_A5.csv`, `features_b2_botsort.csv`, `features_b4_ecc.csv`), and camera-shift logs (`cam_shift_A2.csv`, `cam_shift_A3.csv`, `cam_shift_A6.csv`, `cam_shift_A9.csv`, `cam_shift_A11.csv`).
* **Results (`results/tables/`)**: Summary evaluation table (`table5_results.csv`).

## Documentation

* [Annotation Guidelines](docs/annotation_guidelines.md)
* [Experiment Protocol](docs/experiment_protocol.md)
* [Methodology](docs/methodology.md)
* [Research Overview](docs/research_overview.md)

## Data Availability

Raw YouTube videos, trimmed clips (`clips_15fps/`), duplicate preview artifacts, and standard Ultralytics pretrained weights (`.pt`) are excluded via `.gitignore`. Researchers needing the original source list can refer to `data/metadata/`.

## License & Citation

This repository is licensed under the terms in `LICENSE`. If you use the code, metadata, or annotations in academic work, please cite using `CITATION.cff`.

# Flood-Swept Object Detection

Repository for dataset curation metadata, annotations, extracted features, experiment scripts, and evaluation code for handheld citizen-recorded flood-swept object detection in Indonesia.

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
│   └── tables/            # table5_results.csv (recommended placement)
├── scripts/
├── src/
│   ├── 01_curation/       # download.py, resample_clips.py, check_dups.py,
│   │                      # group_events.py, sync_events.py
│   ├── 02_annotation/     # hitung_kappa.py, diagnostik_kappa.py,
│   │                      # merge_and_check.py, verify_cvat.py, verify_sync.py
│   ├── 03_experiments/    # run_main_experiments.py, run_b2_botsort.py,
│   │                      # run_b4_ecc.py, run_b6_cotracker.py, run_a5.py,
│   │                      # run_a7_rfdetr.py, run_ablation_step2.py,
│   │                      # run_ablation_video_fast.py
│   └── 04_evaluation/     # eval_component_c.py, eval_cam_ablation.py,
│                          # eval_rfdetr_c.py, eval_tracker_c.py,
│                          # eval_table5_ivd.py, eval_a5_ci.py,
│                          # eval_sensitivity_latency.py, stats_n3.py,
│                          # stats_table3.py, final_dataset_stats.py,
│                          # error_analysis_review.py
├── tests/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
# Classifying Flood-Swept People and Objects in Indonesian Handheld Videos Using Camera-Motion-Compensated Trajectories

## Overview

This research proposes a computer vision framework to classify people and objects in handheld flood videos into three motion categories:

- **Swept:** People or objects carried by floodwater.
- **Stationary:** People or objects that remain relatively stationary.
- **Self-propelled:** People or objects moving independently of the water current.

The framework focuses on distinguishing object motion from camera motion in handheld video recordings.

## Research Objectives

1. Detect and track people and objects in flood videos.
2. Compensate for camera motion using homography estimation.
3. Analyze object trajectories and water-current direction.
4. Develop a swept-object classification approach.
5. Evaluate classification performance and cross-event generalization.

## Proposed Methodology

1. Object detection using YOLO11 or RF-DETR.
2. Multi-object tracking using ByteTrack.
3. Camera-motion compensation using homography estimation and RANSAC.
4. Water-current direction estimation using optical flow.
5. Motion-feature extraction and swept-score calculation.
6. Classification and evaluation.

## Dataset

The study uses handheld video recordings of flood events in Indonesia.

Raw videos and restricted data will not be uploaded without appropriate permission.

## Research Status

Research in progress.

## Authors

- Wildan Afif Ghulwani
- Sheva Tafaul Samsea
- Muhammad Kevin Al-Farisi
- Basse Mahdavikhia Firdaus

**Affiliation:** Statistics Department, Institut Teknologi Sepuluh Nopember (ITS), Indonesia.

## License

License information will be added after the project distribution terms are determined.

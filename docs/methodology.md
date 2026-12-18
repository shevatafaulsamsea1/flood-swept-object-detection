# Methodology

> **Status:** Working draft. This document describes the current methodological design based on the manuscript. Components, parameters, and implementation details may change during development and experimentation.

## 1. Research Design

This study develops and evaluates a computer vision-based approach to classify the motion states of people and objects in handheld flood videos.

The proposed approach distinguishes three motion categories: swept, stationary, and self-propelled. It combines object detection, multi-object tracking, camera motion compensation, and water-flow estimation to analyze object movement relative to the surrounding scene.

Classification is performed at the track level. The study also evaluates whether the proposed approach generalizes to flood events and geographical regions that are not represented in the training data.

## 2. Dataset and Data Preparation

The dataset consists of short handheld smartphone videos showing flood events. Videos are collected from social media platforms using Indonesian keywords, with priority given to flood events in Indonesia.

Videos are included when they show floodwater and at least one person or object in the water. Compilations, edited clips, and footage recorded using drones or CCTV are excluded.

For each video, the following information is recorded:

- Source of the video.
- Date of the flood event or recording, where available.
- Location of the event, where available.
- Permission status.

Reposted duplicates are identified using perceptual hashing followed by manual review. Longer videos are divided into continuous shots of approximately 10–60 seconds.

The dataset is intended to be divided by flood event to prevent videos from the same event from appearing across training and test sets.

The final dataset size and detailed split configuration remain to be specified.

## 3. Annotation Procedure

Each tracked object is annotated with a bounding box, a track identity, and one of three mutually exclusive motion-state labels:

- **Swept:** An object carried by floodwater in the direction of the current, without self-propulsion.
- **Stationary:** An object that remains relatively fixed with respect to the background.
- **Self-propelled:** An object that moves independently of the water current, such as a person wading or a car driving.

Motion states are labeled based on visual evidence. Annotators do not have access to the algorithm's predictions or the values of the classification parameters, so that ground-truth labels remain independent of the proposed method.

Labels are assigned to track segments. The final track label is determined by the state that covers the majority of its labeled frames.

Two annotators independently label a subset of the dataset. Inter-annotator agreement is measured using Cohen's kappa (κ).

Segments whose motion states cannot be determined are labeled as uncertain and excluded from evaluation.

The annotation protocol and the proportion of independently annotated data remain subject to final specification.

## 4. Object Detection

The pipeline follows a tracking-by-detection paradigm.

Objects are detected in individual video frames using either YOLO11 or RF-DETR. Both detection models are initialized using weights pretrained on the COCO dataset and fine-tuned on the collected flood dataset.

The final detector selection remains open and will depend on implementation feasibility and experimental evaluation.

## 5. Multi-Object Tracking

ByteTrack is used to associate object detections across consecutive frames and generate object trajectories.

ByteTrack is selected because it incorporates low-confidence detections during the association process. This is relevant in flood scenes, where objects may be partially occluded by waves, debris, or other obstacles.

The resulting trajectories provide object identities and bounding-box positions over time. However, image-coordinate trajectories alone cannot distinguish object motion from camera motion. Therefore, camera motion compensation is applied in the next stage.

## 6. Camera Motion Compensation

Handheld camera movement can cause stationary background objects to appear as if they are moving. To address this issue, global camera motion is estimated between consecutive frames.

Feature-based keypoints, such as ORB or SIFT, are extracted from rigid background regions, including riverbanks and buildings. The water region and bounding boxes of tracked objects are excluded from keypoint extraction.

After matching keypoints between consecutive frames, a homography transformation is estimated using RANSAC.

The homography \(H_t\) maps coordinates in frame \(t\) to coordinates in frame \(t-1\).

If the number of homography inliers falls below a specified minimum, the previous homography is reused and the current frame is flagged as low-confidence.

Let \(P_t\) represent the center of an object's bounding box at frame \(t\). The homographies are composed over a temporal window to map the current position into an earlier frame:

\[
H_{t \rightarrow t-K}
=
H_{t-K+1}\times \cdots \times H_t
\]

The compensated position is:

\[
P'_t = H_{t \rightarrow t-K}P_t
\]

The relative displacement is then calculated as:

\[
D_{\mathrm{rel}} =
\left\|P'_t-P_{t-K}\right\|
\]

The direction of this compensated displacement is denoted by \(\alpha_{\mathrm{obj}}\).

The water-region segmentation method and the minimum number of homography inliers remain to be determined.

## 7. Water-Flow Estimation

Dense optical flow is computed using RAFT to estimate water movement around each tracked object.

The optical flow is measured within a ring-shaped region around the object's bounding box, excluding the bounding box itself.

The motion induced by camera movement is subtracted using the estimated homography. The remaining flow represents the estimated water motion relative to the scene.

The median of the residual flow vectors is used to estimate the water-flow direction, denoted by \(\alpha_{\mathrm{flow}}\).

This direction is subsequently compared with the object's camera-compensated motion direction to determine whether the object moves consistently with the surrounding current.

## 8. Flow-Aware Swept Score

To reduce the influence of camera zoom and object distance, the relative displacement is normalized by the object's bounding-box height at the beginning of the temporal window.

The resulting scale-free swept score is:

\[
S_t = \frac{D_{\mathrm{rel}}}{h_{t-K}}
\]

where:

- \(D_{\mathrm{rel}}\) is the camera-compensated displacement.
- \(h_{t-K}\) is the object's bounding-box height at the beginning of the temporal window.

The score is computed over a window of consecutive frames rather than between only two consecutive frames. This is intended to make the displacement threshold more interpretable across different frame rates.

The temporal-window notation and its relationship to the frame-count parameter in the manuscript require final reconciliation.

## 9. Decision Rule and Classification

A threshold-based decision rule is used to classify object motion states.

An object is classified as **swept** when both conditions are satisfied:

1. Its scale-free swept score exceeds the displacement threshold:

\[
S_t > \tau
\]

2. Its direction is sufficiently aligned with the estimated water-flow direction:

\[
|\alpha_{\mathrm{obj}}-\alpha_{\mathrm{flow}}| < \theta
\]

An object with a score at or below the threshold is classified as stationary.

An object whose score exceeds the threshold but whose direction falls outside the specified angular tolerance is classified as self-propelled.

The final track-level state is determined by the most frequent predicted state across its scored temporal windows, excluding low-confidence frames.

### Logistic Regression Alternative

As a learned alternative to the threshold-based rule, logistic regression is trained to predict the motion state of each track.

The proposed trajectory features include:

- Mean velocity.
- Direction variance.
- Bounding-box size change.
- Angular difference between object motion and water-flow direction.

The final feature configuration and classifier settings remain subject to experimental validation.

## 10. Experimental Setup

The proposed approach is evaluated against alternative methods to examine the contribution of camera motion compensation and water-flow information.

The planned baselines include:

1. Uncompensated object displacement.
2. BoT-SORT with its built-in camera motion compensation.
3. Optical-flow magnitude.

Ablation experiments are planned to examine the contribution of individual components of the proposed approach.

Experiments will also investigate the number of frames required to produce a correct classification decision.

The final experimental configuration, parameter values, and implementation details remain to be specified.

## 11. Evaluation Metrics

The primary evaluation metric is track-level F1-score for the swept class, as specified in RQ1.

Inter-annotator agreement is measured using Cohen's kappa (κ).

The evaluation is intended to include per-event results and confidence intervals to assess performance variability across flood events.

The manuscript currently defines a track-level F1-score of at least 0.78 for the swept class on unseen events as the reliability target. This is a target criterion, not an achieved result.

## 12. Cross-Event Generalization

To evaluate generalization, the dataset is split by flood event rather than randomly by individual frames or tracks.

The test set contains flood events and geographical regions that are not represented in the training data.

Performance is compared between the evaluation on represented events and the evaluation on unseen events to quantify the reduction in classification performance.

This experiment addresses RQ2.

The final event-level split strategy and the number of events assigned to each partition remain to be determined.

## 13. Pending Decisions

The following methodological details require final specification:

- Final object detector: YOLO11 or RF-DETR.
- Water-region segmentation method for excluding water from background keypoint extraction.
- Minimum number of homography inliers.
- Reconciliation of the temporal-window notation and frame-count parameters (N and K).
- Final values or selection procedures for the thresholds \(\tau\) and \(\theta\).
- Final dataset size and event-level split configuration.
- Detailed classifier settings and feature configuration.
- Final experimental and ablation configurations.

These decisions will be updated as the implementation and experiments progress.

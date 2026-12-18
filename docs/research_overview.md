# Research Overview

## 1. Background and Motivation

Flood-related emergencies require timely information about people and objects exposed to moving floodwater. Handheld videos recorded by residents and shared on social media provide valuable visual information about flood events.

However, interpreting object movement in these videos is challenging because the camera itself may pan, shake, or zoom. Consequently, stationary objects may appear to move, while objects carried by floodwater may appear relatively stationary.

This research investigates how computer vision can distinguish the physical motion states of people and objects in handheld flood videos by accounting for camera movement.

## 2. Research Problem

Existing flood-video analysis approaches primarily focus on flood-area recognition, object detection, and multi-object tracking. These approaches do not necessarily determine whether a tracked person or object is being carried by floodwater.

The central problem addressed in this study is distinguishing flood-swept objects from stationary and self-propelled objects under camera movement.

Three motion categories are considered:

- **Swept:** Objects carried by floodwater in the direction of the current.
- **Stationary:** Objects that remain relatively fixed with respect to the background.
- **Self-propelled:** Objects that move independently of the water current.

## 3. Research Questions

**RQ1:** Can camera-compensated motion cues reliably separate swept objects from stationary and self-propelled ones in short social media flood videos, measured by track-level F1?

**RQ2:** How much does performance drop when the method is tested on flood events and regions not seen in training?

## 4. Research Objectives

1. Develop an object detection and tracking pipeline for handheld flood videos.
2. Estimate and compensate for global camera movement to obtain object motion relative to the background.
3. Estimate surrounding water-flow direction using optical flow.
4. Develop a scale-free, flow-aware swept score and classification approach.
5. Evaluate track-level classification performance and generalization across unseen flood events and regions.

## 5. Expected Contributions

1. An annotated dataset of social media flood videos with track-level swept, stationary, and self-propelled labels, including annotation agreement and data provenance records.
2. A scale-free, flow-aware swept score incorporating camera-motion compensation, implemented through a threshold-based decision rule and logistic regression classifier.
3. A cross-event evaluation against baseline methods, including ablation studies and per-event performance analysis.

## 6. Research Status

Research is currently in progress. Dataset collection, annotation, methodological implementation, and experimental validation remain subject to completion.

Some methodological and dataset parameters are still pending final specification in the manuscript.

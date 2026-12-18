# Annotation Guidelines

> **Status:** Working draft. These guidelines define the current annotation procedure for the flood-video dataset. Operational details may be refined during the annotation pilot.

## 1. Annotation Objective

The objective of annotation is to identify and classify the motion states of people and objects visible in handheld flood videos.

Each annotated object is assigned a bounding box, a track identity, and one of three mutually exclusive motion-state labels:

- **Swept**
- **Stationary**
- **Self-propelled**

Annotations serve as ground-truth references for evaluating the proposed tracking and motion-classification pipeline.

## 2. Annotation Units

Annotation is performed at the object-track level.

For each visible object:

1. Assign a bounding box around the object in the relevant frame.
2. Assign a consistent track ID to the same object across frames.
3. Assign a motion-state label based on the available visual evidence.

A track may contain multiple annotated frames. Its final ground-truth label is determined by the motion state covering the majority of its labeled frames.

Objects that cannot be identified or tracked reliably should not be assigned an uncertain motion state as though it were a valid class.

## 3. Motion-State Definitions

### 3.1 Swept

An object is labeled **swept** when visual evidence indicates that it is being carried by floodwater in the direction of the surrounding current, without apparent self-propulsion.

Examples may include:

- Debris moving with the floodwater.
- Objects floating and being transported by the current.
- People or objects visibly carried by moving floodwater.

The label should not be assigned solely because an object changes position between frames. Annotators should consider whether the observed movement is consistent with transportation by the current.

### 3.2 Stationary

An object is labeled **stationary** when it remains relatively fixed with respect to the surrounding background.

Examples may include:

- People standing in a fixed position.
- Vehicles or other objects remaining in place.
- Objects attached to or resting on a stable surface.

Small apparent movements caused by camera shake, perspective changes, or minor object motion should not automatically result in a different label.

### 3.3 Self-Propelled

An object is labeled **self-propelled** when it moves independently of the surrounding water current.

Examples may include:

- People walking or wading through floodwater.
- People swimming using their own movement.
- Vehicles moving under their own power.

Movement alone is insufficient to assign this label. The available visual evidence should indicate that the object is moving independently rather than simply being transported by the current.

## 4. Bounding-Box Annotation

Bounding boxes should enclose the visible extent of each target object as closely as reasonably possible.

Annotators should:

- Use consistent bounding-box placement across frames.
- Avoid including large areas of surrounding water or background.
- Annotate partially occluded objects when their identity and visible extent remain sufficiently clear.
- Avoid guessing the unseen extent of heavily occluded objects.

If an object becomes too difficult to identify or localize, the affected segment should be treated as uncertain.

## 5. Track Identity Assignment

A track ID represents one individual object across consecutive annotated frames.

Annotators should:

- Maintain the same track ID while the object can be reliably identified.
- Assign a new track ID when a different object appears.
- Avoid assigning the same ID to two different objects.
- Avoid assuming that an object reappearing after a long disappearance is the same object unless its identity can be established visually.

When identity continuity is uncertain, the affected segment should be flagged for review rather than forcing an unreliable association.

## 6. Motion-State Labeling Procedure

For each object track:

1. Review the object's movement across the available frames.
2. Examine its position relative to the surrounding scene.
3. Consider the visible behavior of the surrounding floodwater.
4. Determine whether the object is being carried by the current, remaining relatively fixed, or moving independently.
5. Assign one motion-state label when the evidence is sufficiently clear.
6. Mark ambiguous segments as uncertain.

Annotators must base their decisions on visual evidence, not on predictions produced by the proposed classification algorithm.

## 7. Uncertain and Excluded Segments

A segment should be marked **uncertain** when its motion state cannot be determined reliably.

Potential reasons include:

- Severe occlusion.
- Insufficient visible frames to determine movement.
- Unclear object identity.
- Camera movement that prevents reliable interpretation of object motion.
- Insufficient visual evidence to distinguish water-driven movement from self-propelled movement.

Uncertain segments are excluded from the primary motion-classification evaluation.

The reason for uncertainty should be recorded whenever possible to support later review.

## 8. Inter-Annotator Agreement

Two annotators independently label a subset of the dataset.

Their motion-state annotations are compared using Cohen's kappa (κ) to measure agreement beyond chance.

The independently annotated subset and the procedure for resolving disagreements remain subject to final specification.

Disagreements should be reviewed to identify ambiguous cases and improve the consistency of the annotation guidelines.

## 9. Annotation Quality Control

Before annotations are included in the evaluation dataset, they should be reviewed for:

- Bounding-box consistency.
- Track ID consistency.
- Correct application of the three motion-state definitions.
- Proper handling of uncertain segments.
- Consistency of labels across frames within each track.

Corrections should be documented so that annotation changes can be traced.

## 10. Annotation Scope and Pending Decisions

The current annotation protocol establishes the required labels and general annotation procedure.

The following details remain to be finalized:

- Annotation software and export format.
- Frame-sampling frequency for annotation.
- Exact procedure for determining track boundaries.
- Size of the independently annotated subset.
- Disagreement-resolution procedure.
- Final annotation quality-control criteria.

These details will be updated after the annotation pilot and before the full dataset annotation process.

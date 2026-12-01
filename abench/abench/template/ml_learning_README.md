# Phase 2 — ML Component Learning

[← Abench overview](../../README.md)

## Purpose and Scope

Execute or reuse ML-component learning under explicit, reproducible **learning configurations**. This phase covers selection of training data, access through the experimental data interface, component fitting, and trained-artifact management.

Learning is **optional within a benchmark execution**: previously trained components may be supplied directly to the inference phase.

## Methodological Alignment

Implements the ML-component realization associated with the modeling choices and functional scope of a study. Training configurations are experimental factors when the study aims to compare how learning conditions affect subsequent behavior.

## Conceptual Operations

| Operation | Responsibility |
| --- | --- |
| Training-data selection | Identify training data, splits, and relevant learning-time conditions. |
| Component configuration | Select model architecture, hyperparameters, and learning strategy. |
| Model fitting | Invoke the component's model-specific training mechanism. |
| Repeated learning | Manage independent seeds/runs where variability is under study. |
| Artifact management | Store or retrieve trained components and training provenance. |

## Existing Abstractions and Intended Interfaces

- **`DataExperiment`** — documented as combining `DataLoader` instances into training/evaluation pairs. Its learning-time responsibilities should be distinguished from evaluation scenario execution.
- **`Component.fit(X, y, context=None, **kwargs)`** — documented training entry point; component internals remain model-specific.
- **Model storage** — documented save/load functionality for reproducibility.

Proposed conceptual distinction (not necessarily separate classes):

- **Learning configuration:** dataset selection, model configuration, preprocessing/augmentation strategy, training protocol, seeds, and relevant constraints.
- **Learning run:** a concrete execution of that configuration.
- **Trained component:** reusable model artifact linked to the configuration and run that produced it.

## Inputs and Outputs

**Inputs:** prepared training data, learning configuration, component implementation, optional existing checkpoints.

**Outputs:** trained component(s), learning-run records, model versions/locations, training provenance.

## Benchmark Interaction

A benchmark may vary **learning factors** independently from **evaluation scenarios**. For example:

| Learning configuration | Nominal evaluation | Noisy evaluation |
| --- | --- | --- |
| Standard training | Run A | Run B |
| Augmented training | Run C | Run D |

This design enables estimation of training effects, evaluation-condition effects, and their interaction. It does not require the same model to be retrained for each inference scenario.

## Implementation Alignment and Open Decisions

- Clarify how the benchmark loop schedules or reuses learning runs.
- Define the minimum identity/provenance of trained components and configurations.
- Specify how train/evaluation data roles are expressed without coupling the learning phase to inference.
- Make repeated learning distinguishable from repeated inference to avoid misleading uncertainty estimates.
- Ensure appropriate handling of train/evaluation leakage and component-specific data transformations.

# Phase 3 — ML Component Inference

[← Abench overview](../../README.md)

## Purpose and Scope

Execute ML components on evaluation data under specified **evaluation scenarios** and record their outputs. Scenarios may represent nominal conditions, controlled perturbations, alternative operational contexts, or other explicitly configured evaluation conditions.

This phase produces observations; it does not itself decide whether a targeted property has been validated.

## Methodological Alignment

Realizes evaluation scenarios constructed from functional scope, domain configuration, operational risks, selected components, and expected behaviors. Scenarios define **conditions of assessment**, not the training strategy used to produce the evaluated model.

## Conceptual Operations

| Operation | Responsibility |
| --- | --- |
| Evaluation data access | Select samples and associated metadata/context using the evaluation data loader. |
| Scenario realization | Resolve nominal/stressed conditions and perturbation parameters. |
| Component inference | Invoke the configured component on the selected data. |
| Repeated inference | Re-run inference under explicitly tracked seeds/configurations where relevant. |
| Output persistence | Store predictions, sample references, and execution records. |

## Existing Abstractions and Intended Interfaces

- **`DataExperiment` / `DataLoader`** — documented data provision, including evaluation datasets.
- **`Component.predict(X, context=None, **kwargs)`** — documented inference entry point returning a standardized `Output`.
- **Benchmark loop and storage** — documented orchestration and output persistence.

The **evaluation scenario** is a proposed conceptual contract for specifying: evaluated component, dataset/domain selection, nominal or perturbed conditions, sample/context selection, repeated execution, and relevant measurement references. Target properties, expected behavior, and assessment criteria can be linked to the scenario without being hard-coded in `predict`.

## Inputs and Outputs

**Inputs:** one or more trained components, prepared evaluation datasets, evaluation scenario specifications, inference-run configurations.

**Outputs:** component outputs/predictions, sample and scenario identifiers, nominal–perturbed pairing information, inference-run provenance.

## Experiment Consistency

For meaningful contextual and paired comparisons, preserve whenever applicable:

- A consistent sample reference between nominal and stressed inputs.
- Context descriptors/labels, including the distinction between nominal and modified metadata.
- Model identity, learning configuration, and scenario parameters.
- Repetition and random-seed identity.
- Ground-truth or comparison reference semantics, including transformations required for metamorphic testing.

Perturbations can be precomputed during data preparation or generated at inference access time; both should yield traceable, comparable scenarios.

## Implementation Alignment and Open Decisions

- Specify the boundary between `DataExperiment`, scenario configuration, and benchmark orchestration.
- Define a minimum stored inference-output record compatible with downstream KPIs.
- Formalize nominal reference and paired sample IDs for perturbation studies.
- Support model reuse across multiple evaluation scenarios without unnecessary retraining.
- Distinguish stochastic model outputs, repeated inference runs, and multiple trained-model seeds.

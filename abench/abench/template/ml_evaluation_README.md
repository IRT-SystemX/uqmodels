# Phase 4 — ML Evaluation, Analysis, and Evidence

[← Abench overview](../../README.md)

## Purpose and Scope

Transform experimental observations into **quantitative behavioral assessments** and structured inputs for **verification and validation (V&V)**. The evaluation phase is broader than computing performance metrics: it includes contextual analysis, comparisons, uncertainty characterization, and support for evidence interpretation.

Abench provides the technical means to produce and organize observations and analyses. **Operational/property validation remains contingent on explicit expectations, assessment criteria, and scientific judgment.**

## Methodological Alignment

Connects behavioral indicators to contextual analysis matrices and, progressively, to evidence synthesis and property-level validation. Analyses should be traceable to the evaluation scenarios and expected behaviors specified upstream.

## Evaluation Layers

| Layer | Responsibility | Example outputs |
| --- | --- | --- |
| **4.1 Preliminary indicator computation** | Measure outputs at the finest meaningful granularity, before contextual aggregation. | Sample/run-level or group-level KPI records |
| **4.2 Aggregation and comparison** | Aggregate by context and compare conditions, components, datasets, or learning strategies. | KPI profiles, paired differences, contextual result matrices |
| **4.3 Statistical assessment** | Quantify variability, uncertainty, effect magnitude, and the strength/limits of statistical conclusions. | Effect sizes, uncertainty intervals, test results, assumptions |
| **4.4 Behavioral interpretation and evidence** | Compare observed behavior with expectations and support qualified evidence statements. | Scenario analyses, evidence records, property assessment inputs |

**Pre-contextual** does not necessarily mean *per-sample*: a metric may require a set, paired observations, or multiple stochastic outputs. The essential distinction is between *measurement* and *subsequent contextual aggregation/comparison*.

## Existing Abstractions and Future Extensions

The original README documents:

- `Encapsulated_metrics` for metric execution on component outputs.
- Conditional metrics using dataset/context information.
- Visualization and aggregation of stored benchmark results.
- Centralized access to metrics and other experimental artifacts.

Planned conceptual extensions (not claims of current implementation):

- **KPI observation records** retaining sample/group/run/scenario identities.
- **Aggregation and comparison specifications** defining context axes, reference conditions, and relative/absolute operations.
- **Statistical assessment specifications** describing hypotheses, observational units, estimands, methods, and assumptions.
- **Evidence records** linking observations and analyses to expected behaviors and targeted properties.

## Statistical Assessment: Methodological Safeguards

Statistical tests should be selected **after identifying the experimental design**, rather than applied automatically to aggregated KPIs. At minimum, document:

- The observational unit and dependence structure (samples, trajectories, scenes, subjects, runs, models).
- Whether observations are paired, independent, hierarchical, or repeated.
- Which variability is measured (data sampling, learning seeds, inference stochasticity).
- The effect of interest and its practical relevance, including uncertainty intervals and effect sizes.
- Multiple-comparison considerations and any statistical assumptions/diagnostics.

Candidate methods may include paired tests, bootstrap intervals with appropriate resampling units, hierarchical approaches, and sensitivity analyses. The method must match the experimental structure. Statistical significance alone is **not** a property-validation criterion.

## From Analysis to Evidence

The intended conceptual flow is:

```text
Inference outputs + references + sample/context metadata
   -> KPI observations
   -> Contextual aggregation and paired/cross-condition comparisons
   -> Statistical and behavioral analyses
   -> Scenario-linked evidence records
   -> Property-level V&V interpretation (beyond automatic scoring)
```

Evidence records should link **targeted property → scenario → expected behavior/criterion → observations → analysis → limitations → qualified assessment**. Possible evidence categories (e.g., supporting, adverse, limited/inconclusive) are methodological labels, not automatic conclusions from a p-value.

## Inputs and Outputs

**Inputs:** inference outputs, targets/references, sample metadata and contexts, benchmark/scenario configurations, metric and comparison specifications, expected behaviors and criteria where available.

**Outputs:** KPI observations, contextual profiles and result matrices, statistical assessments, and traceable evidence inputs.

## Implementation Alignment and Open Decisions

- Separate preliminary indicator computation from contextual grouping and aggregations.
- Formalize aggregation/comparison semantics, including relative changes and nominal references.
- Preserve the experimental unit and dependency structure needed for valid statistical inference.
- Define output schemas for statistical analyses and their assumptions.
- Develop evidence-linkage structures without claiming fully automated V&V certification.
- Connect existing `Encapsulated_metrics`, visualization, and KPIView concepts to this staged model.

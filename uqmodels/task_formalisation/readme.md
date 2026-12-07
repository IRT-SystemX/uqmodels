# Task Formalisation in UQModels

## 1. Purpose and architectural perspective

The `task_formalisation` module provides reusable contracts and configurable templates for formalising Machine Learning tasks and composing task-oriented UQModels workflows.

![Task formalisation and workflow composition](./MLTask.png)

This module follows the original functional architecture of UQModels, which distinguishes five complementary dimensions:

| Dimension | Responsibility |
|---|---|
| Preprocessing | Prepare data and construct reusable representations. |
| Task formalisation | Define learning relationships and structure their resolution. |
| ML-Modelization | Learn relationships and quantify uncertainty. |
| KPI Post-processing | Exploit predictions and uncertainty measures to produce meaningful indicators. |
| Evaluation | Assess modeling performance, uncertainty relevance and operational benefits. |

UQModels combines two complementary architectural perspectives:

- **Object-oriented perspective:** standardized processing, estimation and execution interfaces (`Processor`, `Preprocessor`, `Estimator`, `UQEstimator`, `UQModel`).
- **Functional perspective:** formalisation of learning tasks and composition of task-oriented modeling workflows.

![Object-oriented and functional views](mltask_bis.png)

While UQModel provides a flexible execution framework, `task_formalisation` facilitates the construction of structured workflows through predefined and customizable task templates.

The objective is not to impose a unique modeling pipeline, but to facilitate the design, reuse and adaptation of Machine Learning workflows.

## 2. Formalisation of Machine Learning tasks

Task formalisation consists in translating a Machine Learning problem into one or multiple learning relationships that can be handled by estimators.

It encompasses:

- The representations required to address the learning problem.
- The definition of input and target relationships.
- The construction of estimator-compatible datasets.
- The association of learning tasks with estimation components.
- The interpretation, restoration and aggregation of model outputs.
- The composition of these components into a modeling workflow.

A task-oriented workflow may rely on a single estimator or multiple complementary estimators, depending on the modeling problem.

Task formalisation remains independent of specific estimator implementations and, where possible, of the uncertainty quantification methodology.

## 3. Core task contracts

The `core.py` module provides generic contracts and reusable primitives for implementing task-oriented workflows.

| Component | Responsibility |
|---|---|
| `Selection` | Identify a representation source, an optional segment and selected features. |
| `TaskSpec` | Define a learning relationship between input and target selections. |
| `TaskBatch` | Hold task-specific datasets and their representation context. |
| `TaskOutput` | Hold task predictions and their associated task batch. |
| `TaskPreprocessor` | Prepare task-specific learning and inference datasets. |
| `TaskPostprocessor` | Interpret and process task predictions. |
| `TaskBuilder` | Assemble processing components and estimator configurations. |

The core module also provides generic data manipulation primitives:

- `validate_tasks`: validate task specifications.
- `select_data`: resolve selections within named representations.
- `assemble_data`: assemble selected data into estimator-compatible datasets.

These contracts standardize communication between components while preserving flexibility in data representations, estimator outputs and task-specific metadata.

## 4. Interaction with representation and estimation components

Task formalisation operates at the interface between representation processing and modelization.

### 4.1. Representation processing

Representation processors define how data is structured, transformed and made accessible for learning.

For time series, the `preprocessing.ts_preparator` module provides reusable temporal processing capabilities, including:

- Temporal segmentation and window extraction.
- Interpolation, filtering and resampling.
- Composition of temporal transformation pipelines.
- Preservation of temporal provenance and observation coverage.
- Approximate inverse transformations.

Task preprocessors may compose these capabilities to construct task-specific representations without duplicating their processing logic.

The distinction is functional:

- **Representation processing** defines how data is represented.
- **Task formalisation** defines how these representations are exploited to construct learning relationships.

Preprocessing and postprocessing may share representation processors, configurations and metadata to ensure consistent forward and inverse transformations.

### 4.2. Modelization and uncertainty quantification

`Estimator` and `UQEstimator` components are responsible for learning the relationships formalised by the tasks.

Task formalisation prepares their inputs and targets, associates tasks with estimator configurations, and provides mechanisms to interpret their outputs.

Depending on the modeling problem, a workflow may combine multiple estimators addressing complementary learning relationships.

Task postprocessing may then perform:

- Output formatting and representation restoration.
- Aggregation of complementary predictions.
- Fusion of predictive statistics and uncertainty measures.

Task-specific postprocessing complements, rather than replaces, generic uncertainty and KPI postprocessing.

## 5. Task-oriented workflow construction

A `TaskBuilder` bridges task formalisation and UQModel execution by composing:

- One or multiple task specifications.
- A task-specific preprocessor.
- Estimator initialization configurations associated with each task.
- An optional task-specific postprocessor.

The resulting components can be provided directly to a compatible UQModel implementation:

```python
model = CustomUQModel(
    **builder.build(),
)
```

The responsibilities remain separated:

| Component | Responsibility |
|---|---|
| `TaskBuilder` | Construct and configure workflow components. |
| `TaskPreprocessor` | Prepare learning and inference datasets. |
| `Estimator` / `UQEstimator` | Perform learning, prediction and optional uncertainty quantification. |
| `TaskPostprocessor` | Process task-level outputs. |
| `UQModel` | Orchestrate execution, expose operational APIs and manage persistence. |

The builder facilitates workflow construction without imposing a specific execution strategy.

UQModel implementations remain flexible regarding estimator orchestration, execution order, parallelization and downstream KPI processing.

## 6. Predefined and custom task implementations

The `tasks/` directory provides reusable implementations of common Machine Learning task formalisation strategies.

Each task module follows a common organizational structure:

1. **Task specification:** define learning relationships and provide task specification factories.
2. **Task representation:** define task-specific contexts and output representations.
3. **Task preprocessing:** construct representations and prepare estimator datasets.
4. **Task postprocessing:** interpret, restore and aggregate estimator outputs.
5. **Task building:** assemble processing components and estimator configurations.

These implementations act as configurable templates that can be directly instantiated, adapted or extended to address specific modeling problems.

Custom task implementations can follow the same contracts to support new learning relationships, representation strategies or multi-estimator workflows.

The objective is to progressively enrich UQModels with reusable task formalisation templates while preserving the flexibility of custom UQModel implementations.

### Current implementation: conditional temporal reconstruction

The `tasks/reconstruction.py` module provides an initial implementation of this approach through:

- Conditional reconstruction between temporal segments and feature groups.
- Shared temporal representations of variable-length histories.
- Task-specific datasets for independent estimators.
- Predictive fusion across tasks and overlapping windows.
- Restoration of predictions and uncertainty on original temporal grids.

The `ReconstructionTaskBuilder` constructs the associated workflow components.

The `MultiReconstructionUQModel` implements the corresponding execution strategy, including multi-estimator training, inference, anomaly scoring and persistence.

## 7. Module organization

```text
uqmodels/
├── preprocessing/
│   └── ts_preparator.py
├── task_formalisation/
│   ├── README.md
│   ├── core.py
│   └── tasks/
│       └── reconstruction.py
├── modelization/
├── postprocessing/
├── custom_uqmodels/
│   └── multi_reconstruction.py
└── UQModel.py
```

## 8. Design principles

The task formalisation architecture promotes:

- Separation between representation processing, task formalisation, modelization and workflow execution.
- Composition over inheritance whenever appropriate.
- Reusability of processing and estimation components.
- Interchangeability of compatible estimator implementations.
- Preservation of representation context and provenance.
- Configurable task templates without restricting custom workflows.

**Implementation status:** generic task contracts and conditional temporal reconstruction provide an initial operational implementation of this architecture. Additional task templates and execution strategies can progressively extend the framework.
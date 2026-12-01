Data Preparation

Overview

Data preparation in UQModels aims to provide reusable and model-agnostic mechanisms for loading, organizing, and transforming data for machine learning components.

This document distinguishes the current implementation from broader architectural guidelines intended to support future developments and the progressive refactoring of existing preprocessing mechanisms.

1. Data Preparation Levels

The proposed architecture distinguishes three complementary levels of data preparation.

Level

Responsibility

Scope

Data loading

Data access, sampling, batching and shuffling

DataLoader

Task-level temporal segmentation

Temporal windowing, feature selection and segment preparation

UQModels Processing

Model-level patching and embedding

Tokenization, patching and internal feature representation

Model / Component

Level 1 — Data Loading

Target architecture — existing mechanisms to be consolidated.

Responsible for accessing and organizing data independently of the learning task and model architecture.

Target responsibilities:

Data access and sample selection.

Batch construction and shuffling.

Loading of required temporal ranges.

Optional integration of a processing pipeline.

A DataLoader should be able to return either raw observations or processed samples, depending on its configuration.

Existing data generators provide part of these capabilities. Their generalization and integration with the new temporal processing mechanisms remain future work.

Level 2 — Task-Level Temporal Segmentation

Current implementation — uqmodels.preprocessing.TS_preparator.

Responsible for structuring temporal observations according to the requirements of a learning task, independently of the underlying model architecture.

Implemented capabilities:

Temporal anchor selection and segment extraction.

Definition of named and aligned temporal segments.

Multi-source and feature selection.

Configurable stride and temporal subsampling.

Boundary management through dropping or last-value padding.

Composition of segment-specific transformations.

Preservation of temporal provenance and original observation coverage.

The TemporalPreprocessor provides an independent processing mechanism supporting moving-window representations, forecasting, reconstruction and conditional modeling.

Integration into a generic DataLoader processing pipeline remains a future development.

Level 3 — Model-Level Patching and Embedding

Architectural responsibility — existing model-specific mechanisms.

Responsible for adapting task-level representations to the internal architecture of a model.

Main responsibilities:

Temporal patching and tokenization.

Positional and temporal encoding.

Learned feature embeddings.

Model-specific input formatting and tensor organization.

These operations remain under the responsibility of the Model / Component and are outside the scope of TS_preparator.

2. Transformation Framework

The proposed transformation framework distinguishes three complementary abstractions.

Abstraction

Responsibility

Current implementation

Operator

Define the transformation algorithm

Interpolate, Resample

Adapter

Adapt operators to a data representation and execution strategy

ApplyToWindows

Processing pipeline

Define the composition, order and scope of operations

TemporalPreprocessor, segment-specific transformations

This separation is currently implemented for temporal data. Its generalization to other preprocessing mechanisms remains an architectural direction.

2.1. Transformation Operators

Operators implement transformations independently of their application scope.

The current temporal operator interface manipulates a series and its temporal coordinates:

(positions, values) → (transformed_positions, transformed_values)

Implemented operators:

Interpolate: missing-value interpolation.

Resample: temporal resampling with optional anti-aliasing.

These operators reuse existing numerical primitives from uqmodels.preprocessing.preprocessing.

They can be applied directly to a complete time series or indirectly to extracted temporal windows.

Future developments may include additional operators and the progressive harmonization of existing preprocessing functions.

2.2. Data and Execution Adapters

Adapters bridge transformation operators and structured data representations.

The current implementation, ApplyToWindows, handles:

Extraction of individual windows from a WindowBatch.

Exclusion of padded positions before transformation.

Sequential application of temporal operators.

Reconstruction of homogeneous transformed windows.

Preservation of extraction metadata and temporal provenance.

Potential extensions include:

Adapters for collections of variable-length time series and other data containers.

Alternative padding and reconstruction strategies.

Vectorized and parallel execution.

Execution strategies should remain independent of the underlying transformation algorithms.

2.3. Processing Pipelines

Processing pipelines define when, where and in which order transformations are applied.

The current implementation supports direct operator application and segment-specific transformation pipelines.

TemporalSegment
    └── Optional WindowTransform operations
        └── ApplyToWindows
            ├── Operator 1
            ├── Operator 2
            └── ...

The broader objective is to support transformations at different stages:

Before segmentation, on complete time series.

After segmentation, independently on extracted windows.

Selectively, on context, target or covariate segments.

The application scope remains a workflow-level decision rather than an operator-specific property.

3. Composition and Execution

3.1. Current processing workflow

Time series / Named data sources
    ↓
TemporalPreprocessor
    ├── Anchor selection
    ├── Segment extraction
    ├── Boundary management
    └── Optional segment transformations
        └── ApplyToWindows
            └── Temporal operators
    ↓
TemporalBatch
    └── Named WindowBatch objects
    ↓
Model / Component

The temporal processing mechanism operates independently of data loading and model-specific formatting.

3.2. Target independent processing workflow

DataLoader
    ↓
Raw data
    ↓
Optional global transformations
    ↓
Task-level temporal segmentation
    └── Optional segment transformations
    ↓
Prepared data
    ↓
Model / Component

3.3. Target integrated processing workflow

DataLoader
    ├── Data loading
    └── Optional Processing Pipeline
        ├── Global transformations
        └── Temporal segmentation
            └── Segment transformations
    ↓
Prepared data
    ↓
Model / Component

The integration of processing into a DataLoader should remain optional and should not change the respective responsibilities of the components.

3.4. Generic operator execution

Data representation
    ↓
Adapter
    ├── Data extraction
    ├── Execution strategy
    │   └── Transformation operator(s)
    └── Output reconstruction
    ↓
Transformed representation

This execution pattern is currently implemented through ApplyToWindows using sequential execution. Its generalization and optimization remain future work.

4. Current Implementation

The temporal preparation mechanisms are currently consolidated within the existing preprocessing package.

uqmodels/
└── preprocessing/
    ├── preprocessing.py
    └── TS_preparator.py

The TS_preparator.py module is organized into five functional sections.

Section

Components

Temporal data structures

WindowBatch, TemporalBatch, TemporalSegment

Transformation interfaces

TemporalTransform, WindowTransform

Temporal transformation operators

Interpolate, Resample

Transformation adapters

ApplyToWindows

Temporal segmentation processing

TemporalPreprocessor

Existing numerical primitives remain in preprocessing.py and are reused where applicable.

No dedicated data preparation package or generalized transformation framework is introduced at this stage.

5. Future Work and Architectural Guidelines

The following directions should guide future developments without imposing premature abstractions on existing implementations.

Direction

Objective

DataLoader consolidation

Separate data access, batching and task-level processing.

Processing integration

Support optional processing pipelines within DataLoaders.

Operator harmonization

Review and progressively reuse or standardize existing preprocessing operations.

Adapter generalization

Support additional data representations where relevant.

Execution optimization

Explore vectorization and parallelization independently of operator logic.

Temporal availability

Distinguish observed, padded and unavailable data, particularly in forecasting.

Validation

Consolidate boundary handling, transformation contracts and numerical consistency.

The proposed architecture follows separation of concerns, composability, model independence and traceability.

Its further generalization should be driven by concrete use cases and an analysis of existing UQModels preprocessing mechanisms rather than by the introduction of a predefined module hierarchy.
# Phase 1 — Data Preparation

[← Abench overview](../../README.md)

> **Status:** Architectural refactoring proposal

## Purpose and Scope

Transform application-specific data sources into **structured, accessible, and characterized samples** for learning, inference, and contextual evaluation.

This phase covers **sample construction, information organization, metadata enrichment, selection, and controlled perturbations**, independently of model-specific representations.

**Data sources are not standardized:** each application defines how raw data is accessed and transformed into samples.

## Methodological Alignment

Operationalize the experiment's functional scope, domain configuration, and risk-related perturbation scenarios, while ensuring traceability between data sources, contextual factors, and stress conditions.

## 1. Architecture and Ownership

Data preparation separates **reusable Abench abstractions and mechanisms** (`abench/data_preparation/`) from **application-specific implementations and configurations** (`template/data_preparation/`).

| Responsibility | Abench Source | Application Template |
|---|---|---|
| **Data structuring** | `DataInterface` contract, sample identity, data/context/metadata access and alignment; default adapters | Sample definition, source mapping and specialized interfaces |
| **Enrichment & alteration** | `Descriptor` and `Perturbator` contracts and execution mechanisms | Domain-specific descriptors, perturbations and scenarios |
| **Application strategies** | Global, Grouped, Sample execution; Aggregate and Broadcast projections | Grouping criteria, execution scopes and result integration |
| **Data loading** | Reusable sample access, selection and `DataLoader` contract | Model inputs, contextual information, selection rules and experimental folds |
| **Source management** | Reusable discovery and persistence utilities | Source access, initial sample construction, storage and provenance |

**Dependency rule:** The application template depends on Abench source abstractions, never the reverse.

### Processing Overview

```text
Application-specific Data Sources
                |
        Sample Construction
                |
          DataInterface
    (samples, data, context,
     metadata and alignment)
                |
       +--------+--------+
       |                 |
   Descriptor        Perturbator
  (enrichment)       (alteration)
       |                 |
       +--------+--------+
                |
     Application Strategies
    Scope: Global / Grouped / Sample
    Projection: Aggregate / Broadcast
                |
         Prepared Samples
                |
        DataLoader / Selection
                |
 (ABdata, ABcontext, ABmetadata)
                |
  Learning / Inference / Evaluation
```

The `DataInterface` defines **what information is accessible and how it is organized**; descriptors and perturbators define **what is computed or altered**; application strategies determine **where operations apply and how results are integrated**. The `DataLoader` prepares selected samples for downstream experimental workflows.

## 2. Core Information Model

The `DataInterface` provides unified access to **application-defined samples**, their information components, and associated metadata, independently of their physical representation.

| Concept | Definition | Tabular example |
|---|---|---|
| `Sample` | Elementary unit of study, potentially containing structured information | Row or time-series window |
| `Information component` | Named information, possibly structured, associated with samples | Feature column(s) |
| `Data` | Components describing the object under study | Input signals |
| `Context` | Information characterizing operating or evaluation conditions | Scenario, environment |
| `Metadata` | Identity, provenance, annotations and associated properties | Group ID, temporal annotations |
| `Sample collection` | Collection of identifiable samples | DataFrame |
| `Sample group` | Subset of samples sharing properties or relationships | `groupby()` |

**Context is a semantic role**, potentially derived from data or metadata through descriptors. Data, context and metadata may share the same physical storage or be maintained separately.

### Sample-Addressable Metadata

The `DataInterface` must guarantee:

1. **Identity:** Each sample has a unique and stable `sample_id` within its dataset/run context.
2. **Accessibility:** Metadata can be retrieved, added and updated through sample identifiers, regardless of its storage or native granularity.
3. **Granularity:** Metadata may exist at different resolutions, which must remain accessible without implicit aggregation or information loss.
4. **Consistency:** Sample selection and alteration must preserve or explicitly update information alignment and correspondence.

| Granularity | Example | Sample-level access |
|---|---|---|
| `Collection` | Acquisition campaign | Shared information |
| `Group` | Scene configuration | Resolved through group membership |
| `Sample` | Class, quality | Direct association |
| `Intra-sample` | Time-step annotations | Structured information retaining native resolution |

A `MetadataField` defines its **name, granularity, values and optional alignment**. Alignment specifies how information relates to samples or their internal structures; its validation may require application-specific rules.

Public Interface (Provisional)

The DataInterface exposes sample-oriented operations for accessing, organizing and transforming information.

# Sample access and selection
sample_ids
select_samples(sample_ids)

# Data and context components
get_component(name, role="data")
get_components(names, role="context")
with_components(values, role=..., overwrite=False)

# Metadata management
get_metadata(names, resolution="sample" | "native")
with_metadata(values, granularity=..., alignment=...)
update_metadata(name, {sample_id: value})

# Sample organization and alteration
group_samples(name, role="metadata")
replace_samples(updated)

Design principles:

Immutable operations: modifications return a new interface without altering the source.

Representation independence: the contract uses sample-oriented semantics rather than tabular structures.

Extensibility: backend- or domain-specific operations belong to specialized interfaces.

Information consistency: selection and alteration preserve or explicitly update sample identity and metadata alignment.

3. Descriptors, Perturbators and Application Strategies

Descriptors compute or enrich information; Perturbators apply controlled alterations. Both operate through DataInterface, independently of the data representation.

Application strategies distinguish execution scope (where to apply) from result integration (how to incorporate outputs).

Dimension

Strategy

Responsibility

Execution

GlobalScope

Apply across the selected collection



GroupedScope

Apply independently to groups of samples



SampleScope

Apply independently to individual samples

Descriptor integration

aggregate_results()

Retain results per execution unit



broadcast_results()

Attach results to sample context or metadata

Perturbation integration

apply_perturbator()

Integrate altered samples by identity

Design principles:

Descriptors may produce scalar or structured outputs, preserving their native information granularity.

Broadcasting requires unambiguous sample alignment; overlapping results need an explicit aggregation rule.

Perturbations preserve sample identity and structure by default. Structural changes require explicit provenance and alignment policies.

## 4. Data Preparation Engine and Dataset Orchestration

The preparation architecture distinguishes **dataset organization**, **pipeline orchestration** and **sample-level transformation**.

| Module | Responsibility | Boundary |
| --- | --- | --- |
| `dataset_catalog.py` | Discover, identify, describe and select datasets through source references and dataset-level attributes | Does not manipulate sample contents |
| `preparation_pipeline.py` | Apply preparation stages across selected datasets; construct interfaces, validate outputs, manage provenance and optional persistence | Delegates transformations to the engine |
| `data_preparation_engine.py` | Execute `Descriptor` and `Perturbator` operations with scopes and integration strategies | Operates exclusively on `DataInterface`; no source paths or storage logic |

**`DatasetCatalog` is optional:** applications using a single preconstructed `DataInterface` may invoke the engine directly. Source readers and catalog builders remain application-dependent; CSV/Parquet hierarchy discovery is one possible adapter, not a required source format.

### Processing Overview

```text
Application-specific Sources
           |
  Source access / discovery
           |
  DatasetCatalog (optional) ------ dataset-level attributes
           |
  PreparationPipeline
    |      |
    |      +-- DataInterface construction / validation
    |      |
    |      +-- DataPreparationEngine
    |            |-- Descriptor / Perturbator
    |            +-- Scope / Result integration
    |
    +-- Prepared datasets + transformation lineage
           |
  Persistence (optional, via abench.store)
           |
  DataLoader / ABDataExperiment
           |
 Learning / Inference / Contextual Evaluation
```

### Dataset Information vs. Sample Metadata

- **Dataset attributes** (`DatasetCatalog`) describe a collection: source, domain, acquisition, version, etc.
- **Sample metadata** (`DataInterface`) describe the samples and support contextual evaluation.
- **Transformation records** (`PreparationPipeline`) track operations, parameters, seeds, output references and nominal–perturbed correspondence.

Relevant dataset attributes may be **exposed as sample metadata explicitly**, without requiring physical duplication. Preparation must not overwrite source data implicitly; outputs may be in-memory, lazy or materialized, provided their provenance and reproducibility are maintained.

## 5. DataLoader and DataExperiment

`DataInterface` defines **sample structure and information access**; `DataLoader` handles **sample selection, batching and presentation** for learning, inference and evaluation.

A reusable `InterfaceDataLoader` uses an injectable `BatchFormatter`. The application template defines the standard Abench output:

```python
for ABdata, ABcontext, ABmetadata in loader:
    # ABdata: model inputs and targets
    # ABcontext: contextual information
    # ABmetadata: sample identity, provenance and annotations
    ...
```

Data, context and metadata must refer to the **same ordered sample IDs**, preserving native intra-sample information. Feature/target selection, scaling and windowing remain configurable. `ABDataExperiment` organizes training and evaluation loaders, folds and scenarios.

Existing loaders, scalers and `ABDataExperiment` implementations remain supported. Relocation or re-export under `abench.data_preparation` is a separate, compatibility-controlled change.

## 6. Directory Layout (Target)

```text
abench/data_preparation/         # Reusable contracts and mechanisms
  README.md
  __init__.py
  data_interface.py             # Contract, metadata model, Pandas reference adapter
  descriptor.py                 # Descriptor contract and default implementations
  perturbator.py                # Perturbator contract and default implementations
  strategies.py                 # Execution scopes and result integration
  data_preparation_engine.py    # Backend-independent transformation engine
  dataset_catalog.py            # Dataset identity, discovery and selection
  preparation_pipeline.py       # Dataset-level preparation orchestration
  data_loader.py                # Loader contract and default implementations

template/data_preparation/       # Application-specific extensions
  README.md
  custom_data_interface.py      # Sample construction and information mapping
  custom_descriptor.py          # Domain-specific enrichment
  custom_perturbator.py         # Domain-specific alterations
  custom_data_loader.py         # Selection and batch formatting
  exemple_data_preparation.py   # End-to-end workflow and usage

tests/                           # Contract, integration and compatibility tests
```

**Conventions:** reusable mechanisms live in Abench source; application-dependent logic stays in the template. All modules use `snake_case`. Source files are integrated into the existing Abench package without replacing it.

## 6. Template Example

```python
from template.data_preparation.dataInterface import build_data_interface
from template.data_preparation.Descriptor import enrich_group_context
from template.data_preparation.Perturbator import perturb_groups
from template.data_preparation.dataLoader import build_data_loader

source = build_data_interface(frame)  # sample_id, group_id, value
prepared, group_records = enrich_group_context(source)
altered = perturb_groups(prepared)
loader = build_data_loader(altered, name="evaluation", batch_size=32)
```

The example uses a **single DataFrame** with one sample per row, plus sidecar metadata containing per-step annotations. Descriptors and perturbations execute **per group** through the interface, without operating directly on `pd.DataFrame` in the template's computation logic.
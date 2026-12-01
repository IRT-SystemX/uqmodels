# Phase 1 — Data Preparation

[← Abench overview](../../README.md)

> **Status:** Architectural refactoring proposal. Contracts and module boundaries are targets; they are not yet fully integrated into Abench.

## Purpose and Scope

Transform application-specific data sources into **structured, accessible, and characterized datasets** for learning, inference, and contextual evaluation. This phase covers **sample definition and construction, information organization, enrichment, controlled alteration, and provenance**, independently of model-specific representations.

**DataSources are not standardized:** each application defines how its original data is accessed and how samples are identified.

### Methodological Alignment

**Methodological framing should guide technical development**, providing the basis to specify, justify, and constrain implementation choices according to the experiment's functional scope, domain characteristics, and risk-related scenarios.

## 1. Data Organization

Abench separates **original sources, information access, constructed datasets, and experimental loading**.

| Concept | Responsibility |
|---|---|
| `DataSource` | Immutable reference to original, application-specific data (files, databases, APIs, etc.). |
| `DataStorage` | Physical reading, writing, and persistence, including source-specific storage adapters. |
| `DataInterface` | Defines samples and their information; provides component-loading procedures, manipulation primitives, and application policies. |
| `Dataset` | Reproducibly constructed and harmonized artifact, with schema, sample identities, metadata, and provenance. |
| `DataLoader` | Selects and presents dataset information for learning, inference, and evaluation. |
| `Batch` | Materialized information for a selected set of samples. |

**Dataset construction** explicitly transforms one or more immutable `DataSources` into a `Dataset` through a configured preprocessing procedure. `DataInterface` governs *what* is accessible and *how* components are resolved or loaded; `DataStorage` performs the underlying physical I/O. A `DataInterface` need not materialize all components in memory.

### Sample Definition and Physical Storage

A sample is the **application-defined elementary unit of study**. Its identity and composition must be specified for each `DataSource`, independently of physical data layout.

For example, a time-series source may store long signals separately from a **sample index** describing windows or instants of interest:

```text
Sample index:  sample_id | series_id | start | end
Signal store:  series_id → complete time series
DataInterface: sample_id → selected signal components + context + metadata
```

Multiple samples may reference overlapping portions of the same underlying series. This does not require copying the signals. The relationship to source observations must remain traceable.

## 2. Core Information Model

`DataInterface` presents a unified logical view of all information associated with its samples, regardless of physical representation.

| Concept | Definition | Tabular example |
|---|---|---|
| `Sample` | Identifiable unit of study; may contain internal structure | Row or window stored as an object |
| `Information component` | Named scalar or structured information accessible by sample | Feature column or tensor |
| `Data` | Information describing the object under study | Signals, measurements |
| `Context` | Information describing operating or evaluation conditions | Scenario, environment |
| `Metadata` | Identity, provenance, annotations, and associated properties | Group ID, temporal annotations |
| `Sample group` | Samples sharing a property or explicit relation | Group defined by a label |

**Context is a semantic role**, not necessarily separate physical storage. It may be supplied by the source or derived by a `Descriptor`.

### Sample-Addressable Metadata

Metadata must remain **accessible by `sample_id`**, even when stored externally or defined at a different native granularity.

| Granularity | Example | Resolution for a sample |
|---|---|---|
| `collection` | Acquisition campaign | Shared value |
| `group` | Device configuration | Resolve through sample-to-group mapping |
| `sample` | Class, quality | Direct lookup |
| `intra_sample` | Per-timestep annotation | Structured value with native axis retained |

A `MetadataField` defines its name, native granularity, values, and optional alignment. **No implicit aggregation or scalar reduction** is applied to intra-sample metadata. Selection and transformation must preserve or explicitly update identity, alignment, and lineage.

## 3. DataInterface — Information Manipulation and Application Policies

`DataInterface` is the central abstraction for **information access, component loading, characterization support, and sample manipulation**. Its contract is independent of Pandas, NumPy, and any specific storage format. Specialized interfaces may expose domain-specific operations.

The provisional API groups operations by responsibility:

```python
# Identity, selection, and information access
sample_ids
select_samples(sample_ids)
get_components(names, role="data", sample_ids=None)
get_metadata(names, sample_ids=None)
describe_metadata(names)

# Immutable information modification
add_components(values, role="data")
update_components(values, role="data")
add_metadata(fields)
update_metadata(name, values)

# Application policies
iter_units(scope)                 # Global / Grouped / Sample
integrate_results(results, policy)  # Collect / Broadcast / Merge
```

**Component loading is part of the interface contract:** `get_components()` and `get_metadata()` must be capable of resolving the requested information, including through deferred or source-specific loading procedures. The concrete `DataInterface` determines component organization and access; `DataStorage` handles physical I/O. Read operations preserve requested sample order; modifications return a new logical interface without mutating the source.

### Execution and Result Policies

Execution and integration policies are **defined alongside `DataInterface`**, with backend-specific mechanisms delegated to concrete implementations such as `PandasDataInterface`.

| Dimension | Policy | Meaning |
|---|---|---|
| Execution | `GlobalScope` | Apply once over the selected collection |
| | `GroupedScope` | Apply once per group or contextual slice |
| | `SampleScope` | Apply independently to each sample |
| Integration | `Collect` | Preserve one result per execution unit, without modifying samples |
| | `Broadcast` | Associate a result with the corresponding samples |
| | `Merge` | Integrate explicitly keyed modifications |

Result integration must preserve sample correspondence and structured values. **Overlapping broadcasts require an explicit conflict/reduction policy**; the current identity-preserving `Merge` does not by itself support sample creation or deletion.

## 4. Operators and Data Preparation Engine

Operators define *what* is computed or transformed; application policies define *where* the operation runs and *how* outputs are incorporated.

| Operator | Methodological purpose | Typical effect |
|---|---|---|
| `Descriptor` | Characterize or enrich available information | Add features, context, or metadata |
| `Augmenter` | Generate synthetic samples to improve coverage **within the Operational Design Domain (ODD)** | Add derived samples with new identities |
| `Perturbator` | Introduce controlled alterations to probe critical conditions and **ODD boundaries** | Produce stressed variants or modified samples |

`Augmenter` and `Perturbator` may reuse transformation mechanisms, but they have **different experimental objectives**. Sample-generating operations require explicit new identities and lineage; identity-preserving operations must not silently change cardinality.

`data_preparation_engine.py` applies operators to a `DataInterface` according to its execution and integration policies. It is **independent of source discovery and persistence**.

## 5. Dataset Orchestration and Lifecycle

Dataset-level responsibilities are deliberately separated:

| Module | Responsibility |
|---|---|
| `dataset_catalog.py` | Discover, identify, describe, and select datasets or candidate sources |
| `preparation_pipeline.py` | Construct interfaces, chain preprocessing steps and variants, track lineage, and request optional persistence |
| `data_preparation_engine.py` | Execute descriptors, augmenters, and perturbators through `DataInterface` |

```text
Immutable DataSources
        │
        ▼
Sample definition + DataInterface + DataStorage
        │
        ▼
Dataset construction (explicit preprocessing)
        │
        ▼
Dataset ──> Dataset operations ──> Derived Dataset(s)
                  │
       Descriptor / Augmenter / Perturbator
                  │
                  ▼
           DataLoader + configuration
                  │
                  ▼
               Batches
                  │
                  ▼
      Learning / Inference / Evaluation
```

A dataset may be characterized or altered as a whole, producing persistent derivatives, or manipulated during experimental loading without changing the original artifact. **Operator implementations and application policies should be reusable at both levels**, subject to sample identity and lineage requirements.

Dataset-catalog attributes (source-level description) must not be confused with sample metadata (contextual evaluation). Dataset attributes may be exposed as sample-addressable metadata through an explicit alignment rule.

## 6. DataLoader and DataExperiment Boundary

`DataInterface` specifies **what a sample is and how its components are accessed**. `DataLoader` specifies **which samples are selected and how they are presented** to a component or evaluator.

The Abench-facing presentation remains:

```python
for ABdata, ABcontext, ABmetadata in loader:
    # Model inputs/targets, selected context, and aligned sample metadata
    ...
```

All outputs must correspond to the **same ordered sample identities**, preserving intra-sample metadata. The precise meaning of `SampleSet` and its interaction with DataLoader configurations are **deferred to the DataLoader refactoring**. Existing Abench loaders and `ABDataExperiment` are not replaced by this proposal.

## 7. Directory Layout (Target)

```text
abench/data_preparation/           # Reusable contracts and mechanisms
  README.md
  __init__.py
  data_interface.py              # Abstract access, metadata, and application policies
  pandas_interface.py            # Reference backend and concrete loading
  descriptor.py                  # Descriptor contract and defaults
  augmenter.py                   # Synthetic data generation contract
  perturbator.py                 # Controlled alteration contract
  data_preparation_engine.py     # Operator orchestration
  dataset_catalog.py             # Dataset discovery and selection
  preparation_pipeline.py        # Dataset construction and lifecycle
  data_loader.py                 # Loader contract and reusable mechanisms

template/data_preparation/        # Application-specific extensions
  README.md
  custom_data_interface.py       # Sample definition and source/component loading
  custom_descriptor.py           # Domain characterization
  custom_augmenter.py            # Synthetic sample generation (optional)
  custom_perturbator.py          # Stress conditions and alterations
  custom_data_loader.py          # Experimental selection and batch formatting
  exemple_data_preparation.py    # End-to-end illustrative workflow

tests/                            # Contract and compatibility tests
```

**Dependency direction:** the template imports source contracts; the Abench source never imports application modules. The names above describe the **target organization**, not a claim that all files already exist.

## 8. Refactoring and Open Decisions

- **Compatibility:** progressively redistribute functions from `abench.store.data_management` (source discovery, metadata filtering, enrichment, perturbations, multi-file execution), retaining compatibility wrappers until migration is complete.
- **Loading:** specify how a concrete interface resolves each information component through `DataStorage`, including lazy loading, caching, and missing-data behavior.
- **Alignment and provenance:** formalize validation for intra-sample axes, shared/overlapping source observations, and source-to-derived-sample lineage.
- **Structural transformations:** define how generated, dropped, split, and merged samples are identified and integrated; the current `Merge` handles identity-preserving updates only.
- **DataLoader:** defer `SampleSet` semantics, window construction policies, and experimental selection details to the dedicated design pass.

**Guiding principle:** keep original sources immutable, preserve access to sample information at its native resolution, and ensure that dataset construction and all derived variants remain reproducible and traceable.

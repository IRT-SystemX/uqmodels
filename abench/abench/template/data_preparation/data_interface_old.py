"""Backend-independent sample, component and metadata contracts.

A sample is the application's elementary unit of study (not necessarily a row).
Its metadata can have a finer native resolution than the sample itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Literal, Mapping, Protocol, Self, Sequence

SampleId = Hashable
InformationRole = Literal["data", "context"]
InformationSpace = Literal["data", "context", "metadata"]
MetadataGranularity = Literal["collection", "group", "sample", "intra_sample"]
MetadataResolution = Literal["native", "sample"]


@dataclass(frozen=True)
class MetadataField:
    """Metadata values and their native granularity.

    For 'sample' or 'intra_sample', values are keyed by sample ID. For 'group',
    values are keyed by a group identifier; alignment names a sample-aligned
    field using 'metadata.<name>', 'data.<name>' or 'context.<name>'. For
    'collection', values hold a single object.

    'intra_sample' values can be arrays, time series, mappings or other
    application-specific structures. alignment optionally documents their
    internal axis (e.g. 'timestep'); no implicit aggregation is performed.
    """

    name: str
    granularity: MetadataGranularity
    values: Any
    alignment: str | None = None


class DataInterface(Protocol):
    """Read, enrich and transform a collection of application-defined samples.

    Invariants:
    - Sample IDs are unique and stable during ordinary transformations.
    - Read operations preserve requested sample order.
    - Returned objects do not mutate their source.
    - Every metadata field can be resolved for each selected sample.
    - Native intra-sample metadata remains structured (never forced to scalar).
    - Components and metadata may be stored together or separately.
    """

    @property
    def sample_ids(self) -> tuple[SampleId, ...]: ...

    def component_names(self, *, role: InformationRole = "data") -> tuple[str, ...]: ...

    def get_component(
        self, name: str, *, sample_ids: Sequence[SampleId] | None = None,
        role: InformationRole = "data",
    ) -> tuple[Any, ...]: ...

    def get_components(
        self, names: Sequence[str], *, sample_ids: Sequence[SampleId] | None = None,
        role: InformationRole = "data",
    ) -> Mapping[str, tuple[Any, ...]]: ...

    def with_components(
        self, values: Mapping[str, Mapping[SampleId, Any]], *,
        role: InformationRole = "context", overwrite: bool = False,
    ) -> Self: ...

    def get_metadata(
        self, names: Sequence[str], *, sample_ids: Sequence[SampleId] | None = None,
        resolution: MetadataResolution = "sample",
    ) -> Mapping[str, Mapping[SampleId, Any]] | Mapping[str, MetadataField]: ...

    def with_metadata(
        self, values: Mapping[str, Any], *,
        granularity: MetadataGranularity = "sample", alignment: str | None = None,
        overwrite: bool = False,
    ) -> Self: ...

    def get_context(
        self, names: Sequence[str], *, sample_ids: Sequence[SampleId] | None = None,
    ) -> Mapping[str, tuple[Any, ...]]: ...

    def select_samples(self, sample_ids: Sequence[SampleId]) -> Self: ...

    def group_samples(
        self, name: str, *, role: InformationSpace = "metadata",
    ) -> Iterable[tuple[Hashable, Self]]: ...

    def replace_samples(self, updated: Self) -> Self: ...

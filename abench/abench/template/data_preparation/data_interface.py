"""Sample-centric data contract and generic application policies.

Purpose
-------
Define what a sample exposes (data, context, metadata) and how operations
address samples, independently of the physical representation.

Information manipulation
------------------------
- Stable sample identities and ordered selection.
- Read / add / update information components and sample-addressable metadata.
- Preserve native metadata granularity (collection, group, sample, intra-sample).

Application policies
--------------------
- Execution: GlobalScope, GroupedScope, SampleScope.
- Integration: Collect (retain unit results), Broadcast (attach to samples),
  Merge (apply explicit, identity-preserving perturbation patches).
- Generic policies compose DataInterface primitives; no Pandas/NumPy dependency.

Invariants / boundaries
-----------------------
- Every requested value remains aligned with its sample ID.
- Reads and writes protect the source from mutation; additions never overwrite.
- Grouping and broadcast do not silently reduce structured information.
- Merge only updates existing fields; structural sample changes require a
  separate lineage-aware contract.
- Source discovery, persistence, model batching and transformation workflows
  belong to other modules. Concrete storage/indexing belongs to backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable, Literal, Mapping, Protocol, Self, Sequence

SampleId = Hashable
InformationRole = Literal["data", "context"]
InformationSpace = Literal["data", "context", "metadata"]
MetadataGranularity = Literal["collection", "group", "sample", "intra_sample"]


@dataclass(frozen=True)
class MetadataField:
    """Define metadata values, native granularity and optional alignment.

    Sample and intra-sample values are keyed by sample ID. Group values are
    keyed by group ID, with alignment such as ``metadata.group_id``.
    Collection values are shared. Intra-sample axes are application-defined.
    """

    name: str
    granularity: MetadataGranularity
    values: Any
    alignment: str | None = None


@dataclass(frozen=True)
class MetadataSpec:
    """Describe a metadata field without exposing its values."""

    granularity: MetadataGranularity
    alignment: str | None = None


@dataclass(frozen=True)
class ExecutionUnit:
    """An execution unit retaining its member sample identifiers."""

    unit_id: Hashable
    sample_ids: tuple[SampleId, ...]
    data: DataInterface


class ExecutionScope(Protocol):
    """Build execution units using backend-independent data operations."""

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]: ...


@dataclass(frozen=True)
class GlobalScope:
    """Run an operation once on the selected sample collection."""

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]:
        yield ExecutionUnit("__all__", data.sample_ids, data)


@dataclass(frozen=True)
class GroupedScope:
    """Run an operation per group defined by a sample-accessible field."""

    by: str
    role: InformationSpace = "metadata"

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]:
        for group_id, subset in data.group_samples(self.by, role=self.role):
            yield ExecutionUnit(group_id, subset.sample_ids, subset)


@dataclass(frozen=True)
class SampleScope:
    """Run an operation independently for each elementary sample."""

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]:
        for sample_id in data.sample_ids:
            yield ExecutionUnit(
                sample_id, (sample_id,), data.select_samples((sample_id,))
            )


@dataclass(frozen=True)
class UnitValue:
    """One descriptor value with execution-unit provenance."""

    unit_id: Hashable
    sample_ids: tuple[SampleId, ...]
    value: Any


@dataclass(frozen=True)
class DescriptorResult:
    """Named descriptor values produced over execution units."""

    name: str
    values: tuple[UnitValue, ...]


@dataclass(frozen=True)
class UnitPatch:
    """Explicit updates for a set of existing samples.

    Only fields already present in DataInterface can be updated. Every updated
    sample ID must appear in ``sample_ids``; no automatic diff is inferred.
    """

    unit_id: Hashable
    sample_ids: tuple[SampleId, ...]
    data_updates: Mapping[str, Mapping[SampleId, Any]] = field(default_factory=dict)
    context_updates: Mapping[str, Mapping[SampleId, Any]] = field(default_factory=dict)
    metadata_updates: Mapping[str, Mapping[SampleId, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Collect:
    """Retain descriptor outputs by execution unit; no data mutation."""


@dataclass(frozen=True)
class Broadcast:
    """Attach descriptor values to every sample in their execution units."""

    target: Literal["context", "metadata"] = "context"
    operation: Literal["add", "update"] = "add"


@dataclass(frozen=True)
class Merge:
    """Apply disjoint identity-preserving perturbation patches."""


IntegrationPolicy = Collect | Broadcast | Merge


class DataInterface(ABC):
    """Information access plus backend-independent application policies.

    Concrete adapters implement information primitives. This base class
    provides sample grouping, execution scopes and result integration.
    Write operations return a new interface and never mutate their source.
    """

    @property
    @abstractmethod
    def sample_ids(self) -> tuple[SampleId, ...]:
        """Return unique sample identifiers in collection order."""

    @abstractmethod
    def select_samples(self, sample_ids: Sequence[SampleId]) -> Self:
        """Return a sample subset in requested order."""

    @abstractmethod
    def get_components(
        self,
        names: Sequence[str],
        *,
        role: InformationRole = "data",
        sample_ids: Sequence[SampleId] | None = None,
    ) -> Mapping[str, Mapping[SampleId, Any]]:
        """Read sample-addressable information components."""

    @abstractmethod
    def add_components(
        self,
        values: Mapping[str, Mapping[SampleId, Any]],
        *,
        role: InformationRole = "data",
    ) -> Self:
        """Add new complete components; reject existing names."""

    @abstractmethod
    def update_components(
        self,
        values: Mapping[str, Mapping[SampleId, Any]],
        *,
        role: InformationRole = "data",
    ) -> Self:
        """Update existing components for explicitly selected samples."""

    @abstractmethod
    def get_metadata(
        self,
        names: Sequence[str],
        *,
        sample_ids: Sequence[SampleId] | None = None,
    ) -> Mapping[str, Mapping[SampleId, Any]]:
        """Resolve metadata by sample ID, retaining native value structures."""

    @abstractmethod
    def describe_metadata(
        self, names: Sequence[str]
    ) -> Mapping[str, MetadataSpec]:
        """Report metadata granularity and alignment without values."""

    @abstractmethod
    def add_metadata(self, fields: Sequence[MetadataField]) -> Self:
        """Add full metadata fields; reject existing names."""

    @abstractmethod
    def update_metadata(
        self, name: str, values: Mapping[SampleId, Any]
    ) -> Self:
        """Update existing sample- or intra-sample-level metadata."""

    def group_samples(
        self,
        name: str,
        *,
        role: InformationSpace = "metadata",
    ) -> Iterable[tuple[Hashable, Self]]:
        """Partition samples by one scalar, hashable information field.

        Grouping order follows first occurrence in the sample collection.
        Groups do not overlap; richer relational scopes can be added later.
        """
        if role == "metadata":
            keys = self.get_metadata((name,))[name]
        elif role in ("data", "context"):
            keys = self.get_components((name,), role=role)[name]
        else:
            raise ValueError(f"Unknown information space: {role!r}")

        groups: dict[Hashable, list[SampleId]] = {}
        for sample_id in self.sample_ids:
            key = keys[sample_id]
            try:
                hash(key)
                # Detect None/NaN/Pandas NA without importing a backend.
                if key is None or bool(key != key):
                    raise ValueError("Missing group identifier")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid group identifier for sample {sample_id!r}"
                ) from exc
            groups.setdefault(key, []).append(sample_id)

        for group_id, sample_ids in groups.items():
            yield group_id, self.select_samples(sample_ids)

    def iter_units(self, scope: ExecutionScope) -> Iterable[ExecutionUnit]:
        """Resolve an application scope using interface primitives."""
        return scope.select(self)

    def integrate_results(
        self,
        results: DescriptorResult | Sequence[UnitPatch],
        policy: IntegrationPolicy,
    ) -> Self | tuple[UnitValue, ...]:
        """Apply an explicit integration policy to descriptor/patch outputs."""
        if isinstance(policy, Collect):
            if not isinstance(results, DescriptorResult):
                raise TypeError("Collect requires DescriptorResult")
            return tuple(deepcopy(item) for item in results.values)
        if isinstance(policy, Broadcast):
            if not isinstance(results, DescriptorResult):
                raise TypeError("Broadcast requires DescriptorResult")
            return self._broadcast(results, policy)
        if isinstance(policy, Merge):
            if isinstance(results, DescriptorResult):
                raise TypeError("Merge requires a sequence of UnitPatch")
            return self._merge(results)
        raise ValueError(f"Unknown integration policy: {policy!r}")

    def _broadcast(self, result: DescriptorResult, policy: Broadcast) -> Self:
        """Require exactly one descriptor value per selected sample."""
        if policy.target not in ("context", "metadata"):
            raise ValueError(f"Unknown broadcast target: {policy.target!r}")
        if policy.operation not in ("add", "update"):
            raise ValueError(f"Unknown broadcast operation: {policy.operation!r}")
        values: dict[SampleId, Any] = {}
        allowed = set(self.sample_ids)
        for unit in result.values:
            for sample_id in unit.sample_ids:
                if sample_id not in allowed:
                    raise KeyError(f"Unknown broadcast sample ID: {sample_id!r}")
                if sample_id in values:
                    raise ValueError(f"Ambiguous broadcast for sample {sample_id!r}")
                values[sample_id] = deepcopy(unit.value)
        if set(values) != allowed:
            raise ValueError("Broadcast must cover each sample exactly once")
        if policy.target == "context":
            operation = (
                self.add_components if policy.operation == "add"
                else self.update_components
            )
            return operation({result.name: values}, role="context")
        if policy.target == "metadata":
            if policy.operation == "add":
                return self.add_metadata((MetadataField(result.name, "sample", values),))
            return self.update_metadata(result.name, values)
        raise ValueError(f"Unknown broadcast target: {policy.target!r}")

    def _merge(self, patches: Sequence[UnitPatch]) -> Self:
        """Merge disjoint patches without inferring field-level differences."""
        allowed = set(self.sample_ids)
        covered: set[SampleId] = set()
        data_updates: dict[str, dict[SampleId, Any]] = {}
        context_updates: dict[str, dict[SampleId, Any]] = {}
        metadata_updates: dict[str, dict[SampleId, Any]] = {}

        for patch in patches:
            if len(set(patch.sample_ids)) != len(patch.sample_ids):
                raise ValueError("Repeated IDs inside a perturbation patch")
            unit_ids = set(patch.sample_ids)
            if not unit_ids.issubset(allowed):
                raise KeyError("Perturbation patch contains unknown samples")
            if unit_ids & covered:
                raise ValueError("Overlapping perturbation units require a merge rule")
            covered.update(unit_ids)
            for source, destination in (
                (patch.data_updates, data_updates),
                (patch.context_updates, context_updates),
                (patch.metadata_updates, metadata_updates),
            ):
                for name, changes in source.items():
                    if not set(changes).issubset(unit_ids):
                        raise ValueError(
                            f"Patch {patch.unit_id!r} updates samples outside its unit"
                        )
                    destination.setdefault(name, {}).update(deepcopy(dict(changes)))

        updated: DataInterface = self
        if data_updates:
            updated = updated.update_components(data_updates, role="data")
        if context_updates:
            updated = updated.update_components(context_updates, role="context")
        for name, changes in metadata_updates.items():
            updated = updated.update_metadata(name, changes)
        return updated

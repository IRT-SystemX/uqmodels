"""Execution scopes and result projections, independent of data backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Literal, Protocol

from .data_interface import DataInterface, InformationSpace, SampleId


@dataclass(frozen=True)
class ExecutionUnit:
    """An execution unit with explicit sample lineage."""

    unit_id: Hashable
    sample_ids: tuple[SampleId, ...]
    data: DataInterface


class ExecutionScope(Protocol):
    """Select execution units independently of descriptor calculations."""

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]: ...


@dataclass(frozen=True)
class GlobalScope:
    """Execute once over the complete selected sample collection."""

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]:
        yield ExecutionUnit("__all__", data.sample_ids, data)


@dataclass(frozen=True)
class GroupedScope:
    """Execute once per group defined by a scalar sample-accessible field."""

    by: str
    role: InformationSpace = "metadata"

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]:
        for key, group in data.group_samples(self.by, role=self.role):
            yield ExecutionUnit(key, group.sample_ids, group)


@dataclass(frozen=True)
class SampleScope:
    """Execute once per sample, whatever its internal representation."""

    def select(self, data: DataInterface) -> Iterable[ExecutionUnit]:
        for sample_id in data.sample_ids:
            yield ExecutionUnit(sample_id, (sample_id,), data.select_samples([sample_id]))


@dataclass(frozen=True)
class UnitValue:
    """Computed output attached to an execution unit."""

    unit_id: Hashable
    sample_ids: tuple[SampleId, ...]
    value: Any


@dataclass(frozen=True)
class DescriptorResult:
    """Descriptor results before an explicit materialization strategy."""

    name: str
    values: tuple[UnitValue, ...]


def aggregate_results(result: DescriptorResult) -> list[dict[str, Any]]:
    """Keep one structured result per execution unit (no broadcasting)."""
    return [
        {"unit_id": item.unit_id, "sample_ids": item.sample_ids, "value": item.value}
        for item in result.values
    ]


def broadcast_results(
    data: DataInterface,
    result: DescriptorResult,
    *,
    target: Literal["context", "metadata"] = "context",
    overwrite: bool = False,
) -> DataInterface:
    """Attach unit results to samples; reject uncovered or overlapping units.

    Structured values remain structured when projected to samples. A reduction
    policy must be specified separately if execution units overlap.
    """
    values: dict[SampleId, Any] = {}
    for item in result.values:
        for sample_id in item.sample_ids:
            if sample_id in values:
                raise ValueError(f"Ambiguous broadcast: sample {sample_id!r} appears twice")
            values[sample_id] = item.value

    if set(values) != set(data.sample_ids):
        raise ValueError("Broadcast requires exactly one result for every sample")

    if target == "context":
        return data.with_components({result.name: values}, role="context", overwrite=overwrite)
    if target == "metadata":
        return data.with_metadata(
            {result.name: values}, granularity="sample", overwrite=overwrite
        )
    raise ValueError(f"Unknown broadcast target: {target!r}")

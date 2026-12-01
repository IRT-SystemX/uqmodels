"""Perturbator contract and explicitly scoped transformations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from .data_interface import DataInterface
from .strategies import ExecutionScope, GlobalScope


class Perturbator(Protocol):
    """Modify selected samples, preserving identity and schema by default."""

    def apply(self, data: DataInterface) -> DataInterface: ...


@dataclass(frozen=True)
class CallablePerturbator:
    """Wrap a DataInterface-aware transformation function."""

    func: Callable[[DataInterface], DataInterface]

    def apply(self, data: DataInterface) -> DataInterface:
        return self.func(data)


def apply_perturbator(
    data: DataInterface,
    perturbator: Perturbator,
    scope: ExecutionScope | None = None,
) -> DataInterface:
    """Apply a perturbation on disjoint units, merging updates by sample ID.

    Structural perturbations and overlapping units require separate explicit
    reconciliation policies and are deliberately not implicit here.
    """
    scope = scope if scope is not None else GlobalScope()
    result = data
    seen = set()
    for unit in scope.select(data):
        overlap = seen.intersection(unit.sample_ids)
        if overlap:
            raise ValueError(f"Overlapping perturbation units: {sorted(map(repr, overlap))}")
        if len(unit.sample_ids) != len(set(unit.sample_ids)):
            raise ValueError("Duplicate sample IDs in perturbation unit")
        if not set(unit.sample_ids).issubset(data.sample_ids):
            raise ValueError("Perturbation unit includes unknown sample IDs")
        seen.update(unit.sample_ids)
        try:
            updated = perturbator.apply(unit.data)
        except Exception as exc:
            raise RuntimeError(
                f"Perturbator failed on unit {unit.unit_id!r}"
            ) from exc
        if updated.sample_ids != unit.sample_ids:
            raise ValueError("Perturbation changed sample IDs or their order")
        result = result.replace_samples(updated)

    if seen != set(data.sample_ids):
        raise ValueError("Perturbation scope must cover every selected sample")
    return result

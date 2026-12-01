"""Descriptor contract and domain-independent execution orchestration."""


from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .data_interface import DataInterface
from .strategies import DescriptorResult, ExecutionScope, UnitValue


class Descriptor(Protocol):
    """Compute information from a collection of selected samples."""

    def compute(self, data: DataInterface) -> Any: ...


@dataclass(frozen=True)
class CallableDescriptor:
    """Adapt an existing DataInterface-aware function without subclassing."""

    func: Callable[[DataInterface], Any]

    def compute(self, data: DataInterface) -> Any:
        return self.func(data)


def evaluate_descriptor(
    data: DataInterface,
    descriptor: Descriptor,
    scope: ExecutionScope,
    *,
    name: str,
) -> DescriptorResult:
    """Compute a descriptor globally, by group, or for each sample."""
    values = []
    for unit in scope.select(data):
        try:
            computed = descriptor.compute(unit.data)
        except Exception as exc:
            raise RuntimeError(
                f"Descriptor {name!r} failed on unit {unit.unit_id!r}"
            ) from exc
        values.append(UnitValue(unit.unit_id, unit.sample_ids, computed))
    return DescriptorResult(name=name, values=tuple(values))

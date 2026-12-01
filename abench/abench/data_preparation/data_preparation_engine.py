"""Backend-independent execution of descriptor and perturbation steps.

The engine operates exclusively on DataInterface. It does not discover,
load, save, or partition datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence, TypeAlias

from .data_interface import DataInterface
from .descriptor import Descriptor, evaluate_descriptor
from .perturbator import Perturbator, apply_perturbator
from .strategies import (
    ExecutionScope,
    GlobalScope,
    aggregate_results,
    broadcast_results,
)


@dataclass(frozen=True)
class DescriptorStep:
    """Configure where a descriptor runs and how results are integrated."""

    name: str
    descriptor: Descriptor
    scope: ExecutionScope = field(default_factory=GlobalScope)
    integration: Literal["aggregate", "broadcast"] = "broadcast"
    target: Literal["context", "metadata"] = "context"
    overwrite: bool = False
    parameters: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = None


@dataclass(frozen=True)
class PerturbationStep:
    """Configure a controlled, identity-preserving sample alteration."""

    name: str
    perturbator: Perturbator
    scope: ExecutionScope = field(default_factory=GlobalScope)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = None


PreparationStep: TypeAlias = DescriptorStep | PerturbationStep


@dataclass(frozen=True)
class OperationTrace:
    """Minimal provenance for an executed preparation operation."""

    name: str
    kind: Literal["descriptor", "perturbation"]
    scope: str
    integration: str
    parameters: Mapping[str, Any]
    seed: int | None


@dataclass(frozen=True)
class EngineResult:
    """Prepared samples, non-broadcast descriptor results, and execution trace."""

    data: DataInterface
    aggregates: Mapping[str, list[dict[str, Any]]]
    trace: tuple[OperationTrace, ...]


class DataPreparationEngine:
    """Apply ordered preparation steps to a sample collection."""

    def run(
        self,
        data: DataInterface,
        steps: Sequence[PreparationStep],
    ) -> EngineResult:
        """Execute steps without mutating the input interface."""
        expected_ids = tuple(data.sample_ids)
        current = data
        aggregates: dict[str, list[dict[str, Any]]] = {}
        trace: list[OperationTrace] = []

        for step in steps:
            if not step.name:
                raise ValueError("Preparation step name cannot be empty")
            try:
                if isinstance(step, DescriptorStep):
                    computed = evaluate_descriptor(
                        current, step.descriptor, step.scope, name=step.name
                    )
                    if step.integration == "aggregate":
                        if step.name in aggregates:
                            raise ValueError(f"Duplicate aggregate name: {step.name!r}")
                        aggregates[step.name] = aggregate_results(computed)
                    elif step.integration == "broadcast":
                        current = broadcast_results(
                            current, computed,
                            target=step.target, overwrite=step.overwrite,
                        )
                    else:
                        raise ValueError(f"Unknown integration: {step.integration!r}")
                    kind = "descriptor"
                    integration = step.integration

                elif isinstance(step, PerturbationStep):
                    current = apply_perturbator(
                        current, step.perturbator, scope=step.scope
                    )
                    kind = "perturbation"
                    integration = "replace"
                else:
                    raise TypeError(f"Unsupported preparation step: {type(step).__name__}")
            except Exception as exc:
                raise RuntimeError(f"Preparation step {step.name!r} failed") from exc

            if tuple(current.sample_ids) != expected_ids:
                raise ValueError(
                    f"Step {step.name!r} changed sample identity or order; "
                    "structural operations require an explicit lineage policy"
                )

            trace.append(OperationTrace(
                name=step.name,
                kind=kind,
                scope=type(step.scope).__name__,
                integration=integration,
                parameters=dict(step.parameters),
                seed=step.seed,
            ))

        return EngineResult(current, aggregates, tuple(trace))

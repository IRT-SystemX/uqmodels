"""
Statistical operators and requests
==================================

Provides a unified interface for statistical computations through
a collect-reduce-finalize mechanism.

Responsibilities
----------------
- Define composable statistical operators.
- Bind operators to named population variables.
- Wrap existing statistical functions and evaluation metrics.
- Support value-based and summary-based computation strategies.

Statistical operators are independent of population representations,
contextual constraints and hierarchical analysis structures.
"""

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# ============================================================
# Statistical operator
# ============================================================

@dataclass(frozen=True)
class StatisticalOperator:
    """Define a composable statistical computation."""

    collect: Callable[..., Any]
    reduce: Callable[[Iterable[Any]], Any]
    finalize: Callable[[Any], Any]

    def __post_init__(self):
        for name in ("collect", "reduce", "finalize"):
            if not callable(getattr(self, name)):
                raise TypeError(f"{name!r} must be callable.")
            
# ============================================================
# Statistical request
# ============================================================

@dataclass(frozen=True)
class StatisticalRequest:
    """Bind a statistical operator to named input variables."""

    operator: StatisticalOperator
    inputs: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.operator, StatisticalOperator):
            raise TypeError("Invalid statistical operator.")

        if isinstance(self.inputs, str):
            raise TypeError("Inputs must be a sequence of names.")

        inputs = tuple(self.inputs)

        if not all(isinstance(key, str) for key in inputs):
            raise TypeError("Input names must be strings.")

        object.__setattr__(self, "inputs", inputs)
        
# ============================================================
# Value-based reduction
# ============================================================

def reduce_values(states: Iterable[Any]) -> Any:
    """Recursively concatenate aligned value-based states."""

    states = list(states)

    if not states:
        raise ValueError("Cannot reduce an empty state collection.")

    first = states[0]

    if not all(type(state) is type(first) for state in states):
        raise TypeError("Incompatible state types.")

    # NumPy arrays
    if isinstance(first, np.ndarray):
        return np.concatenate(states, axis=0)

    # Pandas containers
    if isinstance(first, (pd.Series, pd.DataFrame)):

        if isinstance(first, pd.DataFrame):
            if not all(s.columns.equals(first.columns) for s in states):
                raise ValueError("Incompatible DataFrame columns.")

        return pd.concat(states, axis=0, ignore_index=True)

    # Lists of samples
    if isinstance(first, list):
        return [
            sample
            for state in states
            for sample in state
        ]

    # Structured positional arguments
    if isinstance(first, tuple):
        if not all(len(s) == len(first) for s in states):
            raise ValueError("Incompatible tuple structures.")

        return tuple(
            reduce_values(items)
            for items in zip(*states)
        )

    # Structured named values
    if isinstance(first, dict):
        if not all(s.keys() == first.keys() for s in states):
            raise ValueError("Incompatible dictionary structures.")

        return {
            key: reduce_values([s[key] for s in states])
            for key in first
        }

    raise TypeError(
        f"Unsupported state type: {type(first).__name__}."
    )
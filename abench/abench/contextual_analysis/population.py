"""
Population representation and manipulation
==========================================

Provides a lightweight intermediate representation of statistical
populations through named variables aligned along a common sample axis.

Responsibilities
----------------
- Represent and validate aligned statistical variables.
- Access and project population variables.
- Select subsets of statistical units.
- Concatenate compatible populations.

Supported variable containers
-----------------------------
- NumPy arrays.
- Pandas Series and DataFrames.
- Lists of samples, including variable-length arrays.

This module is independent of statistical operators, contextual
constraints, partitioning strategies and analysis structures.
"""

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# ============================================================
# Population validation
# ============================================================

SUPPORTED_TYPES = (
    np.ndarray,
    pd.Series,
    pd.DataFrame,
    list,
)

def validate_population(
    variables: Mapping[str, Any],
    size: int | None = None,
) -> int:
    """Validate variable containers and sample-axis alignment."""

    if size is not None:
        if not isinstance(size, (int, np.integer)) or size < 0:
            raise ValueError("Population size must be a non-negative integer.")

    for key, values in variables.items():

        if not isinstance(key, str):
            raise TypeError("Variable names must be strings.")

        if not isinstance(values, SUPPORTED_TYPES):
            raise TypeError(
                f"Unsupported container for variable {key!r}: "
                f"{type(values).__name__}."
            )

        if isinstance(values, np.ndarray) and values.ndim == 0:
            raise ValueError(
                f"Variable {key!r} must have a sample axis."
            )

        n_samples = len(values)

        if size is None:
            size = n_samples

        elif n_samples != size:
            raise ValueError(
                f"Variable {key!r} contains {n_samples} samples; "
                f"expected {size}."
            )

    if size is None:
        raise ValueError(
            "Population size must be specified for empty variable mappings."
        )

    return int(size)

# ============================================================
# Population representation
# ============================================================

@dataclass(frozen=True)
class Population:
    """Collection of variables aligned along a common sample axis."""

    variables: Mapping[str, Any]
    size: int | None = None

    def __post_init__(self):
        variables = dict(self.variables)

        size = validate_population(variables, self.size)

        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "size", size)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: str) -> Any:
        return self.variables[key]

    @property
    def keys(self) -> tuple[str, ...]:
        """Return available variable names."""
        return tuple(self.variables)
    
# ============================================================
# Population selection
# ============================================================

def select(
    population: Population,
    mask: np.ndarray | Sequence,
) -> Population:
    """Select statistical units using a boolean mask or indices."""

    mask = np.asarray(mask)

    if mask.ndim != 1:
        raise ValueError("Selection mask must be one-dimensional.")

    if mask.dtype == bool:
        if len(mask) != len(population):
            raise ValueError("Boolean mask size mismatch.")

        indices = np.flatnonzero(mask)

    elif np.issubdtype(mask.dtype, np.integer):
        indices = mask

        if np.any(indices < 0) or np.any(indices >= len(population)):
            raise IndexError("Selection indices are out of bounds.")

    else:
        raise TypeError("Expected boolean mask or integer indices.")

    return Population(
        variables={
            key: _select_values(values, indices)
            for key, values in population.variables.items()
        },
        size=len(indices),
    )

def _select_values(values: Any, indices: np.ndarray) -> Any:
    """Select samples while preserving the container type."""

    if isinstance(values, np.ndarray):
        return values[indices]

    if isinstance(values, (pd.Series, pd.DataFrame)):
        return values.iloc[indices]

    if isinstance(values, list):
        return [values[i] for i in indices]

    raise TypeError(f"Unsupported container: {type(values)}")

# ============================================================
# Population projection
# ============================================================

def project(
    population: Population,
    keys: Sequence[str],
) -> Population:
    """Select a subset of population variables."""

    return Population(
        variables={
            key: population[key]
            for key in keys
        },
        size=len(population),
    )

# ============================================================
# Population concatenation
# ============================================================

def concat(
    populations: Iterable[Population],
) -> Population:
    """Concatenate compatible populations along the sample axis."""

    populations = list(populations)

    if not populations:
        raise ValueError("At least one population is required.")

    keys = populations[0].keys
    reference_keys = set(keys)

    for population in populations:
        if set(population.keys) != reference_keys:
            raise ValueError("Incompatible population variables.")

    return Population(
        variables={
            key: _concat_values([
                population[key]
                for population in populations
            ])
            for key in keys
        },
        size=sum(len(p) for p in populations),
    )


def _concat_values(values: Sequence[Any]) -> Any:
    """Concatenate homogeneous variable containers."""

    first = values[0]

    if not all(type(v) is type(first) for v in values):
        raise TypeError("Incompatible variable container types.")

    if isinstance(first, np.ndarray):
        return np.concatenate(values, axis=0)

    if isinstance(first, pd.DataFrame):

        if not all(v.columns.equals(first.columns) for v in values):
            raise ValueError("Incompatible DataFrame columns.")

        return pd.concat(values, axis=0, ignore_index=True)

    if isinstance(first, pd.Series):
        return pd.concat(values, axis=0, ignore_index=True)

    if isinstance(first, list):
        return [sample for batch in values for sample in batch]

    raise TypeError(f"Unsupported container: {type(first)}")

# ============================================================
# Population adapters
# ============================================================

def from_dataframe(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> Population:
    """Build a population from DataFrame columns."""

    columns = df.columns if columns is None else columns

    return Population(
        variables={
            key: df[key].to_numpy()
            for key in columns
        },
        size=len(df),
    )


def from_array(
    array: np.ndarray,
    columns: Sequence[str],
) -> Population:
    """Build a population from a named two-dimensional array."""

    if array.ndim != 2:
        raise ValueError("Expected a two-dimensional array.")

    if array.shape[1] != len(columns):
        raise ValueError("Column count mismatch.")

    if len(set(columns)) != len(columns):
        raise ValueError("Column names must be unique.")

    return Population(
        variables={
            key: array[:, i]
            for i, key in enumerate(columns)
        },
        size=len(array),
    )
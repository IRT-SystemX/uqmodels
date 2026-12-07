"""Core multi-task learning contracts and workflow construction.

Defines model-agnostic abstractions for specifying learning tasks,
preparing task-specific datasets and composing coordinated workflows.

Core components
---------------
- Task specification: define input and target selections.
- Task representations: hold prepared datasets, predictions and context.
- Data manipulation: resolve selections and assemble estimator datasets.
- Task processing: define preprocessing and postprocessing interfaces.
- Task building: compose processing and estimator configurations.

Conventions
-----------
- Each task has a unique name and non-empty input and target selections.
- Selections identify a source, an optional segment and optional features.
- Task datasets and predictions are indexed by task name.
- Representation context is propagated from preprocessing to postprocessing.
- Data assembly preserves selection order and the leading sample axis.
- Task-specific representation and prediction formats remain unrestricted.

Integration
-----------
Extends UQModels Processor and Preprocessor interfaces.
Provides generic contracts for task-specific workflow implementations.
Estimator instantiation, execution and persistence remain delegated
to the UQModel wrapper.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from uqmodels.processing import Processor
from uqmodels.preprocessing.Preprocessor import Preprocessor


# ---------------------------------------------------------------------------
# 1. Task specification — Define learning relationships
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Selection:
    """Select data from a named representation.

        Conventions:
            segment=None: select the source directly.
            features=None: retain all features.
            Feature indices refer to the last array axis.
    """

    source: str = "X"
    segment: str | None = None
    features: tuple[int, ...] | None = None


@dataclass(frozen=True)
class TaskSpec:
    """Define a learning relationship between inputs and targets."""

    name: str
    inputs: tuple[Selection, ...]
    targets: tuple[Selection, ...]


def validate_tasks(tasks: Sequence[TaskSpec]) -> None:
    """Validate a collection of task specifications."""
    if not tasks:
        raise ValueError("At least one task is required.")

    if len({task.name for task in tasks}) != len(tasks):
        raise ValueError("Task names must be unique.")

    for task in tasks:
        if not task.name or not task.inputs or not task.targets:
            raise ValueError(f"Invalid task specification: {task.name}")


# ---------------------------------------------------------------------------
# 2. Task representation — Hold instantiated datasets and provenance
# ---------------------------------------------------------------------------

@dataclass
class TaskBatch:
    """Hold task specifications, prepared datasets and representation context."""

    tasks: tuple[TaskSpec, ...]
    inputs: Mapping[str, Any]
    targets: Mapping[str, Any]
    context: Any = None

@dataclass
class TaskOutput:
    """Hold task predictions and their associated representation context."""

    batch: TaskBatch
    predictions: Mapping[str, Any]

# ---------------------------------------------------------------------------
# 3. Task data manipulation — Select and assemble task-specific datasets
# ---------------------------------------------------------------------------

def select_data(
    representations: Mapping[str, Any],
    selection: Selection,
    ) -> np.ndarray:
    """Resolve a selection within named representations."""
    values = representations[selection.source]

    if selection.segment is not None:
        values = values[selection.segment]

    if selection.features is not None:
        features = selection.features

        if (
            len(set(features)) != len(features)
            or any(i < 0 or i >= values.shape[-1] for i in features)
        ):
            raise ValueError(f"Invalid feature selection: {features}")

        values = values[..., list(features)]

    return values


def assemble_data(
    representations: Mapping[str, Any],
    selections: Sequence[Selection],
    ) -> np.ndarray:
    """Flatten and concatenate selections along the feature axis."""

    arrays = [
        select_data(representations, selection)
        for selection in selections
    ]

    flattened = [
        array.reshape(len(array), -1)
        for array in arrays
    ]

    return np.concatenate(flattened, axis=1)
# ---------------------------------------------------------------------------
# 4. Task processing — Prepare datasets and process model outputs
# ---------------------------------------------------------------------------

class TaskPreprocessor(Preprocessor):
    """Prepare datasets for multiple learning tasks."""

    def __init__(self, tasks: Sequence[TaskSpec], **kwargs):
        super().__init__(**kwargs)
        validate_tasks(tasks)
        self.tasks = tuple(tasks)

    def transform(self, data: TaskBatch, query=None) -> TaskBatch:
        """Finalize and optionally cache prepared task datasets."""
        return super().transform(data, {} if query is None else query)


class TaskPostprocessor(Processor):
    """Process task predictions using their representation context."""

    def transform(self, data: TaskOutput) -> Any:
        """Convert task predictions into task-specific output representations."""
        raise NotImplementedError

# ---------------------------------------------------------------------------
# 5. Task building — Compose processing and estimation components
# ---------------------------------------------------------------------------

class TaskBuilder(ABC):
    """Build coordinated multi-task learning components."""

    def __init__(self, tasks: Sequence[TaskSpec]):
        validate_tasks(tasks)
        self.tasks = tuple(tasks)

    @abstractmethod
    def build_preprocessor(self) -> TaskPreprocessor:
        """Build the task-specific data processor."""
        ...

    @abstractmethod
    def build_estimator_configs(self) -> dict[str, dict[str, Any]]:
        """Build task-indexed estimator initialization configurations."""
        ...

    def build_postprocessor(self) -> TaskPostprocessor | None:
        """Build an optional task-specific prediction processor."""
        return None

    def build(self) -> dict[str, Any]:
        """Build UQModels-compatible workflow components."""
        return {
            "preprocessor": self.build_preprocessor(),
            "estimator_configs": self.build_estimator_configs(),
            "postprocessor": self.build_postprocessor(),
        }
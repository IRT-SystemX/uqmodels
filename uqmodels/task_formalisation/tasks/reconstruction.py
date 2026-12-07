"""Conditional temporal reconstruction tasks.

Define and compose task-specific processing components for conditional
reconstruction of variable-length time series with predictive uncertainty.

Task components
---------------
- Task specification: define input and target selections.
- Task representations: structure task-specific and fused predictions.
- Task preprocessor: build temporal representations and estimator datasets.
- Task postprocessor: fuse predictions and restore original temporal grids.
- Task builder: assemble processors and estimator configurations.

Main responsibilities
---------------------
- Define reconstruction relationships between temporal segments and features.
- Build shared temporal representations from variable-length histories.
- Generate independent estimator inputs and targets for each task.
- Fuse predictive statistics across tasks and overlapping windows.
- Preserve temporal provenance, uncertainty and reconstruction coverage.

Integration
-----------
Relies on generic task contracts defined in task_processing.core and
reuses existing UQModels temporal processing components.

Estimator instantiation, training, inference orchestration and persistence
remain delegated to the UQModel wrapper.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Sequence
import warnings

import numpy as np
from uqmodels.preprocessing.ts_preparator import HistoryPreprocessor as HistoryPreprocessor,TemporalBatch,WindowBatch
from ..core import Selection,TaskSpec,TaskBatch,TaskOutput,TaskPreprocessor,TaskPostprocessor,TaskBuilder,assemble_data


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_SEGMENTS = ("S1", "S2", "S3")
HISTORY_SOURCE = "history"

def _resolve_window_preprocessor(
    preprocessor: HistoryPreprocessor | None = None,
) -> HistoryPreprocessor:
    """Resolve the default temporal processing configuration."""
    return (
        preprocessor
        if preprocessor is not None
        else HistoryPreprocessor(anti_alias=False)
    )

# ---------------------------------------------------------------------------
# 1. Task specification — Define conditional reconstruction relationships
# ---------------------------------------------------------------------------

def make_reconstruction_task(
    name: str,
    target_segment: str,
    context_features: tuple[int, ...],
    concurrent_features: tuple[int, ...],
    target_features: tuple[int, ...],
    segments: Sequence[str] = DEFAULT_SEGMENTS,
    source: str = HISTORY_SOURCE
    ) -> TaskSpec:
    """Build a conditional reconstruction task from named segments."""
    if target_segment not in segments:
        raise ValueError(f"Unknown target segment: {target_segment}")
    if not target_features:
        raise ValueError("At least one target feature is required.")

    inputs = [
        Selection(source, segment, tuple(context_features))
        for segment in segments
        if segment != target_segment and context_features
    ]
    if concurrent_features:
        inputs.append(Selection(source, target_segment, tuple(concurrent_features)))

    return TaskSpec(
        name=name,
        inputs=tuple(inputs),
        targets=(Selection(source, target_segment, tuple(target_features)),),
    )


@dataclass
class ReconstructionContext:
    """Hold temporal representations and reconstruction metadata."""

    histories: tuple[np.ndarray, ...]
    temporal_batches: tuple[TemporalBatch, ...]
    segment_names: tuple[str, ...]

    @property
    def window_batches(self) -> tuple[WindowBatch, ...]:
        return tuple(
            batch[HISTORY_SOURCE] for batch in self.temporal_batches
        )

    @property
    def n_windows(self) -> int:
        return sum(len(batch.values) for batch in self.window_batches)

    @property
    def n_steps(self) -> int:
        return self.window_batches[0].values.shape[1]

    @property
    def n_features(self) -> int:
        return self.histories[0].shape[1]

    @property
    def n_segments(self) -> int:
        return len(self.segment_names)

    @property
    def segment_size(self) -> int:
        return self.n_steps // self.n_segments

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the shared reduced temporal grid shape."""
        return self.n_windows, self.n_steps, self.n_features


# ---------------------------------------------------------------------------
# 2. Task representation — Hold reduced and restored predictive statistics
# ---------------------------------------------------------------------------

@dataclass
class ModelReconstruction:
    """Task prediction on the reduced temporal grid [window, step, feature]."""

    mean: np.ndarray
    variance: np.ndarray


@dataclass
class FusedReconstruction:
    """Predictive statistics and window coverage on original histories."""

    mean: tuple[np.ndarray, ...]
    variance: tuple[np.ndarray, ...]
    coverage: tuple[np.ndarray, ...]


# ---------------------------------------------------------------------------
# 3. Task preprocessing — Build shared temporal grids and task datasets
# ---------------------------------------------------------------------------

def _validate_histories(data) -> tuple[np.ndarray, ...]:
    """Normalize and validate variable-length multivariate histories."""

    if isinstance(data, np.ndarray) and data.ndim == 2:
        data = [data]

    if data is None:
        raise ValueError("At least one history is required.")

    histories = tuple(np.asarray(h, dtype=float) for h in data)

    if not histories or any(h.ndim != 2 or not h.size for h in histories):
        raise ValueError("Histories must be non-empty two-dimensional arrays.")

    n_features = histories[0].shape[1]

    if any(h.shape[1] != n_features for h in histories):
        raise ValueError("Histories must share the same features.")

    return histories

class ReconstructionPreprocessor(TaskPreprocessor):
    """Prepare conditional reconstruction datasets on resampled windows."""

    def __init__(
        self,
        tasks: Sequence[TaskSpec],
        window_preprocessor: HistoryPreprocessor | None = None,
        segment_names: Sequence[str] = DEFAULT_SEGMENTS,
        **kwargs,
    ):
        super().__init__(tasks=tasks, **kwargs)
        self.window_preprocessor = _resolve_window_preprocessor(window_preprocessor)
        self.segment_names = tuple(segment_names)
        if not self.segment_names or len(set(self.segment_names)) != len(self.segment_names):
            raise ValueError("Segment names must be non-empty and unique.")

    def _build_segments(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        """Split resampled windows into equally sized named segments."""
        n_segments = len(self.segment_names)
        if windows.shape[1] % n_segments:
            raise ValueError("Window length must be divisible by the number of segments.")
        return dict(zip(self.segment_names, np.split(windows, n_segments, axis=1)))

    def _validate_reconstruction_tasks(self, n_features: int) -> None:
        """Validate supported selections and warn about direct target overlap."""
        all_features = set(range(n_features))
        for task in self.tasks:
            if len(task.targets) != 1:
                raise ValueError(f"{task.name}: exactly one target selection is required.")
            for selection in (*task.inputs, *task.targets):
                if selection.source != HISTORY_SOURCE or selection.segment not in self.segment_names:
                    raise ValueError(f"{task.name}: unsupported reconstruction selection.")
                features = selection.features
                if features is not None and (
                    not features or len(set(features)) != len(features)
                    or not set(features) <= all_features
                ):
                    raise ValueError(f"{task.name}: invalid feature selection {features}.")
            target = task.targets[0]
            target_features = all_features if target.features is None else set(target.features)
            if any(
                selection.segment == target.segment
                and target_features.intersection(
                    all_features if selection.features is None else selection.features
                )
                for selection in task.inputs
            ):
                warnings.warn(
                    f"{task.name}: direct target leakage in the target segment.",
                    UserWarning,
                    stacklevel=2,
                )

    def transform(self, data=None, query=None) -> TaskBatch:
        """Build reconstruction datasets and preserve temporal provenance."""

        # Validate histories and task specifications
        histories = _validate_histories(data)
        self._validate_reconstruction_tasks(histories[0].shape[1])

        # Build shared temporal context
        context = ReconstructionContext(
            histories=histories,
            temporal_batches=tuple(
                self.window_preprocessor.transform(h)
                for h in histories
            ),
            segment_names=self.segment_names,
        )

        # Build task representations
        windows = np.concatenate(
            [batch.values for batch in context.window_batches],
            axis=0,
        )

        representations = {
            HISTORY_SOURCE: self._build_segments(windows),
        }

        # Assemble task-specific datasets
        batch = TaskBatch(
            tasks=self.tasks,
            inputs={
                t.name: assemble_data(representations, t.inputs)
                for t in self.tasks
            },
            targets={
                t.name: assemble_data(representations, t.targets)
                for t in self.tasks
            },
            context=context,
        )

        return super().transform(batch, query)

# ---------------------------------------------------------------------------
# Statistical primitives — Equal-weight predictive mixture moments
# ---------------------------------------------------------------------------

def _accumulate_mixture_moments(
    first: np.ndarray,
    second: np.ndarray,
    counts: np.ndarray,
    indices,
    mean: np.ndarray,
    variance: np.ndarray,
    valid: np.ndarray | None = None,
) -> None:
    """Accumulate predictive mixture moments in place."""

    if valid is None:
        first[indices] += mean
        second[indices] += variance + mean**2
        counts[indices] += 1
    else:
        first[indices] += np.where(valid, mean, 0.0)
        second[indices] += np.where(valid, variance + mean**2, 0.0)
        counts[indices] += valid


def _compute_mixture_moments(
    first: np.ndarray,
    second: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equal-weight predictive mixture means and variances."""

    valid = counts > 0

    mean = np.full_like(first, np.nan, dtype=float)
    variance = np.full_like(second, np.nan, dtype=float)

    np.divide(first, counts, out=mean, where=valid)
    np.divide(second, counts, out=variance, where=valid)

    variance[valid] = np.maximum(
        variance[valid] - mean[valid] ** 2,
        0.0,
    )

    return mean, variance

# ---------------------------------------------------------------------------
# 4. Task postprocessing — Fuse predictions and restore source grids
# ---------------------------------------------------------------------------

class ReconstructionFusionProcessor(TaskPostprocessor):
    """Fuse variance-based predictions using equal-weight mixture moments.

    Restore the original temporal grids and exclude padded contributions.
    Fused variance includes predictive disagreement and is not calibrated.
    """

    def __init__(self, window_preprocessor: HistoryPreprocessor | None = None, **kwargs):
        super().__init__(**kwargs)
        self.window_preprocessor = _resolve_window_preprocessor(window_preprocessor)

    def _restore_history_windows(
        self,
        temporal_batch: TemporalBatch,
        mean: np.ndarray,
        variance: np.ndarray,
        history_length: int,
    ) -> WindowBatch:
        """Restore predictive statistics on the original temporal grid."""

        window_batch = temporal_batch[HISTORY_SOURCE]

        statistics = np.concatenate([mean, variance], axis=-1)

        prediction_batch = replace(
            temporal_batch,
            segments={
                **temporal_batch.segments,
                HISTORY_SOURCE: replace(window_batch, values=statistics),
            },
        )

        return self.window_preprocessor.inverse_transform(
            prediction_batch,
            history_length=history_length,
        )[HISTORY_SOURCE]
    
    def _aggregate_history_windows(
        self,
        restored: WindowBatch,
        history_shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aggregate overlapping predictions while excluding padded positions."""

        first = np.zeros(history_shape, dtype=float)
        second = np.zeros(history_shape, dtype=float)
        counts = np.zeros(history_shape, dtype=np.int32)

        means, variances = np.split(restored.values, 2, axis=-1)

        for i, positions in enumerate(restored.source_positions):

            valid_time = (
                ~restored.padding_mask[i]
                if restored.padding_mask is not None
                else np.ones(len(positions), dtype=bool)
            )

            indices = positions[valid_time].astype(int)

            mu = means[i, valid_time]
            var = variances[i, valid_time]

            _accumulate_mixture_moments(
                first,second,counts,
                indices=indices,
                mean=mu,
                variance=var,
                valid=np.isfinite(mu) & np.isfinite(var))

        mean, variance = _compute_mixture_moments(
            first, second, counts
        )

        return mean, variance, counts

    @staticmethod
    def _format_prediction(prediction, n_windows, segment_size, n_targets) -> ModelReconstruction:
        """Validate and restore predictive statistics to their temporal shape."""
        shape = (n_windows, segment_size, n_targets)
        if isinstance(prediction, ModelReconstruction):
            mean, variance = prediction.mean, prediction.variance
            expected = shape
        else:
            if not isinstance(prediction, (tuple, list)) or len(prediction) != 2:
                raise ValueError("Expected a (mean, variance) prediction pair.")
            mean, variance = prediction
            expected = (n_windows, segment_size * n_targets)
        mean, variance = (np.asarray(v, dtype=float) for v in (mean, variance))
        if mean.shape != expected or variance.shape != expected:
            raise ValueError(f"Expected prediction shape {expected}.")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)) or np.any(variance < 0):
            raise ValueError("Predictive statistics must be finite and variances nonnegative.")
        return ModelReconstruction(mean.reshape(shape), variance.reshape(shape))

    def _fuse_on_reduced_grid(
        self,
        data: TaskOutput,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aggregate task predictions on the shared reduced temporal grid."""

        batch = data.batch
        context: ReconstructionContext = batch.context

        n_windows, _, n_features = context.shape
        segment_names = context.segment_names
        segment_size = context.segment_size

        first = np.zeros(context.shape, dtype=float)
        second = np.zeros(context.shape, dtype=float)
        counts = np.zeros(context.shape, dtype=np.int32)


        for task in batch.tasks:
            target = task.targets[0]
            features = tuple(range(n_features)) if target.features is None else target.features
            segment_id = segment_names.index(target.segment)
            segment = slice(segment_id * segment_size, (segment_id + 1) * segment_size)
            prediction = self._format_prediction(
                data.predictions[task.name], n_windows, segment_size, len(features)
            )
            for j, feature in enumerate(features):
                _accumulate_mixture_moments(
                    first,second,counts,
                    indices=(slice(None), segment, feature),
                    mean=prediction.mean[:, :, j],
                    variance=prediction.variance[:, :, j]
                    )

        mean, variance = _compute_mixture_moments(first, second, counts)
        return mean, variance, counts

    def transform(self, data: TaskOutput) -> FusedReconstruction:
        """Fuse task predictions and restore original history representations."""

        context: ReconstructionContext = data.batch.context

        # Fuse task predictions on the reduced temporal grid
        reduced_mean, reduced_var, _ = self._fuse_on_reduced_grid(data)

        # Restore and aggregate predictions independently for each history
        means, variances, coverage = [], [], []
        offset = 0

        for history, temporal_batch in zip(
            context.histories,
            context.temporal_batches,
        ):
            end = offset + len(temporal_batch[HISTORY_SOURCE].values)

            restored = self._restore_history_windows(
                temporal_batch=temporal_batch,
                mean=reduced_mean[offset:end],
                variance=reduced_var[offset:end],
                history_length=len(history),
            )

            mean, variance, counts = self._aggregate_history_windows(
                restored,
                history_shape=history.shape,
            )

            means.append(mean)
            variances.append(variance)
            coverage.append(counts)

            offset = end

        return FusedReconstruction(
            mean=tuple(means),
            variance=tuple(variances),
            coverage=tuple(coverage),
        )

# ---------------------------------------------------------------------------
# 5. Task building — Compose shared processors and estimator configurations
# ---------------------------------------------------------------------------

class ReconstructionTaskBuilder(TaskBuilder):
    """Build a reconstruction workflow with shared temporal processing.

    Estimator configurations map task names to {"class": ..., "params": ...}.
    Estimator instantiation and execution are delegated to the UQModel wrapper.
    """

    def __init__(
        self,
        tasks: Sequence[TaskSpec],
        estimator_configs: dict[str, dict[str, Any]],
        window_preprocessor: HistoryPreprocessor | None = None,
        segment_names: Sequence[str] = DEFAULT_SEGMENTS,
    ):
        super().__init__(tasks)
        if set(estimator_configs) != {t.name for t in self.tasks}:
            raise ValueError("Estimator configurations must match task names.")
        self.estimator_configs = deepcopy(estimator_configs)
        self.window_preprocessor = _resolve_window_preprocessor(window_preprocessor)
        self.segment_names = tuple(segment_names)

    def build_preprocessor(self) -> ReconstructionPreprocessor:
        """Build the task data processor."""
        return ReconstructionPreprocessor(
            tasks=self.tasks,
            window_preprocessor=self.window_preprocessor,
            segment_names=self.segment_names,
        )

    def build_estimator_configs(self) -> dict:
        """Return independent estimator initialization configurations."""
        return deepcopy(self.estimator_configs)

    def build_postprocessor(self) -> ReconstructionFusionProcessor:
        """Build the fusion processor sharing the temporal configuration."""
        return ReconstructionFusionProcessor(window_preprocessor=self.window_preprocessor)

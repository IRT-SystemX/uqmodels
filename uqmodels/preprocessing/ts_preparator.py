"""Model-agnostic temporal data processing.

Provides configurable temporal segmentation and composable transformations
for time series and moving-window representations.

Main responsibilities
---------------------
- Temporal anchor selection, segment extraction and feature selection.
- Boundary management through dropping or last-value padding.
- Reusable temporal operators: interpolation, filtering and resampling.
- Adaptation of operators to different temporal data representations.
- Composition of segment-specific transformation pipelines.
- Preservation of temporal provenance and observation coverage.

Conventions
-----------
- Time series: (T, D).
- Window batches: (N, L, D).
- Common integer grid for segment extraction.
- Half-open extraction intervals [start, end).
- Possibly fractional source positions after resampling.

Integration
-----------
Operates independently or within a DataLoader processing pipeline.
Reuses existing UQModels preprocessing primitives where applicable.
Model-specific formatting, patching and embedding remain outside its scope.
"""

# =============================================================================
# 1. Temporal Data Structures
# =============================================================================

from dataclasses import dataclass
from collections.abc import Mapping, Sequence, Callable
import numpy as np

@dataclass(frozen=True)
class WindowBatch:
    """Temporal windows with source provenance and observation coverage."""

    values: np.ndarray             # (N, L, D)
    source_positions: np.ndarray   # (N, L), possibly fractional
    bounds: np.ndarray             # (N, 2), actual extraction intervals
    observed_fraction: np.ndarray  # (N, D), before padding and transformations
    padding_mask: np.ndarray | None = None  # (N, L), True if padded


@dataclass(frozen=True)
class TemporalBatch:
    """Named window batches sharing a common temporal anchor axis."""

    segments: dict[str, WindowBatch]
    anchors: np.ndarray  # (N,)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, name: str) -> WindowBatch:
        return self.segments[name]

# Transform a time series and its temporal coordinates:
# (T,), (T, D) -> (T_new,), (T_new, D)
TemporalTransform = Callable[
    [np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]

# Transform a batch while preserving window order, feature identity,
# extraction bounds and original observation coverage.
WindowTransform = Callable[[WindowBatch], WindowBatch]

@dataclass(frozen=True)
class TemporalSegment:
    """Define a named temporal slice relative to an anchor.

    Bounds follow the half-open convention [start, end).
    Features=None selects all source features.
    Transformations are applied sequentially after extraction.
    """

    name: str
    start: int
    end: int
    source: str = "X"
    features: tuple[int, ...] | None = None
    step: int = 1
    transforms: tuple[WindowTransform, ...] = ()

    def __post_init__(self):
        if not self.name or not self.source:
            raise ValueError("Name and source must be non-empty.")

        if self.start >= self.end or self.step < 1:
            raise ValueError("Require start < end and step >= 1.")

        if self.features is not None:
            if not self.features or min(self.features) < 0:
                raise ValueError("Expected non-negative feature indices.")

            if len(set(self.features)) != len(self.features):
                raise ValueError("Feature indices must be unique.")

# =============================================================================
# 3. Temporal Transformation Operators
# =============================================================================

from scipy.ndimage import gaussian_filter1d
from uqmodels.preprocessing.preprocessing import interpolate

@dataclass(frozen=True)
class Interpolate:
    """Interpolate missing values independently across features.

    Preserves the original temporal grid.
    """

    method: str = "linear"
    min_observations: int = 2

    def __call__(self, positions, values):
        positions = np.asarray(positions)
        values = np.asarray(values, dtype=float).copy()

        for j in range(values.shape[1]):
            signal = values[:, j]
            observed = np.isfinite(signal)

            if observed.sum() < self.min_observations:
                raise ValueError(f"Insufficient observations in feature {j}.")

            if not observed.all():
                signal[~observed] = np.nan

                _, values[:, j] = interpolate(
                    positions,
                    signal,
                    type_interpolation=self.method,
                )

        return positions, values


@dataclass(frozen=True)
class Resample:
    """Resample a time series over its original temporal support.

    Optionally apply Gaussian low-pass filtering before downsampling.
    """

    target_size: int
    anti_alias: bool = True
    method: str = "linear"

    def __call__(self, positions, values):
        positions = np.asarray(positions)
        values = np.asarray(values, dtype=float)

        n_steps, n_features = values.shape

        if min(n_steps, self.target_size) < 2:
            raise ValueError("Source and target sizes must be >= 2.")

        if np.any(np.diff(positions) <= 0):
            raise ValueError("Positions must be strictly increasing.")

        if not np.isfinite(values).all():
            raise ValueError("Interpolate missing values before resampling.")

        # Optional anti-aliasing
        if self.anti_alias and n_steps > self.target_size:
            sigma = 0.8 * (n_steps - 1) / (self.target_size - 1)

            values = gaussian_filter1d(
                values,
                sigma=sigma,
                axis=0,
                mode="reflect",
            )

        # Temporal resampling
        new_positions = np.linspace(
            positions[0], positions[-1], self.target_size
        )

        new_values = np.column_stack([
            interpolate(
                positions,
                values[:, j],
                xnew=new_positions,
                type_interpolation=self.method,
            )[1]
            for j in range(n_features)
        ])

        return new_positions, new_values


# =============================================================================
# 4. Transformation Adapters
# =============================================================================

from dataclasses import dataclass, replace

@dataclass(frozen=True)
class ApplyToWindows:
    """Apply a sequence of temporal operators independently to each window."""

    transforms: tuple[TemporalTransform, ...]

    def __call__(self, batch: WindowBatch) -> WindowBatch:
        if not len(batch.values):
            return batch

        positions, values = [], []

        for i, (x, y) in enumerate(
            zip(batch.source_positions, batch.values)
        ):
            # Exclude padded positions
            if batch.padding_mask is not None:
                valid = ~batch.padding_mask[i]
                x, y = x[valid], y[valid]

            # Apply the transformation pipeline
            for transform in self.transforms:
                x, y = transform(x, y)

            positions.append(x)
            values.append(y)

        return replace(
            batch,
            values=np.stack(values),
            source_positions=np.stack(positions),
            padding_mask=None,
        )


# =============================================================================
# 5. Temporal Segmentation Processing
# =============================================================================

from sklearn.base import BaseEstimator, TransformerMixin

class TemporalPreprocessor(BaseEstimator, TransformerMixin):
    """Extract and transform aligned temporal segments.

    Parameters
    ----------
    segments : sequence of TemporalSegment
        Named temporal segment specifications.
    stride : int
        Distance between automatically generated anchors.
    boundary_policy : {"drop", "pad_last"}
        Drop incomplete segments or extend their right boundary
        by repeating the last available observation.

    Notes
    -----
    Stateless processing of single or multiple time-aligned sources.
    Segment transformations are applied after extraction and padding.
    """

    def __init__(
        self,
        segments: Sequence[TemporalSegment],
        stride=1,
        boundary_policy="drop",
    ):
        self.segments = segments
        self.stride = stride
        self.boundary_policy = boundary_policy

    def fit(self, X=None, y=None):
        self._validate_config()
        return self

    # -------------------------------------------------------------------------
    # Configuration and anchor management
    # -------------------------------------------------------------------------

    def _validate_config(self):
        if self.boundary_policy not in ("drop", "pad_last", "overlap_last"):
            raise ValueError("Unsupported boundary policy.")
        
        if not isinstance(self.stride, (int, np.integer)) or self.stride < 1:
            raise ValueError("stride must be a positive integer.")

        if not self.segments:
            raise ValueError("At least one segment is required.")

        if len({s.name for s in self.segments}) != len(self.segments):
            raise ValueError("Segment names must be unique.")

    @staticmethod
    def _as_anchors(anchors):
        """Convert explicit anchors to a 1D integer array."""
        anchors = np.atleast_1d(anchors)

        if anchors.ndim != 1 or (
            anchors.size and anchors.dtype.kind not in "iu"
        ):
            raise ValueError("Expected scalar or 1D integer anchors.")

        anchors = anchors.astype(np.int64)

        if np.any(anchors < 0):
            raise ValueError("Anchors must be non-negative.")

        return anchors

    def _anchors_from_ranges(self, ranges):
        """Generate anchors according to the boundary policy."""
        lower = max(
            0,
            max(ranges[s.source][0] - s.start for s in self.segments),
        )

        upper = min(
            ranges[s.source][1] - (
                s.start + 1 if self.boundary_policy == "pad_last" else s.end
            )
            for s in self.segments
        )

        anchors = np.arange(lower, upper + 1, self.stride, dtype=np.int64)

        if self.boundary_policy == "overlap_last":
            if anchors.size and anchors[-1] < upper:
                anchors = np.append(anchors, upper)

        return anchors

    def get_anchors(self, length):
        """Generate anchors on a complete temporal grid."""
        self._validate_config()

        if not isinstance(length, (int, np.integer)) or length < 0:
            raise ValueError("length must be a non-negative integer.")

        ranges = {s.source: (0, length) for s in self.segments}

        return self._anchors_from_ranges(ranges)

    def get_required_bounds(self, anchors):
        """Return the required contiguous interval per source."""
        self._validate_config()
        anchors = self._as_anchors(anchors)

        if not anchors.size:
            return {}

        first, last = int(anchors.min()), int(anchors.max())
        bounds = {}

        for s in self.segments:
            lo, hi = first + s.start, last + s.end

            if lo < 0:
                raise ValueError(f"Segment {s.name!r} starts before source.")

            old_lo, old_hi = bounds.get(s.source, (lo, hi))
            bounds[s.source] = (min(lo, old_lo), max(hi, old_hi))

        return bounds

    # -------------------------------------------------------------------------
    # Source preparation
    # -------------------------------------------------------------------------

    def _prepare_sources(self, X, source_offsets):
        """Normalize sources and determine their global temporal ranges."""
        sources = X if isinstance(X, Mapping) else {"X": X}
        offsets = dict(source_offsets or {})

        if offsets.keys() - sources.keys():
            raise ValueError("Unknown source in source_offsets.")

        if any(
            not isinstance(v, (int, np.integer)) or v < 0
            for v in offsets.values()
        ):
            raise ValueError("Source offsets must be non-negative integers.")

        arrays, ranges = {}, {}

        for name in dict.fromkeys(s.source for s in self.segments):
            if name not in sources:
                raise ValueError(f"Missing source: {name!r}.")

            a = np.asarray(sources[name])

            if a.ndim == 1:
                a = a[:, None]

            if a.ndim != 2 or not a.shape[1] or a.dtype.kind not in "biuf":
                raise ValueError(f"Source {name!r} must be numeric (T, D).")

            offset = offsets.get(name, 0)

            arrays[name] = a
            ranges[name] = (offset, offset + len(a))

        return arrays, ranges

    # -------------------------------------------------------------------------
    # Window extraction
    # -------------------------------------------------------------------------

    def _extract_segment(self, s, a, anchors, source_range):
        """Extract a WindowBatch with optional right padding."""

        lo, hi = source_range

        bounds = np.column_stack(
            (anchors + s.start, anchors + s.end)
        )

        if self.boundary_policy != "pad_last" and np.any(bounds[:, 1] > hi):
            raise ValueError(f"Incomplete segment: {s.name!r}.")

        if np.any(bounds[:, 0] < lo) or np.any(bounds[:, 0] >= hi):
            raise ValueError(f"Invalid segment start: {s.name!r}.")

        if self.boundary_policy == "drop" and np.any(bounds[:, 1] > hi):
            raise ValueError(f"Incomplete segment: {s.name!r}.")

        if s.features is not None:
            a = a[:, s.features]

        # Source positions and right padding
        positions = anchors[:, None] + np.arange(s.start, s.end, s.step)
        padding_mask = positions >= hi

        positions = np.minimum(positions, hi - 1)
        bounds[:, 1] = np.minimum(bounds[:, 1], hi)

        # Extract values and compute original observation coverage
        values = a[positions - lo]
        observed = np.isfinite(values) & ~padding_mask[..., None]

        observed_fraction = (
            observed.sum(axis=1)
            / (~padding_mask).sum(axis=1, keepdims=True)
        )

        return WindowBatch(
            values=values,
            source_positions=positions,
            bounds=bounds,
            observed_fraction=observed_fraction,
            padding_mask=padding_mask if padding_mask.any() else None,
        )

    # -------------------------------------------------------------------------
    # Transformation validation
    # -------------------------------------------------------------------------

    @staticmethod
    def _validate_transformation(before, after):
        """Validate window structure and extraction provenance."""
        if not isinstance(after, WindowBatch):
            raise TypeError("Expected a WindowBatch.")

        n, _, d = before.values.shape

        if (
            after.values.ndim != 3
            or after.values.shape[::2] != (n, d)
            or after.values.shape[1] == 0
            or after.source_positions.shape != after.values.shape[:2]
            or not np.array_equal(after.bounds, before.bounds)
            or not np.array_equal(
                after.observed_fraction, before.observed_fraction
            )
        ):
            raise ValueError("Transformation violated the WindowBatch contract.")

        if (
            after.padding_mask is not None
            and after.padding_mask.shape != after.values.shape[:2]
        ):
            raise ValueError("Invalid padding mask shape.")

    # -------------------------------------------------------------------------
    # Processing pipeline
    # -------------------------------------------------------------------------

    def transform(self, X, anchors=None, *, source_offsets=None) -> TemporalBatch:
        """Extract and transform segments from named time-first sources.

        Anchors and source offsets refer to global temporal indices.
        """
        self._validate_config()

        arrays, ranges = self._prepare_sources(X, source_offsets)

        if anchors is None:
            if source_offsets and any(source_offsets.values()):
                raise ValueError("Explicit anchors required for offset blocks.")

            anchors = self._anchors_from_ranges(ranges)
        else:
            anchors = self._as_anchors(anchors)

        batches = {}

        for s in self.segments:
            batch = self._extract_segment(
                s,
                arrays[s.source],
                anchors,
                ranges[s.source],
            )

            for operation in s.transforms:
                result = operation(batch)
                self._validate_transformation(batch, result)
                batch = result

            batches[s.name] = batch

        return TemporalBatch(batches, anchors)
"""Model-agnostic temporal data processing.

Provides configurable temporal segmentation and composable transformations
for time series and moving-window representations.

Main responsibilities
---------------------
- Temporal anchor selection, segment extraction and feature selection.
- Boundary management through dropping, padding or last-window overlap.
- Reusable temporal operators: interpolation, filtering and resampling.
- Adaptation of operators to different temporal data representations.
- Composition of segment-specific transformation pipelines.
- Preservation of temporal provenance and observation coverage.
- Approximate inverse transformations to original extraction grids.
- HistoryPreprocessor: windowing, resampling and restoration of
  variable-length histories through a specialized temporal configuration.

Conventions
-----------
- Time series: (T, D).
- Window batches: (N, L, D).
- Common integer grid for segment extraction.
- Half-open extraction intervals [start, end).
- Possibly fractional source positions after resampling.
- Padding masks: True identifies positions outside the source support.
- Mask computation always returns boolean arrays.
- WindowBatch.padding_mask is None when no padding is present.

Integration
-----------
Operates independently or within a DataLoader processing pipeline.
Reuses existing UQModels preprocessing primitives where applicable.
Model-specific formatting, patching and embedding remain outside its scope.
"""

from dataclasses import dataclass
from collections.abc import Mapping, Sequence, Callable
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np


# =============================================================================
# 1. Temporal Data Structures
# =============================================================================

def compute_padding_mask(positions, bounds) -> np.ndarray:
    """Identify temporal positions outside the source support.

    Bounds follow the half-open interval convention [start, end).
    """
    positions = np.asarray(positions)
    bounds = np.asarray(bounds)

    return (
        (positions < bounds[:, :1])
        | (positions > bounds[:, 1:] - 1)
    )


@dataclass(frozen=True)
class WindowBatch:
    """Temporal windows with source provenance and observation coverage.

    Attributes
    ----------
    values : ndarray of shape (N, L, D)
        Window values on the current temporal grid.
    source_positions : ndarray of shape (N, L)
        Temporal coordinates in the original source reference system,
        including nominal positions introduced by padding.
    bounds : ndarray of shape (N, 2)
        Actual source intervals using the half-open convention [start, end).
        Excludes padded positions and remains unchanged across transformations.
    observed_fraction : ndarray of shape (N, D_source)
        Fraction of finite observations per source feature on the initial
        extraction grid, excluding padding. Preserved across transformations.
    padding_mask : ndarray of bool of shape (N, L) or None
        Identifies positions outside the actual source support.
        None indicates that no padding is present."""


    values: np.ndarray             # (N, L, D)
    source_positions: np.ndarray   # (N, L), possibly fractional
    bounds: np.ndarray             # (N, 2), actual extraction intervals
    observed_fraction: np.ndarray  # (N, D), before padding and transformations
    padding_mask: np.ndarray | None = None  # (N, L), True if padded


@dataclass(frozen=True)
class TemporalBatch:
    """Named window batches sharing a common temporal anchor axis.

    Attributes
    ----------
    segments : dict[str, WindowBatch]
        Named temporal representations extracted from one or multiple
        sources. Each segment may have its own temporal resolution
        and feature dimension.
    anchors : ndarray of shape (N,)
        Global temporal indices used as reference points for segment
        extraction.

    Notes
    -----
    All segments share the same number and ordering of anchors.
    Their temporal positions, bounds and transformations may differ.

    Anchors are preserved across forward and inverse transformations.
    Empty temporal batches are not supported.
    """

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
    """Apply temporal transformations while preserving window provenance."""

    transforms: tuple[TemporalTransform, ...]

    def __call__(self, batch: WindowBatch) -> WindowBatch:
        if not len(batch.values):
            raise ValueError("Cannot transform an empty WindowBatch.")

        positions, values = [], []

        for x, y in zip(batch.source_positions, batch.values):
            for transform in self.transforms:
                x, y = transform(x, y)

            positions.append(x)
            values.append(y)

        positions = np.stack(positions)
        values = np.stack(values)

        # Update padding according to the transformed temporal grid
        padding_mask = compute_padding_mask(positions, batch.bounds)

        return replace(
            batch,
            values=values,
            source_positions=positions,
            padding_mask=padding_mask if padding_mask.any() else None,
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
    stride : int, default=1
        Distance between automatically generated anchors.
    boundary_policy : {"drop", "pad_last", "overlap_last"}, default="drop"
        Boundary handling strategy:

        - "drop": discard incomplete windows.
        - "pad_last": preserve the regular anchor grid and extend incomplete
        windows by repeating the last available source observation.
        Multiple terminal windows may require padding when the stride
        is smaller than the window size.
        - "overlap_last": shift the terminal anchor to extract a complete
        window aligned with the source boundary.

    Notes
    -----
    Stateless processing of single or multiple time-aligned sources.

    Segment transformations preserve temporal provenance, including
    source coordinates, actual bounds and padding information.

    Inverse transformation restores the nominal extraction grids.
    It may be approximate due to information loss during forward
    transformations.

    Empty temporal representations are not supported.
    Forward and inverse transformations require at least one valid anchor.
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

    @staticmethod
    def _segment_positions(s: TemporalSegment, anchors: np.ndarray):
        """Build the nominal temporal grid of a segment."""
        return anchors[:, None] + np.arange(s.start, s.end, s.step)

    def _extract_segment(self, s, a, anchors, source_range):
        """Extract windows while preserving their nominal temporal grid."""

        lo, hi = source_range

        bounds = np.column_stack(
            (anchors + s.start, anchors + s.end)
        )

        if np.any(bounds[:, 0] < lo) or np.any(bounds[:, 0] >= hi):
            raise ValueError(f"Invalid segment start: {s.name!r}.")

        if self.boundary_policy != "pad_last" and np.any(bounds[:, 1] > hi):
            raise ValueError(f"Incomplete segment: {s.name!r}.")

        if s.features is not None:
            a = a[:, s.features]

        # Nominal temporal positions
        positions = self._segment_positions(s, anchors)
        padding_mask = compute_padding_mask(positions, bounds)

        # Clip extraction indices without modifying the temporal grid
        indices = np.minimum(positions, hi - 1) - lo
        values = a[indices]

        # Preserve actual source bounds
        bounds[:, 1] = np.minimum(bounds[:, 1], hi)

        # Observation coverage over non-padded positions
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
    
    def _inverse_segment(
        self,
        s: TemporalSegment,
        batch: WindowBatch,
        anchors: np.ndarray,
    ) -> WindowBatch:
        """Map segment values back to their nominal extraction grid."""

        # Restore the original extraction grid
        positions = self._segment_positions(s, anchors)

        # Interpolate each window onto its original grid
        values = np.empty(
            (*positions.shape, batch.values.shape[-1]),
            dtype=float,
        )

        for i, (x, y) in enumerate(
            zip(batch.source_positions, batch.values)
        ):
            _, values[i] = interpolate(
                x,
                y,
                xnew=positions[i],
                nan_policy="propagate",
                extrapolate=False,
            )

        # Restore the padding mask
        padding_mask = compute_padding_mask(positions, batch.bounds)

        return replace(
            batch,
            values=values,
            source_positions=positions,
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
        
        # Validate temporal coordinates
        positions = after.source_positions

        if not np.all(np.isfinite(positions)):
            raise ValueError("Temporal positions must be finite.")

        if np.any(np.diff(positions, axis=1) <= 0):
            raise ValueError("Temporal positions must be strictly increasing.")

        # Validate padding consistency
        expected_padding = compute_padding_mask(after.source_positions,after.bounds)

        actual_padding = (
            after.padding_mask
            if after.padding_mask is not None
            else np.zeros_like(positions, dtype=bool)
        )

        if not np.array_equal(actual_padding, expected_padding):
            raise ValueError("Padding mask is inconsistent with temporal bounds.")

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

        # Reject empty temporal representations
        if not anchors.size:
            raise ValueError(
                "No valid anchors for the given sources and segment configuration."
            )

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
    
    def inverse_transform(self, batch: TemporalBatch) -> TemporalBatch:
        """Map temporal representations back to their extraction grids.

        The inverse transformation may be approximate due to information
        loss introduced by forward transformations.

        Preserve window boundaries, anchors and temporal provenance.
        No window aggregation or semantic interpretation is performed.
        """
        self._validate_config()

        if not isinstance(batch, TemporalBatch):
            raise TypeError("Expected a TemporalBatch.")

        anchors = self._as_anchors(batch.anchors)
        if not anchors.size:
            raise ValueError("Cannot inverse-transform an empty TemporalBatch.")
        segments = {s.name: s for s in self.segments}

        if batch.segments.keys() - segments.keys():
            raise ValueError("Unknown segment in TemporalBatch.")

        batches = {}

        for name, window_batch in batch.segments.items():
            if len(window_batch.values) != len(anchors):
                raise ValueError(f"Inconsistent anchor axis: {name!r}.")

            batches[name] = self._inverse_segment(
                segments[name],
                window_batch,
                anchors,
            )

        return TemporalBatch(batches, anchors)

# ---------------------------------------------------------------------------
# Specialized temporal processors — History windowing and restoration
# ---------------------------------------------------------------------------

class HistoryPreprocessor(BaseEstimator, TransformerMixin):
    """Build and restore resampled history windows with optional overlap."""

    def __init__(
        self,
        window_size=1000,
        target_size=240,
        anti_alias=True,
        boundary_policy="overlap_last",
        stride=None,
    ):
        self.window_size = window_size
        self.target_size = target_size
        self.anti_alias = anti_alias
        self.boundary_policy = boundary_policy
        self.stride = stride

    @property
    def effective_stride(self) -> int:
        """Return the effective stride, defaulting to non-overlapping windows."""
        stride = self.window_size if self.stride is None else self.stride

        if not 0 < stride <= self.window_size:
            raise ValueError("stride must be in (0, window_size].")

        return stride

    def fit(self, X=None, y=None):
        return self

    def _build_preprocessor(self, history_length):
        """Configure temporal processing for a given history length."""
        return TemporalPreprocessor(
            segments=[
                TemporalSegment(
                    name="history",
                    start=0,
                    end=min(self.window_size, history_length),
                    transforms=(
                        ApplyToWindows((
                            Interpolate(),
                            Resample(
                                target_size=self.target_size,
                                anti_alias=self.anti_alias,
                            ),
                        )),
                    ),
                ),
            ],
            stride=self.effective_stride,
            boundary_policy=self.boundary_policy,
        )

    def transform(self, X) -> TemporalBatch:
        """Extract and resample history windows."""
        return self._build_preprocessor(len(X)).transform(X)

    def inverse_transform(
        self,
        batch: TemporalBatch,
        history_length: int,
    ) -> TemporalBatch:
        """Restore the original temporal extraction grids."""
        return self._build_preprocessor(history_length).inverse_transform(batch)
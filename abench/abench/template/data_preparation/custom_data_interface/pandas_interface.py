"""Reference Pandas backend for the abstract DataInterface contract.

The DataFrame index identifies samples, but each cell may hold a structured
value (array, sequence, mapping, etc.). Metadata lives in a separate registry
here; this is a backend choice, not a universal storage requirement.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Hashable, Mapping, Self, Sequence

import pandas as pd

from .data_interface import (
    DataInterface,
    InformationRole,
    MetadataField,
    MetadataGranularity,
    MetadataSpec,
    SampleId,
)


def _copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy a frame, including mutable objects stored inside object cells."""
    copied = frame.copy(deep=True)
    for column in copied.columns:
        if copied[column].dtype == object:
            for sample_id in copied.index:
                copied.at[sample_id, column] = deepcopy(copied.at[sample_id, column])
    return copied


class PandasDataInterface(DataInterface):
    """Implement sample-indexed information and multi-granularity metadata."""

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        context: pd.DataFrame | None = None,
        metadata: Mapping[str, MetadataField] | None = None,
    ) -> None:
        if not data.index.is_unique or data.index.hasnans:
            raise ValueError("Sample IDs must be unique and non-null")
        if not data.columns.is_unique:
            raise ValueError("Data component names must be unique")
        if context is None:
            context = pd.DataFrame(index=data.index.copy())
        if not context.index.equals(data.index) or not context.columns.is_unique:
            raise ValueError("Context must use the same ordered sample IDs and unique fields")

        self._data = _copy_frame(data)
        self._context = _copy_frame(context)
        self._metadata = deepcopy(dict(metadata or {}))
        self._validate_metadata()

    @property
    def sample_ids(self) -> tuple[SampleId, ...]:
        return tuple(self._data.index.tolist())

    def _check_ids(self, sample_ids: Sequence[SampleId] | None) -> tuple[SampleId, ...]:
        ids = self.sample_ids if sample_ids is None else tuple(sample_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs in selection")
        missing = set(ids) - set(self.sample_ids)
        if missing:
            raise KeyError(f"Unknown sample IDs: {sorted(map(repr, missing))}")
        return ids

    def _view(self, role: InformationRole) -> pd.DataFrame:
        if role == "data":
            return self._data
        if role == "context":
            return self._context
        raise ValueError(f"Unknown information role: {role!r}")

    def _clone(
        self,
        *,
        data: pd.DataFrame | None = None,
        context: pd.DataFrame | None = None,
        metadata: Mapping[str, MetadataField] | None = None,
    ) -> Self:
        return type(self)(
            self._data if data is None else data,
            context=self._context if context is None else context,
            metadata=self._metadata if metadata is None else metadata,
        )

    def select_samples(self, sample_ids: Sequence[SampleId]) -> Self:
        """Select samples in requested order without reducing metadata."""
        ids = self._check_ids(sample_ids)
        selected_metadata = {}
        for name, field in self._metadata.items():
            if field.granularity in ("sample", "intra_sample"):
                selected_metadata[name] = MetadataField(
                    name, field.granularity,
                    {sid: deepcopy(field.values[sid]) for sid in ids},
                    field.alignment,
                )
            else:
                selected_metadata[name] = deepcopy(field)
        return type(self)(
            self._data.loc[list(ids)],
            context=self._context.loc[list(ids)],
            metadata=selected_metadata,
        )

    def get_components(
        self,
        names: Sequence[str],
        *,
        role: InformationRole = "data",
        sample_ids: Sequence[SampleId] | None = None,
    ) -> Mapping[str, Mapping[SampleId, Any]]:
        ids = self._check_ids(sample_ids)
        view = self._view(role)
        result = {}
        for name in names:
            if name not in view.columns:
                raise KeyError(f"Missing {role} component: {name!r}")
            result[name] = {sid: deepcopy(view.at[sid, name]) for sid in ids}
        return result

    def _write_components(
        self,
        values: Mapping[str, Mapping[SampleId, Any]],
        *,
        role: InformationRole,
        is_update: bool,
    ) -> Self:
        view = _copy_frame(self._view(role))
        allowed = set(self.sample_ids)
        for name, per_sample in values.items():
            if not isinstance(per_sample, Mapping):
                raise TypeError(f"Component {name!r} requires a sample-keyed mapping")
            keys = set(per_sample)
            if is_update:
                if name not in view.columns:
                    raise KeyError(f"Cannot update missing component {name!r}")
                if not keys.issubset(allowed):
                    raise KeyError(f"Unknown sample IDs for component {name!r}")
            else:
                if name in view.columns:
                    raise ValueError(f"Component already exists: {name!r}")
                if keys != allowed:
                    raise ValueError(f"New component {name!r} must cover all samples")
                view[name] = pd.Series(
                    [None] * len(view), index=view.index, dtype=object
                )
            # Allow structured values on previously numeric fields.
            if view[name].dtype != object:
                view[name] = view[name].astype(object)
            for sid, value in per_sample.items():
                view.at[sid, name] = deepcopy(value)
        return self._clone(**{role: view})

    def add_components(
        self,
        values: Mapping[str, Mapping[SampleId, Any]],
        *,
        role: InformationRole = "data",
    ) -> Self:
        """Add complete components; reject existing component names."""
        return self._write_components(values, role=role, is_update=False)

    def update_components(
        self,
        values: Mapping[str, Mapping[SampleId, Any]],
        *,
        role: InformationRole = "data",
    ) -> Self:
        """Update existing components for selected sample IDs."""
        return self._write_components(values, role=role, is_update=True)

    def _alignment_keys(
        self, alignment: str, ids: Sequence[SampleId]
    ) -> tuple[Hashable, ...]:
        namespace, sep, name = alignment.partition(".")
        if not sep or not name:
            raise ValueError("Group alignment must reference '<space>.<field>'")
        if namespace == "metadata":
            reference = self._metadata.get(name)
            if reference is None or reference.granularity != "sample":
                raise ValueError("Group alignment needs sample-granularity metadata")
            keys = tuple(reference.values[sid] for sid in ids)
        elif namespace in ("data", "context"):
            values = self.get_components((name,), role=namespace, sample_ids=ids)[name]
            keys = tuple(values[sid] for sid in ids)
        else:
            raise ValueError(f"Unknown alignment namespace: {namespace!r}")
        for key in keys:
            try:
                hash(key)
                if key is None or bool(key != key):
                    raise ValueError("Missing group alignment key")
            except (TypeError, ValueError) as exc:
                raise ValueError("Group alignment keys must be non-null and hashable") from exc
        return keys

    def _validate_metadata(self) -> None:
        for name, field in self._metadata.items():
            if name != field.name:
                raise ValueError(f"Metadata key/name mismatch: {name!r}")
            if field.granularity in ("sample", "intra_sample"):
                if not isinstance(field.values, Mapping):
                    raise TypeError(f"Metadata {name!r} requires a sample-keyed mapping")
                if set(field.values) != set(self.sample_ids):
                    raise ValueError(f"Metadata {name!r} must cover all samples")
            elif field.granularity == "group":
                if not field.alignment or not isinstance(field.values, Mapping):
                    raise ValueError(f"Group metadata {name!r} needs values and alignment")
                keys = self._alignment_keys(field.alignment, self.sample_ids)
                missing = set(keys) - set(field.values)
                if missing:
                    raise KeyError(f"Metadata {name!r} lacks group keys: {missing}")
            elif field.granularity != "collection":
                raise ValueError(f"Unknown metadata granularity: {field.granularity!r}")

    def get_metadata(
        self,
        names: Sequence[str],
        *,
        sample_ids: Sequence[SampleId] | None = None,
    ) -> Mapping[str, Mapping[SampleId, Any]]:
        """Resolve every metadata field to sample ID without scalar reduction."""
        ids = self._check_ids(sample_ids)
        result = {}
        for name in names:
            field = self._metadata[name]
            if field.granularity in ("sample", "intra_sample"):
                result[name] = {sid: deepcopy(field.values[sid]) for sid in ids}
            elif field.granularity == "collection":
                result[name] = {sid: deepcopy(field.values) for sid in ids}
            else:
                group_keys = self._alignment_keys(field.alignment, ids)
                result[name] = {
                    sid: deepcopy(field.values[key])
                    for sid, key in zip(ids, group_keys)
                }
        return result

    def describe_metadata(
        self, names: Sequence[str]
    ) -> Mapping[str, MetadataSpec]:
        return {
            name: MetadataSpec(
                self._metadata[name].granularity,
                self._metadata[name].alignment,
            )
            for name in names
        }

    def add_metadata(self, fields: Sequence[MetadataField]) -> Self:
        """Add metadata fields without replacing existing definitions."""
        updated = deepcopy(self._metadata)
        for field in fields:
            if field.name in updated:
                raise ValueError(f"Metadata already exists: {field.name!r}")
            updated[field.name] = deepcopy(field)
        return self._clone(metadata=updated)

    def update_metadata(
        self, name: str, values: Mapping[SampleId, Any]
    ) -> Self:
        """Update only existing sample/intra-sample metadata fields."""
        field = self._metadata[name]
        if field.granularity not in ("sample", "intra_sample"):
            raise ValueError("Only sample-aligned metadata supports partial updates")
        if not set(values).issubset(set(self.sample_ids)):
            raise KeyError("Metadata update contains unknown sample IDs")
        merged = deepcopy(dict(field.values))
        merged.update(deepcopy(dict(values)))
        updated = deepcopy(self._metadata)
        updated[name] = MetadataField(
            name, field.granularity, merged, field.alignment
        )
        return self._clone(metadata=updated)

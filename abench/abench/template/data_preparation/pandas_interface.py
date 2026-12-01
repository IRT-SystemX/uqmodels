"""Pandas reference implementation of the sample-centric DataInterface.

Pandas is an adapter, not a requirement of the abstract contracts. Sample IDs
are kept in the frame index. Metadata can be embedded at construction time or
maintained in separate native-resolution fields.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any, Hashable, Iterable, Mapping, Sequence

import pandas as pd

from .data_interface import (
    InformationRole,
    InformationSpace,
    MetadataField,
    MetadataGranularity,
    MetadataResolution,
    SampleId,
)


class PandasDataInterface:
    """Sample-aligned components plus a resolution-aware metadata registry.

    The frame index identifies samples. A cell may itself contain structured
    data, e.g. an array representing a complete time-window sample.
    """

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
            raise ValueError("Duplicate data component names")
        if context is None:
            context = pd.DataFrame(index=data.index.copy())
        if not context.index.equals(data.index) or not context.columns.is_unique:
            raise ValueError("Context must have identical sample IDs and unique fields")

        self._data = data.copy(deep=True)
        self._context = context.copy(deep=True)
        self._metadata = deepcopy(dict(metadata or {}))
        if len(self._metadata) != len(set(self._metadata)):
            raise ValueError("Duplicate metadata fields")
        for name, field in self._metadata.items():
            if name != field.name:
                raise ValueError("Metadata dictionary key must equal field name")
            if field.granularity in {"sample", "intra_sample"}:
                if not isinstance(field.values, Mapping):
                    raise TypeError(f"Metadata {name!r} requires sample-keyed values")
                if set(field.values) != set(self.sample_ids):
                    raise ValueError(f"Metadata {name!r} must cover every sample")
            elif field.granularity == "group":
                if not isinstance(field.values, Mapping) or not field.alignment:
                    raise ValueError(f"Group metadata {name!r} requires keys and alignment")
            elif field.granularity != "collection":
                raise ValueError(f"Unknown metadata granularity: {field.granularity!r}")

    @classmethod
    def from_dataframe(
        cls,
        frame: pd.DataFrame,
        *,
        sample_id: str,
        data_fields: Sequence[str],
        context_fields: Sequence[str] = (),
        metadata_fields: Sequence[str] = (),
    ) -> PandasDataInterface:
        """Map ordinary DataFrame columns to information and metadata spaces."""
        chosen = (sample_id, *data_fields, *context_fields, *metadata_fields)
        if len(chosen) != len(set(chosen)):
            raise ValueError("Fields must belong to exactly one semantic space")
        missing = set(chosen).difference(frame.columns)
        if missing:
            raise KeyError(f"Missing input columns: {sorted(missing)}")
        indexed = frame.set_index(sample_id, drop=True)
        metadata = {
            name: MetadataField(
                name=name,
                granularity="sample",
                values=indexed[name].to_dict(),
            )
            for name in metadata_fields
        }
        return cls(
            indexed.loc[:, list(data_fields)],
            context=indexed.loc[:, list(context_fields)],
            metadata=metadata,
        )

    @property
    def sample_ids(self) -> tuple[SampleId, ...]:
        return tuple(self._data.index.tolist())

    def _view(self, role: InformationRole) -> pd.DataFrame:
        if role == "data":
            return self._data
        if role == "context":
            return self._context
        raise ValueError(f"Invalid information role: {role!r}")

    def component_names(self, *, role: InformationRole = "data") -> tuple[str, ...]:
        return tuple(self._view(role).columns.tolist())

    def _checked_ids(self, ids: Sequence[SampleId] | None) -> tuple[SampleId, ...]:
        chosen = self.sample_ids if ids is None else tuple(ids)
        if len(chosen) != len(set(chosen)):
            raise ValueError("Sample selection contains duplicate IDs")
        missing = set(chosen).difference(self.sample_ids)
        if missing:
            raise KeyError(f"Unknown sample IDs: {sorted(map(repr, missing))}")
        return chosen

    def get_component(
        self,
        name: str,
        *,
        sample_ids: Sequence[SampleId] | None = None,
        role: InformationRole = "data",
    ) -> tuple[Any, ...]:
        ids = self._checked_ids(sample_ids)
        view = self._view(role)
        if name not in view.columns:
            raise KeyError(f"Missing {role} component {name!r}")
        return tuple(deepcopy(view.at[sid, name]) for sid in ids)

    def get_components(
        self,
        names: Sequence[str],
        *,
        sample_ids: Sequence[SampleId] | None = None,
        role: InformationRole = "data",
    ) -> Mapping[str, tuple[Any, ...]]:
        return {
            name: self.get_component(name, sample_ids=sample_ids, role=role)
            for name in names
        }

    def get_context(
        self, names: Sequence[str], *, sample_ids: Sequence[SampleId] | None = None
    ) -> Mapping[str, tuple[Any, ...]]:
        return self.get_components(names, sample_ids=sample_ids, role="context")

    def _clone(
        self,
        *,
        data: pd.DataFrame | None = None,
        context: pd.DataFrame | None = None,
        metadata: Mapping[str, MetadataField] | None = None,
    ) -> PandasDataInterface:
        return PandasDataInterface(
            self._data if data is None else data,
            context=self._context if context is None else context,
            metadata=self._metadata if metadata is None else metadata,
        )

    def with_components(
        self,
        values: Mapping[str, Mapping[SampleId, Any]],
        *,
        role: InformationRole = "context",
        overwrite: bool = False,
    ) -> PandasDataInterface:
        view = self._view(role).copy(deep=True)
        for name, mapping in values.items():
            if name in view.columns and not overwrite:
                raise ValueError(f"Existing {role} component {name!r}: overwrite=False")
            if not isinstance(mapping, Mapping) or set(mapping) != set(self.sample_ids):
                raise ValueError(f"Component {name!r} needs one value per sample ID")
            # A Series can hold scalar or structured values per sample.
            view[name] = pd.Series(
                [deepcopy(mapping[sid]) for sid in self.sample_ids],
                index=view.index,
            )
        return self._clone(**{role: view})

    def with_metadata(
        self,
        values: Mapping[str, Any],
        *,
        granularity: MetadataGranularity = "sample",
        alignment: str | None = None,
        overwrite: bool = False,
    ) -> PandasDataInterface:
        fields = deepcopy(self._metadata)
        for name, value in values.items():
            if name in fields and not overwrite:
                raise ValueError(f"Existing metadata {name!r}: overwrite=False")
            if granularity in ("sample", "intra_sample"):
                if not isinstance(value, Mapping) or set(value) != set(self.sample_ids):
                    raise ValueError(f"Metadata {name!r} requires values for every sample")
                value = deepcopy(dict(value))
            elif granularity == "group":
                if not alignment or not isinstance(value, Mapping):
                    raise ValueError("Group metadata requires group-keyed values and alignment")
                value = deepcopy(dict(value))
            elif granularity != "collection":
                raise ValueError(f"Unknown granularity: {granularity!r}")
            fields[name] = MetadataField(name, granularity, deepcopy(value), alignment)
        return self._clone(metadata=fields)

    def _alignment_values(self, alignment: str, ids: Sequence[SampleId]) -> tuple[Any, ...]:
        try:
            namespace, name = alignment.split(".", 1)
        except ValueError as exc:
            raise ValueError(
                "Group alignment must be qualified, e.g. 'metadata.group_id'"
            ) from exc
        if namespace == "metadata":
            field = self._metadata[name]
            if field.granularity != "sample":
                raise ValueError("Group alignment must reference sample-level metadata")
            return tuple(field.values[sid] for sid in ids)
        if namespace in {"data", "context"}:
            return self.get_component(name, sample_ids=ids, role=namespace)
        raise ValueError(f"Invalid group alignment namespace: {namespace!r}")

    def get_metadata(
        self,
        names: Sequence[str],
        *,
        sample_ids: Sequence[SampleId] | None = None,
        resolution: MetadataResolution = "sample",
    ) -> Mapping[str, Mapping[SampleId, Any]] | Mapping[str, MetadataField]:
        ids = self._checked_ids(sample_ids)
        if resolution not in ("sample", "native"):
            raise ValueError(f"Unknown metadata resolution: {resolution!r}")
        result = {}
        for name in names:
            field = self._metadata[name]
            if resolution == "native":
                if field.granularity in ("sample", "intra_sample"):
                    field = replace(
                        field,
                        values={sid: deepcopy(field.values[sid]) for sid in ids},
                    )
                elif field.granularity == "group":
                    keys = self._alignment_values(field.alignment, ids)
                    field = replace(
                        field,
                        values={key: deepcopy(field.values[key]) for key in keys},
                    )
                else:
                    field = deepcopy(field)
                result[name] = field
                continue

            if field.granularity in ("sample", "intra_sample"):
                result[name] = {sid: deepcopy(field.values[sid]) for sid in ids}
            elif field.granularity == "group":
                keys = self._alignment_values(field.alignment, ids)
                result[name] = {
                    sid: deepcopy(field.values[key]) for sid, key in zip(ids, keys)
                }
            elif field.granularity == "collection":
                result[name] = {sid: deepcopy(field.values) for sid in ids}
        return result

    def select_samples(self, sample_ids: Sequence[SampleId]) -> PandasDataInterface:
        ids = self._checked_ids(sample_ids)
        meta = self.get_metadata(tuple(self._metadata), sample_ids=ids, resolution="native")
        return PandasDataInterface(
            self._data.loc[list(ids)].copy(deep=True),
            context=self._context.loc[list(ids)].copy(deep=True),
            metadata=meta,
        )

    def group_samples(
        self,
        name: str,
        *,
        role: InformationSpace = "metadata",
    ) -> Iterable[tuple[Hashable, PandasDataInterface]]:
        if role == "metadata":
            values = self.get_metadata([name], resolution="sample")[name]
            sequence = [values[sid] for sid in self.sample_ids]
        elif role in ("data", "context"):
            sequence = self.get_component(name, role=role)
        else:
            raise ValueError(f"Unsupported group role: {role!r}")
        groups: dict[Hashable, list[SampleId]] = {}
        for sid, key in zip(self.sample_ids, sequence):
            try:
                hash(key)
            except TypeError as exc:
                raise ValueError("Grouping requires a scalar, hashable field") from exc
            if not isinstance(key, (str, bytes, tuple)) and bool(pd.isna(key)):
                raise ValueError(f"Missing group identifier for sample {sid!r}")
            groups.setdefault(key, []).append(sid)
        for key, selected in groups.items():
            yield key, self.select_samples(selected)

    def replace_samples(self, updated: PandasDataInterface) -> PandasDataInterface:
        """Merge transformed samples; structural/schema changes are disallowed."""
        if not isinstance(updated, PandasDataInterface):
            raise TypeError("The Pandas backend expects an updated PandasDataInterface")
        ids = updated.sample_ids
        self._checked_ids(ids)
        new_views = {}
        for role in ("data", "context"):
            original = self._view(role)
            transformed = updated._view(role)
            if set(original.columns) != set(transformed.columns):
                raise ValueError("Group perturbation cannot change component schema")
            view = original.copy(deep=True)
            for name in original.columns:
                for sid in ids:
                    view.at[sid, name] = deepcopy(transformed.at[sid, name])
            new_views[role] = view

        fields = deepcopy(self._metadata)
        for name, field in updated._metadata.items():
            if field.granularity in {"group", "collection"}:
                original = fields.get(name)
                if original is None or original.granularity != field.granularity:
                    raise ValueError("Grouped perturbations cannot add structural metadata")
                # Only compare selected group entries: subsets legitimately
                # contain fewer keys than the full source collection.
                if field.granularity == "group":
                    for key, value in field.values.items():
                        if key not in original.values or original.values[key] != value:
                            raise ValueError("Grouped perturbations cannot modify group metadata")
                elif original.values != field.values:
                    raise ValueError("Grouped perturbations cannot modify collection metadata")
                continue
            original = fields.get(name)
            if original is None:
                fields[name] = MetadataField(
                    name,
                    field.granularity,
                    {sid: None for sid in self.sample_ids},
                    field.alignment,
                )
            elif original.granularity != field.granularity or original.alignment != field.alignment:
                raise ValueError("Perturbator changed metadata schema")
            merged = dict(fields[name].values)
            merged.update(deepcopy(field.values))
            fields[name] = replace(fields[name], values=merged)
        return PandasDataInterface(
            new_views["data"], context=new_views["context"], metadata=fields
        )

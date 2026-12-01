"""Dataset identification and selection, without reading sample contents.

A catalog describes *collections* of samples. Dataset attributes are distinct
from the sample-addressable metadata exposed by DataInterface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence


@dataclass(frozen=True)
class DatasetRecord:
    """Identify a dataset through an opaque source reference and attributes."""

    dataset_id: str
    source_ref: Any
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dataset_id or not isinstance(self.dataset_id, str):
            raise ValueError("dataset_id must be a non-empty string")
        # Snapshot the mapping; the record is otherwise shallowly immutable.
        object.__setattr__(self, "attributes", dict(self.attributes))


class DatasetCatalog:
    """A collection of uniquely identified dataset records."""

    def __init__(self, records: Iterable[DatasetRecord]) -> None:
        self._records = tuple(records)
        self._by_id = {record.dataset_id: record for record in self._records}
        if len(self._by_id) != len(self._records):
            raise ValueError("Duplicate dataset_id in catalog")

    def __iter__(self) -> Iterator[DatasetRecord]:
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

    @property
    def dataset_ids(self) -> tuple[str, ...]:
        """Return dataset IDs in catalog order."""
        return tuple(record.dataset_id for record in self._records)

    def get(self, dataset_id: str) -> DatasetRecord:
        """Retrieve a dataset record by its identity."""
        return self._by_id[dataset_id]

    def select(self, predicate: Callable[[DatasetRecord], bool]) -> DatasetCatalog:
        """Select datasets using any application-defined record predicate."""
        return DatasetCatalog(r for r in self._records if predicate(r))

    def filter_attributes(
        self,
        *,
        include: Mapping[str, Sequence[Any]] | None = None,
        exclude: Mapping[str, Sequence[Any]] | None = None,
    ) -> DatasetCatalog:
        """Filter dataset-level attributes by allowed/forbidden values."""
        include, exclude = include or {}, exclude or {}

        def matches(record: DatasetRecord) -> bool:
            return all(
                key in record.attributes and record.attributes[key] in values
                for key, values in include.items()
            ) and all(
                key not in record.attributes or record.attributes[key] not in values
                for key, values in exclude.items()
            )

        return self.select(matches)


def discover_filesystem(
    root: str | Path,
    *,
    hierarchy: Sequence[str] = (),
    extensions: Sequence[str] = (".csv", ".parquet"),
) -> DatasetCatalog:
    """Optional filesystem adapter: one file becomes one dataset record.

    If `hierarchy` is provided, only files at exactly that directory depth
    are included. The stable dataset ID is the root-relative file path.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if len(set(hierarchy)) != len(hierarchy):
        raise ValueError("Duplicate hierarchy field names")

    allowed = {extension.lower() for extension in extensions}
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        parents = relative.parts[:-1]
        if hierarchy and len(parents) != len(hierarchy):
            continue
        names = hierarchy or tuple(f"level_{i}" for i in range(len(parents)))
        attributes = dict(zip(names, parents))
        attributes["filename"] = path.name
        records.append(DatasetRecord(relative.as_posix(), path, attributes))
    return DatasetCatalog(records)

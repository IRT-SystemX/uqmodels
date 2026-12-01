"""Dataset-level preparation orchestration and optional persistence hooks.

The pipeline delegates sample transformations to DataPreparationEngine. Source
reading and output materialization are injected by the application.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

from .data_interface import DataInterface
from .data_preparation_engine import (
    DataPreparationEngine,
    EngineResult,
    OperationTrace,
    PreparationStep,
)
from .dataset_catalog import DatasetCatalog, DatasetRecord


@dataclass(frozen=True)
class PreparedDataset:
    """Prepared dataset with source reference and transformation provenance."""

    record: DatasetRecord
    variant: str
    data: DataInterface
    aggregates: Mapping[str, list[dict[str, Any]]]
    trace: tuple[OperationTrace, ...]
    output_ref: Any = None

    @property
    def dataset_id(self) -> str:
        return self.record.dataset_id


DataFactory = Callable[[DatasetRecord], DataInterface]
OutputHandler = Callable[[PreparedDataset], Any]


@dataclass
class PreparationPipeline:
    """Prepare independent nominal/stressed variants for selected datasets."""

    data_factory: DataFactory
    engine: DataPreparationEngine = field(default_factory=DataPreparationEngine)
    output_handler: OutputHandler | None = None

    def run(
        self,
        catalog: DatasetCatalog,
        *,
        variants: Mapping[str, Sequence[PreparationStep]],
    ) -> list[PreparedDataset]:
        """Build, transform and optionally persist each selected dataset.

        `data_factory` maps a source record to a DataInterface and can explicitly
        expose selected dataset attributes as sample metadata. No I/O is
        performed unless the injected factory or output handler does so.
        """
        if not variants or any(not variant for variant in variants):
            raise ValueError("Provide at least one named preparation variant")

        prepared = []
        for record in catalog:
            try:
                source = self.data_factory(record)
            except Exception as exc:
                raise RuntimeError(
                    f"DataInterface construction failed for {record.dataset_id!r}"
                ) from exc

            for variant, steps in variants.items():
                try:
                    # Isolate variants; DataInterface operations remain immutable.
                    current = source.select_samples(source.sample_ids)
                    result: EngineResult = self.engine.run(current, steps)
                    item = PreparedDataset(
                        record=record,
                        variant=variant,
                        data=result.data,
                        aggregates=result.aggregates,
                        trace=result.trace,
                    )
                    if self.output_handler is not None:
                        item = replace(item, output_ref=self.output_handler(item))
                except Exception as exc:
                    raise RuntimeError(
                        f"Preparation failed for dataset {record.dataset_id!r}, "
                        f"variant {variant!r}"
                    ) from exc
                prepared.append(item)

        return prepared

"""Domain-neutral example: group descriptors, group perturbations and metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_interface import DataInterface
from .descriptor import evaluate_descriptor
from .perturbator import apply_perturbator
from .pandas_interface import PandasDataInterface
from .strategies import GroupedScope, SampleScope, aggregate_results, broadcast_results


@dataclass(frozen=True)
class MeanDescriptor:
    """Compute the mean of one numeric information component."""

    component: str

    def compute(self, data: DataInterface) -> float:
        return float(np.mean(np.asarray(data.get_component(self.component), dtype=float)))


@dataclass(frozen=True)
class CenterPerturbator:
    """Subtract the selected unit's mean, preserving all sample identities."""

    component: str

    def apply(self, data: DataInterface) -> DataInterface:
        values = np.asarray(data.get_component(self.component), dtype=float)
        centered = values - values.mean()
        return data.with_components(
            {self.component: dict(zip(data.sample_ids, centered))},
            role="data",
            overwrite=True,
        )


def make_example_data() -> PandasDataInterface:
    """Build basic DataFrame samples with sidecar fine-grained metadata."""
    frame = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3", "s4"],
            "group_id": ["A", "A", "B", "B"],
            "value": [1.0, 3.0, 10.0, 14.0],
        }
    )
    data = PandasDataInterface.from_dataframe(
        frame,
        sample_id="sample_id",
        data_fields=["value"],
        metadata_fields=["group_id"],
    )

    # The native resolution of this metadata is finer than each sample.
    # The values may be stored in a sidecar; the API still exposes them by ID.
    return data.with_metadata(
        {
            "step_quality": {
                "s1": [1, 1, 0],
                "s2": [1, 1, 1],
                "s3": [0, 1, 0],
                "s4": [1, 0, 1],
            }
        },
        granularity="intra_sample",
        alignment="time_step",
    )


def demo() -> tuple[PandasDataInterface, PandasDataInterface, list[dict]]:
    """Demonstrate grouped execution, sample views and metadata preservation."""
    source = make_example_data()
    groups = GroupedScope("group_id", role="metadata")

    result = evaluate_descriptor(source, MeanDescriptor("value"), groups, name="group_mean")
    enriched = broadcast_results(source, result, target="context")

    # Group-specific centering differs from one global centering operation.
    perturbed = apply_perturbator(enriched, CenterPerturbator("value"), groups)

    # Same descriptor can be applied at sample granularity, without knowing
    # whether each sample is a scalar observation, window or other structure.
    sample_result = evaluate_descriptor(source, MeanDescriptor("value"), SampleScope(), name="sample_value")

    # Every sample still exposes its native fine-resolution metadata.
    assert perturbed.get_metadata(["step_quality"], sample_ids=["s1"])["step_quality"]["s1"] == [1, 1, 0]
    return enriched, perturbed, aggregate_results(sample_result)


if __name__ == "__main__":
    enriched, perturbed, per_sample = demo()
    print("Group means:", enriched.get_context(["group_mean"]))
    print("Centered data:", perturbed.get_component("value"))
    print("Per-sample results:", per_sample)

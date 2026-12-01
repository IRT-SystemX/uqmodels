"""Run generic scopes and integration policies on tabular example samples."""

import pandas as pd

from abench.data_preparation.data_interface import (
    Broadcast,
    Collect,
    DescriptorResult,
    GroupedScope,
    Merge,
    MetadataField,
    SampleScope,
    UnitPatch,
    UnitValue,
)
from custom_data_interface import SourceSchema, build_data_interface


def main() -> None:
    """Illustrate grouped enrichment, intra-sample metadata and perturbation."""
    frame = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "group": ["A", "A", "B"],
            "value": [2.0, 4.0, 9.0],
        }
    )
    data = build_data_interface(
        frame,
        SourceSchema(
            sample_id="sample_id", data_fields=("value",), metadata_fields=("group",)
        ),
    )
    data = data.add_metadata((
        MetadataField("campaign", "collection", "demo"),
        MetadataField("device", "group", {"A": "d1", "B": "d2"}, "metadata.group"),
        MetadataField(
            "step_quality", "intra_sample",
            {"s1": [1, 1, 0], "s2": [1, 1, 1], "s3": [0, 1, 1]},
            "time_step",
        ),
    ))

    # Grouped descriptor: computation is independent of its execution scope.
    values = []
    for unit in data.iter_units(GroupedScope("group")):
        sample_values = unit.data.get_components(("value",))["value"]
        mean = sum(sample_values.values()) / len(sample_values)
        values.append(UnitValue(unit.unit_id, unit.sample_ids, mean))
    result = DescriptorResult("group_mean", tuple(values))

    grouped_results = data.integrate_results(result, Collect())
    enriched = data.integrate_results(result, Broadcast(target="context"))

    # Sample-scope perturbation: explicitly provide modified component values.
    patches = []
    for unit in enriched.iter_units(SampleScope()):
        sample_id = unit.sample_ids[0]
        value = unit.data.get_components(("value",))["value"][sample_id]
        patches.append(UnitPatch(
            unit_id=unit.unit_id,
            sample_ids=unit.sample_ids,
            data_updates={"value": {sample_id: value + 1.0}},
        ))
    perturbed = enriched.integrate_results(patches, Merge())

    print("Group descriptor results:", grouped_results)
    print("Context:", enriched.get_components(("group_mean",), role="context"))
    print("Perturbed values:", perturbed.get_components(("value",)))
    print("Original values:", data.get_components(("value",)))
    print("Native time-step labels:", data.get_metadata(("step_quality",)))


if __name__ == "__main__":
    main()

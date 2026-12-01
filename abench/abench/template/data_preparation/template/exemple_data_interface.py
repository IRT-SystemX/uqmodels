"""Run a small DataInterface example with group and intra-sample metadata."""

import pandas as pd

from abench.data_preparation.data_interface import MetadataField
from template.data_preparation.custom_data_interface import SourceSchema, build_data_interface


def main():
    frame = pd.DataFrame({
        "sample_id": ["s1", "s2", "s3"],
        "value": [2.0, 4.0, 6.0],
        "condition": ["normal", "normal", "shifted"],
        "group_id": ["g1", "g1", "g2"],
    })
    data = build_data_interface(
        frame,
        SourceSchema(
            sample_id="sample_id",
            data_fields=("value",),
            context_fields=("condition",),
            metadata_fields=("group_id",),
        ),
    )
    data = data.with_metadata([
        MetadataField("campaign", "collection", "campaign_A"),
        MetadataField("device_gain", "group", {"g1": 1.0, "g2": 2.0},
                      alignment="metadata.group_id"),
        MetadataField("step_quality", "intra_sample", {
            "s1": [1, 1, 0], "s2": [1, 1], "s3": [0, 1, 1, 1],
        }, alignment="time_step"),
    ])
    selected = data.select_samples(["s3", "s1"])
    print(selected.sample_ids)
    print(selected.get_metadata(["device_gain", "step_quality"]))
    return selected


if __name__ == "__main__":
    main()

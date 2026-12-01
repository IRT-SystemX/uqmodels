"""Application template: map source objects to Abench's DataInterface.

Customize sample construction, information roles and native metadata fields.
This file should not reimplement generic selection or metadata resolution.
"""

from dataclasses import dataclass

import pandas as pd

from abench.data_preparation.data_interface import (
    MetadataField,
    PandasDataInterface,
)


@dataclass(frozen=True)
class SourceSchema:
    """Declare how source fields map to application-defined samples."""

    sample_id: str
    data_fields: tuple[str, ...]
    context_fields: tuple[str, ...] = ()
    metadata_fields: tuple[str, ...] = ()


def build_data_interface(frame: pd.DataFrame, schema: SourceSchema) -> PandasDataInterface:
    """Build a sample-oriented interface from a simple tabular source.

    TEMPLATE CUSTOMIZATION
    ----------------------
    - Define sample boundaries (one row per sample in this example).
    - Assign source fields to data, context and metadata semantic spaces.
    - Use native-resolution metadata fields for structured annotations.
    - Replace this adapter if application samples are not tabular rows.
    """
    # TODO [CUSTOMIZE]: Replace row-based sample construction if necessary.
    fields = (
        schema.sample_id,
        *schema.data_fields,
        *schema.context_fields,
        *schema.metadata_fields,
    )
    if len(fields) != len(set(fields)):
        raise ValueError("Source fields must have distinct semantic assignments")
    missing = set(fields).difference(frame.columns)
    if missing:
        raise KeyError(f"Source fields not found: {sorted(missing)}")

    indexed = frame.set_index(schema.sample_id)
    metadata = {
        name: MetadataField(
            name=name,
            granularity="sample",
            values=indexed[name].to_dict(),
        )
        for name in schema.metadata_fields
    }
    return PandasDataInterface(
        indexed.loc[:, list(schema.data_fields)],
        context=indexed.loc[:, list(schema.context_fields)],
        metadata=metadata,
    )


def extend_metadata(data: PandasDataInterface) -> PandasDataInterface:
    """Illustrate group and intra-sample metadata independently of storage."""
    # TODO [CUSTOMIZE]: Declare actual group membership and native annotations.
    # Example only: use schema-specific group identifiers in your application.
    return data

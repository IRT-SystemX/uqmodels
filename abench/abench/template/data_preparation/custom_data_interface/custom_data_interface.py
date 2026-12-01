"""CUSTOM TEMPLATE — construct application-defined samples (Pandas example).

TEMPLATE CUSTOMIZATION
----------------------
- Define sample boundaries and stable identifiers.
- Map source information into data, context and metadata roles.
- Replace PandasDataInterface with a specialized backend if required.
- Keep grouping, scopes and integration policies in the Abench source layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from abench.data_preparation.data_interface import MetadataField
from abench.data_preparation.pandas_interface import PandasDataInterface


@dataclass(frozen=True)
class SourceSchema:
    """Declare the semantic interpretation of a simple tabular source."""

    sample_id: str
    data_fields: tuple[str, ...]
    context_fields: tuple[str, ...] = ()
    metadata_fields: tuple[str, ...] = ()


def build_data_interface(frame: pd.DataFrame, schema: SourceSchema) -> PandasDataInterface:
    """Map one DataFrame row to one application-defined sample."""
    # TODO [CUSTOMIZE]: Replace row-based samples with structured samples if needed.
    fields = (
        schema.sample_id,
        *schema.data_fields,
        *schema.context_fields,
        *schema.metadata_fields,
    )
    if len(fields) != len(set(fields)):
        raise ValueError("A source field cannot belong to multiple information spaces")
    missing = set(fields).difference(frame.columns)
    if missing:
        raise KeyError(f"Missing source fields: {sorted(missing)}")

    indexed = frame.set_index(schema.sample_id, drop=True)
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

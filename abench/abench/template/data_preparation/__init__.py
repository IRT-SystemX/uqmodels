"""Sample-centric, backend-independent data preparation contracts for Abench."""

from .data_interface import DataInterface, MetadataField
from .descriptor import CallableDescriptor, Descriptor, evaluate_descriptor
from .perturbator import CallablePerturbator, Perturbator, apply_perturbator
from .strategies import (
    DescriptorResult, GlobalScope, GroupedScope, SampleScope,
    aggregate_results, broadcast_results,
)
from .pandas_interface import PandasDataInterface

__all__ = [
    "DataInterface", "MetadataField", "Descriptor", "CallableDescriptor",
    "Perturbator", "CallablePerturbator", "PandasDataInterface",
    "GlobalScope", "GroupedScope", "SampleScope", "DescriptorResult",
    "evaluate_descriptor", "apply_perturbator", "aggregate_results",
    "broadcast_results",
]

"""Contract tests for sample-centric data preparation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from datapréparation import (
    CallableDescriptor,
    GlobalScope,
    GroupedScope,
    MetadataField,
    PandasDataInterface,
    SampleScope,
    aggregate_results,
    apply_perturbator,
    broadcast_results,
    evaluate_descriptor,
)
from datapréparation.example import CenterPerturbator, MeanDescriptor, make_example_data
from datapréparation.strategies import DescriptorResult, UnitValue


def test_grouped_descriptor_and_broadcast():
    source = make_example_data()
    grouped = GroupedScope("group_id")
    result = evaluate_descriptor(source, MeanDescriptor("value"), grouped, name="mean")
    assert [entry.value for entry in result.values] == [2.0, 12.0]
    enriched = broadcast_results(source, result)
    assert enriched.get_context(["mean"])["mean"] == (2.0, 2.0, 12.0, 12.0)
    assert source.component_names(role="context") == ()
    assert aggregate_results(result)[0]["unit_id"] == "A"


def test_grouped_perturbation_is_local_and_immutable():
    source = make_example_data()
    result = apply_perturbator(
        source, CenterPerturbator("value"), GroupedScope("group_id")
    )
    assert result.sample_ids == source.sample_ids
    assert result.get_component("value") == (-1.0, 1.0, -2.0, 2.0)
    assert source.get_component("value") == (1.0, 3.0, 10.0, 14.0)
    assert result.get_metadata(["step_quality"])["step_quality"]["s1"] == [1, 1, 0]


def test_native_resolution_and_sample_selection():
    source = make_example_data()
    selected = source.select_samples(["s4", "s1"])
    resolved = selected.get_metadata(["step_quality"])
    assert list(resolved["step_quality"]) == ["s4", "s1"]
    assert resolved["step_quality"]["s4"] == [1, 0, 1]
    native = selected.get_metadata(["step_quality"], resolution="native")["step_quality"]
    assert native.granularity == "intra_sample"
    assert native.alignment == "time_step"
    assert list(native.values) == ["s4", "s1"]


def test_group_level_metadata_is_resolved_by_sample():
    source = make_example_data().with_metadata(
        {"group_site": {"A": "north", "B": "south"}},
        granularity="group",
        alignment="metadata.group_id",
    )
    values = source.get_metadata(["group_site"], sample_ids=["s3", "s1"])
    assert values["group_site"] == {"s3": "south", "s1": "north"}
    chosen = source.select_samples(["s1", "s2"])
    field = chosen.get_metadata(["group_site"], resolution="native")["group_site"]
    assert field.values == {"A": "north"}


def test_context_metadata_data_are_distinct():
    source = make_example_data()
    new = source.with_metadata(
        {"category": {sid: "normal" for sid in source.sample_ids}},
    ).with_components({"region": {sid: "r1" for sid in source.sample_ids}})
    assert "category" not in new.component_names(role="context")
    assert "region" in new.component_names(role="context")
    assert new.get_metadata(["category"])["category"]["s1"] == "normal"
    with pytest.raises(ValueError, match="overwrite=False"):
        new.with_metadata({"category": {sid: "x" for sid in new.sample_ids}})


def test_sample_scope_and_global_scope():
    source = make_example_data()
    descriptor = CallableDescriptor(lambda d: len(d.sample_ids))
    single = evaluate_descriptor(source, descriptor, SampleScope(), name="cardinality")
    whole = evaluate_descriptor(source, descriptor, GlobalScope(), name="cardinality")
    assert len(single.values) == 4
    assert [x.value for x in single.values] == [1] * 4
    assert len(whole.values) == 1 and whole.values[0].value == 4


def test_ambiguous_broadcast_is_rejected():
    source = make_example_data()
    result = DescriptorResult(
        "score",
        (
            UnitValue("a", ("s1", "s2"), 1),
            UnitValue("b", ("s2", "s3", "s4"), 2),
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous broadcast"):
        broadcast_results(source, result)


def test_group_perturbations_reject_structural_changes():
    from datapréparation.perturbator import CallablePerturbator

    source = make_example_data()
    scope = GroupedScope("group_id")
    bad = CallablePerturbator(lambda data: data.select_samples(data.sample_ids[:1]))
    with pytest.raises(ValueError, match="changed sample IDs"):
        apply_perturbator(source, bad, scope)


def test_nested_metadata_value_does_not_alias_source():
    source = make_example_data()
    picked = source.get_metadata(["step_quality"])
    picked["step_quality"]["s1"][0] = 999
    assert source.get_metadata(["step_quality"])["step_quality"]["s1"] == [1, 1, 0]


def test_intra_sample_signal_arrays_are_not_forced_to_scalars():
    frame = pd.DataFrame({
        "sample_id": ["w1", "w2"],
        "signal": [np.array([1, 2, 3]), np.array([4, 5, 6])],
    })
    data = PandasDataInterface.from_dataframe(frame, sample_id="sample_id", data_fields=["signal"])
    data = data.with_metadata({
        "step_label": {"w1": ["a", "b", "b"], "w2": ["b", "a", "a"]}
    }, granularity="intra_sample", alignment="time_step")
    selected = data.select_samples(["w2"])
    assert np.array_equal(selected.get_component("signal")[0], np.array([4, 5, 6]))
    assert selected.get_metadata(["step_label"])["step_label"]["w2"] == ["b", "a", "a"]


def test_group_perturbator_may_add_sample_metadata():
    from datapréparation.perturbator import CallablePerturbator

    source = make_example_data()

    def annotate(data):
        return data.with_metadata({
            "processed": {sid: True for sid in data.sample_ids}
        })

    result = apply_perturbator(source, CallablePerturbator(annotate), GroupedScope("group_id"))
    assert result.get_metadata(["processed"])["processed"] == dict.fromkeys(source.sample_ids, True)

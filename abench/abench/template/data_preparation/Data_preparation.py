"""
======================================================================
Abench - Data Preparation Template (Phase 1)
======================================================================
Purpose
-------
Prepare datasets and an Abench DataExperiment from an existing filesystem
hierarchy, using Abench APIs rather than introducing a new data engine.

Workflow
--------
1. Optionally construct datasets from a raw source; discover and filter them.
2. Attach provenance metadata and enrich descriptors.
3. Optionally create perturbed dataset variants in separate folders.
4. Build an Abench DataExperiment using the project's existing factory.

The CUSTOM WORKFLOW sections are the intended customization points.
IMPORTANT: augment_csvs_with_metadata currently REWRITES its source files.
Work on a prepared copy of your raw data if preservation is required.
======================================================================
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from abench.store.data_management import (
    apply_perturbations,
    augment_csvs_with_metadata,
    explore_csv_hierarchy,
    filter_metadata,
)
from abench.store.store import read, write

# TODO [CUSTOMIZE]: Adapt this import to your project layout.
from src.descriptor import (
    add_attack_category,
    add_scene_id,
    calculate_length,
    compute_sequence_neighbors,
    direction_to_center,
    macro_id,
    roundabout_dist,
    roundabout_zone,
)


# =====================================================================
# BEGIN CUSTOM WORKFLOW -- DESCRIPTORS AND PERTURBATION CONFIGURATION
# =====================================================================


def build_enrichment_config() -> dict[str, Any]:
    """Configure domain-specific metadata and group descriptors."""
    # TODO [CUSTOMIZE]: Define scene-dependent parameters and descriptors.
    scene_centers = {
        "dataset1": (-20.5, 14.5, 21, 36.0),
        "dataset10": (7.5, 18.5, 11.5, 23),
        "datasetsyn1": (0, 0, 25, 35),
    }
    return {
        "macro_descriptors": {
            "seqId": macro_id,
            "sceneId": add_scene_id,
            "cat_attack": add_attack_category,
            "n_neighbour": partial(compute_sequence_neighbors, time_col="ts"),
        },
        "group_descriptors": {
            "length": partial(
                calculate_length,
                x_col="positionX",
                y_col="positionY",
                time_col="ts",
                assume_sorted=True,
            ),
            "dist_center": partial(
                roundabout_dist,
                cfg=scene_centers,
                x_col="positionX",
                y_col="positionY",
                scene_col="sceneId",
            ),
            "zone": partial(
                roundabout_zone,
                cfg=scene_centers,
                x_col="positionX",
                y_col="positionY",
                scene_col="sceneId",
            ),
            "direction": partial(
                direction_to_center,
                cfg=scene_centers,
                x_col="positionX",
                y_col="positionY",
                scene_col="sceneId",
                time_col="ts",
            ),
        },
        "quantize": {
            "length": ("quantile", [0, 0.50, 0.75, 0.90, 1.0]),
            "dist_center": ("quantile", [0, 0.10, 0.20, 0.40, 0.60, 0.80, 0.90, 1]),
            "direction": ("quantile", [0, 0.10, 0.20, 0.40, 0.60, 0.80, 0.90, 1]),
        },
        "Id_group": "seqId",
        "time_col": "ts",
    }


def build_perturbation_config() -> Mapping[str, dict[str, Any]]:
    """Return scenario name -> apply_perturbations keyword arguments."""
    # TODO [CUSTOMIZE]: Register your domain-specific perturbation functions.
    # Example:
    # return {
    #     "noisy": {
    #         "macro_perturbation": {"noise": add_position_noise},
    #         "group_perturbation": {},
    #         "Id_col": "seqId",
    #         "time_col": "ts",
    #     },
    # }
    return {}


# =====================================================================
# END CUSTOM WORKFLOW -- STANDARD DATA PREPARATION BELOW
# =====================================================================


def select_source_metadata(
    data_root: str | Path,
    datasets: Sequence[str],
    sets: Sequence[str],
) -> pd.DataFrame:
    """Discover and select source files from the Abench dataset hierarchy."""
    metadata = explore_csv_hierarchy(str(data_root), ["dataset", "set"])
    if metadata.empty:
        raise ValueError(f"No CSV/Parquet files found under {data_root}")

    selected = filter_metadata(
        metadata,
        constraint_selection_list=[
            ("dataset", list(datasets)),
            ("set", list(sets)),
        ],
    )
    if selected.empty:
        raise ValueError("No source files match the dataset/set selection")
    if selected["path"].duplicated().any():
        raise ValueError("Source selection contains duplicate file paths")
    return selected


def enrich_source_datasets(
    selected_metadata: pd.DataFrame,
    enrich_params: Mapping[str, Any],
) -> None:
    """Enrich selected source files in place via the existing Abench API."""
    augment_csvs_with_metadata(
        metadata_df=selected_metadata,
        columns_to_add=["dataset", "set", "filename"],
        enrich_params=dict(enrich_params),
    )


def generate_perturbed_datasets(
    selected_metadata: pd.DataFrame,
    output_root: str | Path,
    perturbations: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Create perturbation variants while retaining dataset/set hierarchy."""
    generated: set[str] = set()

    for row in selected_metadata.itertuples(index=False):
        source = Path(row.path)
        source_dataset = str(row.dataset)
        original = read(str(source.parent), [source.name])

        for scenario, params in perturbations.items():
            # Use a separate dataset name to avoid replacing the source.
            variant_dataset = f"{source_dataset}_{scenario}"
            if variant_dataset == source_dataset:
                raise ValueError("Perturbation must use a distinct dataset name")

            result = apply_perturbations(original.copy(), **params)
            if not isinstance(result, pd.DataFrame):
                raise TypeError(f"Perturbation {scenario!r} did not return a DataFrame")

            # TODO [CUSTOMIZE]: Recompute any labels/descriptors that must
            # describe the PERTURBED values rather than the source values.
            result["source_dataset"] = source_dataset
            result["dataset"] = variant_dataset
            result["perturbation"] = scenario

            write(
                str(output_root),
                [variant_dataset, str(row.set), source.name],
                result,
            )
            generated.add(variant_dataset)

    return sorted(generated)


def run_data_preparation(
    data_root: str | Path,
    source_datasets: Sequence[str],
    sets: Sequence[str],
    *,
    experiment_factory: Callable[[dict[str, Any]], Any],
    benchmark_config: Mapping[str, Any],
    raw_source: str | Path | None = None,
    dataset_builder: Callable[[Path, Path], None] | None = None,
    enrich: bool = True,
    perturbations: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[Any, pd.DataFrame, list[str]]:
    """Run data preparation and delegate loader construction to the project."""
    # TODO [CUSTOMIZE]: Optionally convert raw data into dataset/set files.
    # A dataset_builder receives (raw_source, data_root) and writes the tree.
    if dataset_builder is not None:
        if raw_source is None:
            raise ValueError("raw_source is required with dataset_builder")
        dataset_builder(Path(raw_source), Path(data_root))

    metadata = select_source_metadata(data_root, source_datasets, sets)

    if enrich:
        enrich_source_datasets(metadata, build_enrichment_config())

    generated = generate_perturbed_datasets(
        metadata,
        output_root=data_root,
        perturbations=perturbations or {},
    )

    # TODO [CUSTOMIZE]: Set up datasets, folds and validation_config in
    # benchmark_config. Keep each fold's scalers trained only on its training
    # data to avoid train/test or healthy/perturbed domain leakage.
    config = deepcopy(dict(benchmark_config))
    config["data_path"] = str(data_root)
    experiment = experiment_factory(config)
    return experiment, metadata, generated


# =====================================================================
# EXAMPLE USAGE (adapt import paths and the benchmark configuration)
# =====================================================================
# from src.data_loader import get_DataExperiment
#
# ABDataExperiment, source_metadata, perturbed_dataset_names = run_data_preparation(
#     data_root="final_data",
#     source_datasets=["20260615_site1", "20260615_site10", "site_syn1"],
#     sets=("set_1", "set_2", "set_3"),
#     experiment_factory=get_DataExperiment,
#     benchmark_config=config_benchmark,
#     enrich=True,
#     perturbations=build_perturbation_config(),
# )
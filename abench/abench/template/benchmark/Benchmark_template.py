"""
====================================================================
Abench - Custom Experiment Template
====================================================================

Purpose
-------
Provide a reusable structure for custom experimental workflows
leveraging Abench DataLoaders, Components, and Storage API.

Design principles
-----------------
- Keep experiment-specific logic outside the native benchmark.
- Reuse Abench abstractions for data access and result storage.
- Separate component preparation, adaptation, and inference.
- Preserve compatibility with Abench evaluation mechanisms.
- Allow full customization of model workflows.

Customization points
--------------------
1. prepare_component()    : Component initialization or loading.
2. adapt_component()      : Custom training or adaptation workflow.
3. predict_with_loader()  : Model inference using Abench DataLoaders.
4. run_custom_experiment(): Experimental orchestration.
====================================================================
"""

import time
from copy import deepcopy
from typing import Any

import pandas as pd
import numpy as np

from abench.store import api
from abench.utils import stack_iterable_output

# ====================================================================
# CUSTOM WORKFLOW — COMPONENT PREPARATION
# ====================================================================

def prepare_component(
    source_storing: Any,
    trainset_name: str,
    component_name: str,
    Component_class: type,
):
    """Restore the model associated with the current fold."""
    # Example: reuse an existing trained component.
    # Alternative: return Component_class(**your_configuration)
    return api.get_component(
        source_storing, trainset_name, component_name, Component_class
    )

# ====================================================================
# 2. CUSTOM COMPONENT WORKFLOW
# ====================================================================

def collect_train_input(ABloader) -> np.ndarray:
    """
    Collect and concatenate training features from an Abench loader.

    TEMPLATE CUSTOMIZATION
    ----------------------
    - Adapt the extraction of ABdata to the expected model inputs.
    - Adapt the aggregation strategy (concatenation, sampling, etc.).
    - Preserve the output structure required by the component.
    """

    # TODO [CUSTOMIZE]: Extract the relevant inputs from each batch.
    # Example: ABdata[0] contains the model input features.
    batches = [
        np.asarray(ABdata[0])
        for ABdata, _, _ in ABloader
    ]

    if not batches:
        raise ValueError(
            f"Empty training loader: {ABloader.get_setname()}"
        )

    # TODO [CUSTOMIZE]: Adapt aggregation to the model input structure.
    return np.concatenate(batches, axis=0)


# ====================================================================
# CUSTOM WORKFLOW — COMPONENT ADAPTATION
# ====================================================================

def adapt_component(component, ABtrainloader, scenario: str) -> float:
    """
    Apply scenario-specific adaptation and return execution time.

    TEMPLATE CUSTOMIZATION
    ----------------------
    - Define the experimental scenarios and their corresponding operations.
    - Adapt component methods (fit, fit_scorers, fine-tuning, etc.).
    - Configure scenario-specific training parameters.
    - Use the ABtrainloader for training/adaptation data.
    - Keep timing measurement for consistent experiment reporting.
    """

    target_arg = ABtrainloader.get_target_arg() or {}
    start = time.perf_counter()

    # TODO [CUSTOMIZE]: Define experimental scenarios and workflows.

    if scenario == "frozen":
        # Example: reuse the pretrained component without adaptation.
        pass

    elif scenario == "fit":
        # Example: native Abench batch-wise training.
        # TODO [CUSTOMIZE]: Adapt the training method and its arguments.
        for ABdata, _, _ in ABtrainloader:
            component.fit(*ABdata, **target_arg)

    elif scenario == "recalibrated":
        # Example: recalibrate scoring components without retraining.
        # TODO [CUSTOMIZE]: Adapt data collection and calibration method.
        X_train = collect_train_input(ABtrainloader)
        component.fit_scorers(X_train)

    elif scenario == "retrained":
        # Example: fine-tune a pretrained component.
        # TODO [CUSTOMIZE]: Set model-specific training parameters.
        X_train = collect_train_input(ABtrainloader)
        component.model.fit_kwargs["epochs"] = 100
        component.fit(X_train)

    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")

    # Keep execution timing for experiment tracking.
    return time.perf_counter() - start

# ====================================================================
# CUSTOM WORKFLOW — COMPONENT INFERENCE
# ====================================================================

def predict_with_loader(component, ABloader):
    """
    Run component inference using an Abench DataLoader.

    TEMPLATE CUSTOMIZATION
    ----------------------
    - Adapt the prediction method and its arguments to the component.
    - Optionally use ABcontext and ABmetadata during inference.
    - Adapt output aggregation to the structure of model predictions.
    - Preserve execution timing for consistent experiment reporting.
    """

    target_arg = ABloader.get_target_arg() or {}
    outputs = []

    start = time.perf_counter()

    # TODO [CUSTOMIZE]: Adapt the inference method and input arguments.
    # Example: standard Abench batch-wise prediction.
    for ABdata, ABcontext, ABmetadata in ABloader:
        outputs.append(
            component.predict(*ABdata, **target_arg)
        )

    duration = time.perf_counter() - start

    if not outputs:
        raise ValueError(
            f"Empty evaluation loader: {ABloader.get_setname()}"
        )

    # TODO [CUSTOMIZE]: Adapt output aggregation if needed.
    # Default: stack batch predictions using Abench utilities.
    return stack_iterable_output(outputs), duration


# ====================================================================
# 4. EXPERIMENT ORCHESTRATION
# ====================================================================

# ====================================================================
# CUSTOM EXPERIMENT — ORCHESTRATION & STORAGE
# ====================================================================

def run_custom_experiment(
    storing,
    results_storing,
    ABDataExperiment,
    component_name,
    Component_class,
    *,
    scenarios=("fit",),
    store=True,
    verbose=1,
):
    """
    Execute custom component workflows across Abench folds.

    For each fold:
      1. Prepare an independent component for each scenario.
      2. Apply the custom training/adaptation workflow.
      3. Store the resulting component.
      4. Evaluate on the predefined Abench test loaders.
      5. Store predictions and execution metadata.

    TEMPLATE CUSTOMIZATION
    ----------------------
    - Define experimental scenarios and their execution order.
    - Customize component identification and storage conventions.
    - Adapt the experimental loop if additional execution stages are needed.
    - Optionally extend execution metadata and result tracking.
    - Preserve Abench storage conventions for evaluation compatibility.

    Returns
    -------
    pd.DataFrame
        Execution summary with timings and experiment identifiers.
    """

    records = []

    # TODO [CUSTOMIZE]: Register the experiment and associated DataLoaders.
    # Recommended when results are stored in a separate storage location.
    if store:
        api.store_ABDataExperiment(
            results_storing,
            ABDataExperiment,
            store_loaders=True,
        )

    # ------------------------------------------------------------
    # EXPERIMENT LOOP — FOLDS
    # ------------------------------------------------------------
    for fold, (ABtrainloader, ABtestloader_set) in enumerate(
        deepcopy(ABDataExperiment), start=1
    ):
        trainset_name = ABtrainloader.get_setname()

        if verbose:
            print(f"\nFold {fold}: {trainset_name}")

        # --------------------------------------------------------
        # SCENARIO LOOP
        # --------------------------------------------------------
        # TODO [CUSTOMIZE]: Adapt scenario iteration if needed.
        # Example: frozen, fit, recalibrated, retrained.
        for scenario in scenarios:

            # TODO [CUSTOMIZE]: Define unique component identifiers.
            # Default: original component name + scenario.
            variant_name = f"{component_name}_{scenario}"

            # TODO [CUSTOMIZE]: Adapt component initialization.
            # Default: load the component associated with this fold.
            component = prepare_component(
                storing,
                trainset_name,
                component_name,
                Component_class,
            )

            try:
                # ------------------------------------------------
                # COMPONENT ADAPTATION
                # ------------------------------------------------
                # TODO [CUSTOMIZE]: Apply scenario-specific workflow.
                # Examples: no adaptation, fit, calibration, fine-tuning.
                # adapt_component returns the elapsed time.
                time_fit = adapt_component(
                    component,
                    deepcopy(ABtrainloader),
                    scenario,
                )

                # Store the adapted component using Abench API.
                if store:
                    api.store_component(
                        results_storing,
                        trainset_name,
                        variant_name,
                        component,
                    )

                # ------------------------------------------------
                # EVALUATION LOOP — TEST DATASETS
                # ------------------------------------------------
                for ABtestloader in ABtestloader_set:

                    testset_name = ABtestloader.get_setname()

                    # TODO [CUSTOMIZE]: Adapt the inference workflow.
                    # Default: batch-wise prediction with Abench loader.
                    output, time_pred = predict_with_loader(
                        component,
                        ABtestloader,
                    )

                    # Store predictions using standard Abench API.
                    # Keep this structure for evaluation compatibility.
                    if store:
                        api.store_output(
                            results_storing,
                            trainset_name,
                            variant_name,
                            testset_name,
                            output,
                            time_pred,
                            time_fit,
                        )

                    # TODO [CUSTOMIZE]: Extend execution metadata.
                    # Example: adaptation strategy, parameters, metrics.
                    records.append({
                        "fold": fold,
                        "trainset": trainset_name,
                        "testset": testset_name,
                        "scenario": scenario,
                        "component": variant_name,
                        "time_fit": time_fit,
                        "time_pred": time_pred,
                    })

                    if verbose:
                        print(
                            f"  {scenario} | {testset_name} "
                            f"| {time_pred:.2f}s"
                        )

            finally:
                # TODO [CUSTOMIZE]: Adapt resource cleanup if needed.
                # Example: release GPU memory or close model sessions.
                if hasattr(component, "delete"):
                    component.delete()
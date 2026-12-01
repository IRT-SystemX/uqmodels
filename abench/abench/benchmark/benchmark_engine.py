"""Adaptive component execution for Abench.

This module is additive: it does not replace the historical benchmark.py.
The native new -> fit -> predict workflow remains the default.

Responsibilities
----------------
prepare_component: construct or restore a fold-specific component.
apply_component: run ONE operation, collect outputs and execution metadata.
train_and_inference: orchestrate folds, operations, prediction and persistence.

Legacy ABcomponent_*_and_store entry points are retained as thin adapters,
but train_and_inference no longer uses them.
"""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

from abench.store import api
from abench.utils import stack_iterable_output


@dataclass(frozen=True)
class OperationResult:
    """Output and execution statistics for one component operation."""

    method: str
    duration: float
    n_batches: int
    mode: str
    output: Any = None


def prepare_component(
    Component_class,
    *,
    storing,
    trainset_name: str,
    component_name: str,
    dict_submodule: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
):
    """Construct or restore a component, optionally applying a setup callback.

    Supported configuration keys:
        source: 'new' (default) or 'stored'.
        source_storing: storage containing source checkpoints.
        source_trainset_name: source fold ID (defaults to current fold).
        source_component_name: original model name.
        configure: optional callable(component) -> None.

    'configure' may set nested training options before any operation runs.
    """
    config = dict(config or {})
    source = config.get("source", "new")

    if source == "new":
        if dict_submodule is None:
            raise ValueError("dict_submodule is required for source='new'")
        component = Component_class(**dict_submodule)
    elif source == "stored":
        component = api.get_component(
            config.get("source_storing", storing),
            config.get("source_trainset_name", trainset_name),
            config.get("source_component_name", component_name),
            Component_class,
        )
    else:
        raise ValueError(f"Unsupported component source: {source!r}")

    configure = config.get("configure")
    if configure is not None:
        if not callable(configure):
            raise TypeError("config['configure'] must be callable")
        try:
            configure(component)
        except Exception as exc:
            raise RuntimeError(
                f"Component configuration failed for {component_name!r} "
                f"(fold={trainset_name!r})"
            ) from exc
    return component

	def apply_component(
    component,
    ABloader,
    operation: Mapping[str, Any],
) -> OperationResult:
    """Execute one component operation without any persistence side effects.

    Operation specification:
        method: name of a callable component method (required).
        mode: 'batch' (default) or 'full'.
        kwargs: extra method keyword arguments.
        use_target_arg: whether to pass loader target arguments; defaults
            to True for fit/predict and False for other methods.
        collect_fn: required in 'full' mode; maps a loader to input or tuple
            of positional inputs. Define a collector that respects data order.
        max_samples: optional limit for 'full' mode, applied to every input.
        copy_loader: default True except for predict, which uses the loader
            directly to preserve existing benchmark behavior.

    Returned outputs are stacked for 'predict' (native Abench behavior).
    Outputs from other methods are intentionally ignored.
    """
    if "method" not in operation:
        raise ValueError("Operation must specify a 'method'")

    method_name = operation["method"]
    method = getattr(component, method_name, None)
    if not callable(method):
        raise AttributeError(f"Component method not found: {method_name!r}")

    mode = operation.get("mode", "batch")
    if mode not in {"batch", "full"}:
        raise ValueError(f"Unsupported operation mode: {mode!r}")

    use_target_arg = operation.get(
        "use_target_arg", method_name in {"fit", "predict"}
    )
    target_args = ABloader.get_target_arg() or {} if use_target_arg else {}
    if not isinstance(target_args, Mapping):
        raise TypeError("ABloader.get_target_arg() must be a mapping or None")
    method_kwargs = {**target_args, **dict(operation.get("kwargs") or {})}

    loader = deepcopy(ABloader) if operation.get(
        "copy_loader", method_name != "predict"
    ) else ABloader
    n_batches = 0
    outputs = []
    started = time.perf_counter()

    try:
        if mode == "batch":
            for ABdata, _, _ in loader:
                result = method(*ABdata, **method_kwargs)
                n_batches += 1
                if method_name == "predict":
                    outputs.append(result)
            if n_batches == 0:
                raise ValueError("DataLoader yielded no batches")

        else:
            collect_fn = operation.get("collect_fn")
            if not callable(collect_fn):
                raise ValueError("'full' mode requires a callable collect_fn")
            data = collect_fn(loader)
            args = data if isinstance(data, tuple) else (data,)
            limit = operation.get("max_samples")
            if limit is not None:
                if not isinstance(limit, int) or limit <= 0:
                    raise ValueError("max_samples must be a positive integer")
                args = tuple(x.iloc[:limit] if hasattr(x, "iloc") else x[:limit]
                             for x in args)
            result = method(*args, **method_kwargs)
            n_batches = 1
            if method_name == "predict":
                outputs.append(result)

    except Exception as exc:
        raise RuntimeError(
            f"Operation {method_name!r} failed on loader "
            f"{ABloader.get_setname()!r} (mode={mode!r}, "
            f"processed_batches={n_batches})"
        ) from exc

    duration = time.perf_counter() - started
    output = None
    if method_name == "predict":
        output = stack_iterable_output(outputs) if mode == "batch" else outputs[0]

    return OperationResult(
        method=method_name,
        duration=duration,
        n_batches=n_batches,
        mode=mode,
        output=output,
    )

def train_and_inference(
    storing,
    ABDataExperiment,
    component_name,
    Component_class,
    dict_submodule=None,
    skip_train=False,
    verbose=0,
    *,
    preparation_config: Mapping[str, Any] | None = None,
    operations: Sequence[Mapping[str, Any]] | None = None,
    predict_train: bool | None = None,
    store_loaders: bool = True,
    operation_log_writer: Callable[[Any, str, str, list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Orchestrate per-fold preparation, adaptation, predictions and storage.

    Historical default behavior:
        skip_train=False: new -> fit(batch) -> store model -> predict train
            (store_output with time_pred and time_fit) -> predict test(s)
            (store_output with time_pred only).
        skip_train=True: load original fold model -> predict test(s) only.

    Explicit operations replace the default adaptation step. The prediction
    stage always calls apply_component with method='predict'.

    Operation metadata is returned for every fold. To persist detailed logs,
    supply operation_log_writer(storing, trainset_name, component_name, logs).
    Existing api.store_output calls keep their original signature and meaning.
    """
    config = dict(preparation_config or {})
    config.setdefault("source", "stored" if skip_train else "new")
    active_operations = (
        ([] if skip_train else [{"method": "fit", "mode": "batch"}])
        if operations is None else list(operations)
    )
    if predict_train is None:
        predict_train = not skip_train or bool(active_operations)

    for spec in active_operations:
        if spec.get("method") == "predict":
            raise ValueError(
                "'predict' is managed by the inference stage; "
                "do not include it in adaptation operations"
            )

    operation_history: list[dict[str, Any]] = []

	api.store_ABDataExperiment(results_storing,DataExperiment,store_loaders=True)

    for fold, (ABtrainloader, ABtestloader_set) in enumerate(
        deepcopy(ABDataExperiment), start=1
    ):
        trainset_name = ABtrainloader.get_setname()
        fold_history: list[dict[str, Any]] = []
        component = None

        try:
            component = prepare_component(
                Component_class,
                storing=storing,
                trainset_name=trainset_name,
                component_name=component_name,
                dict_submodule=dict_submodule,
                config=config,
            )
            if verbose:
                print(f"Fold {fold}: {trainset_name}, source={config['source']}")


            # Adaptation: zero or more operations on the training loader.
            time_fit = 0.0
            for spec in active_operations:
                result = apply_component(component, ABtrainloader, spec)
                time_fit += result.duration
                fold_history.append(_operation_record(
                    result,
                    fold=fold, trainset_name=trainset_name,
                    set_name=trainset_name, component_name=component_name,
                    stage="adaptation",
                ))

            if active_operations:
                api.store_component(storing, trainset_name, component_name, component)

            # Historical train-set inference is optional in adapted protocols.
            if predict_train:
                result = apply_component(
                    component, ABtrainloader, {"method": "predict", "mode": "batch"}
                )
                api.store_output(
                    storing, trainset_name, component_name, trainset_name,
                    result.output, result.duration,
                    *([time_fit] if active_operations else []),
                )
                fold_history.append(_operation_record(
                    result,
                    fold=fold, trainset_name=trainset_name,
                    set_name=trainset_name, component_name=component_name,
                    stage="train_inference",
                ))

            for ABtestloader in ABtestloader_set:
                testset_name = ABtestloader.get_setname()
                if verbose:
                    print(f"  Predict: {testset_name}")
                store_loader_once(ABtestloader)
                result = apply_component(
                    component, ABtestloader,
                    {"method": "predict", "mode": "batch"},
                )
                # Keep the original test-output format (time_pred only).
                api.store_output(
                    storing, trainset_name, component_name, testset_name,
                    result.output, result.duration,
                )
                fold_history.append(_operation_record(
                    result,
                    fold=fold, trainset_name=trainset_name,
                    set_name=testset_name, component_name=component_name,
                    stage="evaluation",
                ))

            operation_history.extend(fold_history)
            if operation_log_writer is not None:
                operation_log_writer(
                    storing, trainset_name, component_name, fold_history,
                )

        finally:
            if component is not None:
                try:
                    if hasattr(component, "reset"):
                        component.reset()
                finally:
                    if hasattr(component, "delete"):
                        component.delete()

    return operation_history
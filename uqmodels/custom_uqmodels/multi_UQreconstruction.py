"""Multi-estimator UQModel for conditional temporal reconstruction.

Delegates task preparation and predictive fusion to task processing
components while handling estimator execution, scoring and persistence.
"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from joblib import Parallel, delayed

from uqmodels.UQModel import UQModel

from uqmodels.processing import Cache_manager
from uqmodels.task_formalisation.core import TaskSpec,TaskOutput,TaskPreprocessor,TaskPostprocessor
from uqmodels.task_formalisation.tasks.reconstruction import FusedReconstruction
from uqmodels.postprocessing.UQ_processing import process_UQmeasure_to_residu
from uqmodels.postprocessing.anomaly_processing import fit_anom_score,compute_anom_score,fit_score_fusion,compute_score_fusion

# ---------------------------------------------------------------------------
# 1. Output representations — Hold reconstruction and anomaly results
# ---------------------------------------------------------------------------

@dataclass
class PredictionOutput:
    """Hold fused reconstruction and individual task predictions."""

    fused: FusedReconstruction
    by_task: dict[str, Any]


@dataclass
class AnomalyOutput:
    """Hold anomaly scores and associated reconstruction results."""

    per_feature: tuple[np.ndarray, ...]
    aggregate: tuple[np.ndarray, ...]
    reconstruction: PredictionOutput


# ---------------------------------------------------------------------------
# 2. Anomaly scoring — based on UQModels AnomProcessing primitives.
# ---------------------------------------------------------------------------

DEFAULT_ANOM_PARAMS = {
    "beta": 0.01,
    "type_norm": "quantiles_local",
    "d": 1,
    "min_cut": 0,
    "max_cut": 1,
    "per_seuil": 1,
    "q_var": 1,
    "filt": None,
}

DEFAULT_FUSION_PARAMS = {
    "beta": 0.01,
    "type_norm": "quantiles_global",
    "type_fusion": "mean",
    "per_seuil": 1,
    "filt": None,
    "d": 1,
}

class AnomalyScoreProcessor:
    """Calibrate and compute reconstruction-based anomaly scores.

    Supports feature-level calibration and multivariate score fusion
    using native UQModels anomaly processing primitives.
    """

    def __init__(
        self,
        variance_floor: float = 1e-6,
        anom_params: dict | None = None,
        fusion_params: dict | None = None,
        target_features: tuple[int, ...] | None = None,
    ):
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive.")

        self.variance_floor = variance_floor
        self.target_features = target_features

        # Processing configurations
        self.anom_params = {**DEFAULT_ANOM_PARAMS, **(anom_params or {})}
        self.fusion_params = {**DEFAULT_FUSION_PARAMS, **(fusion_params or {})}

        # Fitted calibration parameters
        self.anom_params_ = None
        self.fusion_params_ = None

    @property
    def is_fitted(self) -> bool:
        """Indicate whether both calibration stages are fitted."""
        return (
            self.anom_params_ is not None
            and self.fusion_params_ is not None
        )
    
    def _prepare_history(self, observed, mean, variance):
        """Select scored features and extract valid multivariate samples."""

        if self.target_features is not None:
            features = list(self.target_features)

            observed = observed[:, features]
            mean = mean[:, features]
            variance = variance[:, features]

        valid = (
            np.isfinite(observed)
            & np.isfinite(mean)
            & np.isfinite(variance)
            & (variance >= 0)
        ).all(axis=1)

        return (
            observed[valid],
            mean[valid],
            variance[valid] + self.variance_floor,
            valid,
        )
    
    def fit(self,histories,reconstruction: PredictionOutput):
        """Fit feature-level and aggregate anomaly score calibration."""

        # Reset fitted calibration parameters
        self.anom_params_ = None
        self.fusion_params_ = None

        # Collect valid calibration samples
        observations, predictions, variances = [], [], []

        for observed, mean, variance in zip(
            histories,
            reconstruction.fused.mean,
            reconstruction.fused.variance,
        ):
            y, pred, uq, valid = self._prepare_history(
                observed, mean, variance
            )

            if valid.any():
                observations.append(y)
                predictions.append(pred)
                variances.append(uq)

        if not observations:
            raise ValueError("No valid samples available for calibration.")

        y = np.concatenate(observations, axis=0)
        pred = np.concatenate(predictions, axis=0)
        uq = np.concatenate(variances, axis=0)

        # Fit feature-level calibration
        anom_params_ = fit_anom_score(
            UQ=uq,
            type_UQ="var",
            pred=pred,
            y=y,
            **self.anom_params,
        )

        # Compute calibrated feature-level scores
        scores, _ = compute_anom_score(
            UQ=uq,
            type_UQ="var",
            pred=pred,
            y=y,
            params_=anom_params_,
            **self.anom_params,
        )

        if not np.all(np.isfinite(scores)):
            raise ValueError("Invalid feature-level calibration scores.")

        # Fit aggregate score calibration
        fusion_params_ = fit_score_fusion(
            score=scores,
            **self.fusion_params,
        )

        # Validate aggregate calibration
        aggregate, _ = compute_score_fusion(
            score=scores,
            params_=fusion_params_,
            **self.fusion_params,
        )

        if not np.all(np.isfinite(aggregate)):
            raise ValueError("Invalid aggregate calibration scores.")

        # Store fitted parameters
        self.anom_params_ = anom_params_
        self.fusion_params_ = fusion_params_

        return self
    
    def transform(self,histories,reconstruction: PredictionOutput) -> AnomalyOutput:
        """Compute calibrated feature-level and aggregate anomaly scores."""

        if not self.is_fitted:
            raise RuntimeError("Calibrate anomaly scoring before transform.")

        per_feature, aggregate = [], []

        for observed, mean, variance in zip(
            histories,
            reconstruction.fused.mean,
            reconstruction.fused.variance,
        ):
            y, pred, uq, valid = self._prepare_history(
                observed, mean, variance
            )

            # Preserve original history dimensions
            scores = np.full((len(observed), y.shape[1]),np.nan,dtype=float)
            overall = np.full(len(observed), np.nan, dtype=float)

            if valid.any():

                # Feature-level anomaly scores
                feature_scores, _ = compute_anom_score(
                    UQ=uq,
                    type_UQ="var",
                    pred=pred,
                    y=y,
                    params_=self.anom_params_,
                    **self.anom_params,
                )

                # Aggregate calibrated scores
                fused_scores, _ = compute_score_fusion(
                    score=feature_scores,
                    params_=self.fusion_params_,
                    **self.fusion_params,
                )

                # Restore scores on the original temporal grid
                scores[valid] = np.abs(feature_scores)
                overall[valid] = fused_scores.ravel()

            per_feature.append(scores)
            aggregate.append(overall)

        return AnomalyOutput(
            per_feature=tuple(per_feature),
            aggregate=tuple(aggregate),
            reconstruction=reconstruction,
        )


# ---------------------------------------------------------------------------
# 3. Estimator execution — Fit and predict independent estimators
# ---------------------------------------------------------------------------

def _fit_one(initializer: Callable, params: dict, X, y):
    """Fit and return an independent estimator instance."""

    estimator = initializer(**deepcopy(params))
    estimator.fit(X, y)

    return estimator


def _predict_one(estimator, X):
    """Return variance-based predictions from an estimator."""

    if getattr(estimator, "type_UQ", "var") != "var":
        raise ValueError("Reconstruction fusion requires variance-based UQ.")

    return estimator.predict(X)


# ---------------------------------------------------------------------------
# 4. Multi-estimator UQModel — Coordinate learning and inference workflows
# ---------------------------------------------------------------------------

class MultiReconstructionUQModel(UQModel):
    """Execute multi-estimator temporal reconstruction workflows."""

    # -----------------------------------------------------------------------
    # Initialization and configuration
    # -----------------------------------------------------------------------

    def __init__(
        self,
        preprocessor: TaskPreprocessor,
        estimator_configs: dict,
        postprocessor: TaskPostprocessor,
        anomaly_processor: AnomalyScoreProcessor | None = None,
        n_jobs: int = 1,
        random_state: int | None = None,
        name: str = "MultiReconstructionUQModel",
    ):
        # Validate task–estimator mapping
        task_names = {task.name for task in preprocessor.tasks}

        if not task_names or set(estimator_configs) != task_names:
            raise ValueError(
                "Estimator configurations must match task names."
            )

        # Initialize inherited single-estimator infrastructure
        reference_config = next(iter(estimator_configs.values()))

        super().__init__(
            UQEstimator_initializer=reference_config["class"],
            UQEstimator_params=deepcopy(reference_config["params"]),
            preprocessor=preprocessor,
            list_predict_KPI_processors=[],
            list_score_KPI_processors=[],
            name=name,
            random_state=None,
        )

        # Multi-task execution configuration
        self.estimator_configs = deepcopy(estimator_configs)
        self.postprocessor = postprocessor

        self.anomaly_processor = (
            anomaly_processor
            if anomaly_processor is not None
            else AnomalyScoreProcessor()
        )

        self.n_jobs = n_jobs
        self.random_state = random_state
        self.estimators_: dict[str, object] = {}

    @property
    def tasks(self) -> tuple[TaskSpec, ...]:
        """Expose task specifications from the preprocessor."""

        return self.preprocessor.tasks

    @staticmethod
    def _resolve_estimator_params(
        config: dict,
        index: int,
        random_state: int | None,
    ) -> dict:
        """Resolve estimator parameters and task-specific random seed."""

        params = deepcopy(config["params"])

        if random_state is not None:
            params.setdefault("random_state", random_state + index)

        return params

    # -----------------------------------------------------------------------
    # Learning and inference
    # -----------------------------------------------------------------------

    def fit(self, X, y=None, calibrate: bool = True):
        """Fit reconstruction estimators and optionally calibrate anomaly scores."""

        if y is not None:
            raise ValueError(
                "Targets are derived from histories; pass y=None."
            )

        self.is_fitted = False

        # Reset anomaly calibration
        self.anomaly_processor.anom_params_ = None
        self.anomaly_processor.fusion_params_ = None

        # Materialize histories for training and calibration
        histories = (
            (X,)
            if isinstance(X, np.ndarray) and X.ndim == 2
            else tuple(X)
        )

        # Prepare task-specific datasets
        batch = self.preprocessor.fit_transform(histories)

        # Fit independent estimators in parallel
        fitted = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_one)(
                self.estimator_configs[task.name]["class"],
                self._resolve_estimator_params(
                    self.estimator_configs[task.name],
                    index,
                    self.random_state,
                ),
                batch.inputs[task.name],
                batch.targets[task.name],
            )
            for index, task in enumerate(self.tasks)
        )

        self.estimators_ = dict(zip(
            (task.name for task in self.tasks),
            fitted,
        ))

        self.type_UQ = "var"
        self.is_fitted = True

        # Calibrate anomaly scores on training histories
        if calibrate:
            self.calibrate(histories)

        return self

    def predict(self, X, return_details: bool = False):
        """Return fused predictions and variances, or detailed outputs."""

        if not self.is_fitted:
            raise RuntimeError("Call fit before predict.")

        # Prepare task-specific representations
        batch = self.preprocessor.transform(X)

        # Generate independent task predictions
        predictions = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_predict_one)(
                self.estimators_[task.name],
                batch.inputs[task.name],
            )
            for task in self.tasks
        )

        by_task = dict(zip(
            (task.name for task in self.tasks),
            predictions,
        ))

        # Delegate predictive fusion and representation restoration
        task_output = TaskOutput(
            batch=batch,
            predictions=by_task,
        )

        fused = self.postprocessor.transform(task_output)

        if return_details:
            return PredictionOutput(
                fused=fused,
                by_task=by_task,
            )

        return fused.mean, fused.variance

    def score(self, X, y=None, return_details: bool = False):
        """Return reconstruction predictions, UQ and anomaly scores."""

        if y is not None:
            raise ValueError(
                "Anomaly scores compare reconstructions to X; pass y=None."
            )

        # Materialize histories once for prediction and scoring
        histories = (
            (X,)
            if isinstance(X, np.ndarray) and X.ndim == 2
            else tuple(X)
        )

        reconstructed = self.predict(
            histories,
            return_details=True,
        )

        output = self.anomaly_processor.transform(
            histories,
            reconstructed,
        )

        if return_details:
            return output

        fused = reconstructed.fused

        return (
            (fused.mean, fused.variance),
            (output.per_feature, output.aggregate),
        )

    def calibrate(self, X):
        """Calibrate anomaly scoring without retraining estimators."""

        if not self.is_fitted:
            raise RuntimeError("Fit the model before calibration.")

        histories = (
            (X,)
            if isinstance(X, np.ndarray) and X.ndim == 2
            else tuple(X)
        )

        reconstruction = self.predict(
            histories,
            return_details=True,
        )

        self.anomaly_processor.fit(
            histories,
            reconstruction,
        )

        return self


    # -----------------------------------------------------------------------
    # Persistence — Save and restore estimators and processing components
    # -----------------------------------------------------------------------

    def _resolve_storage(self, path=None, name=None):
        """Resolve and validate model storage location."""

        name = self.name if name is None else name

        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("name must be a single directory name.")

        path = str(Path(
            path if path is not None
            else self.cache_manager.storing or "."
        ))

        return path, name

    def save(self, path=None, name=None):
        """Persist fitted estimators, processors and workflow configuration."""

        if (
            not self.is_fitted
            or set(self.estimators_) != {task.name for task in self.tasks}
        ):
            raise RuntimeError(
                "All reconstruction estimators must be fitted before saving."
            )

        path, name = self._resolve_storage(path, name)
        (Path(path) / name).mkdir(parents=True, exist_ok=True)

        # Persist fitted estimators through native storage helpers
        for index, task in enumerate(self.tasks):
            super()._save(
                self.estimators_[task.name],
                path,
                f"estimator_{index:02d}",
                UQModel_name=name,
            )

        # Persist processing components through Cache_manager
        # Processor.save() may be inactive when its cache is None.
        for key, component in (
            ("preprocessor", self.preprocessor),
            ("postprocessor", self.postprocessor),
            ("anomaly_processor", self.anomaly_processor),
        ):
            self.cache_manager.save(
                {"storing": path, "keys": [name, key]},
                component,
            )

        # Persist workflow configuration
        state = {
            "version": 2,
            "name": self.name,
            "estimator_configs": self.estimator_configs,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "type_UQ": self.type_UQ,
        }

        self.cache_manager.save(
            {"storing": path, "keys": [name, "UQModel"]},
            state,
        )

        return self

    @classmethod
    def load(cls, path, name):
        """Instantiate and restore a fitted multi-reconstruction model."""

        cache = Cache_manager()
        path = str(Path(path))

        def load_component(key):
            return cache.load({
                "storing": path,
                "keys": [name, key],
            })

        # Restore workflow configuration
        state = load_component("UQModel")

        if state.get("version") != 2:
            raise ValueError("Unsupported model manifest version.")

        # Restore processing components
        preprocessor = load_component("preprocessor")
        postprocessor = load_component("postprocessor")
        anomaly_processor = load_component("anomaly_processor")

        # Restore shared temporal processing
        postprocessor.window_preprocessor = preprocessor.window_preprocessor

        # Instantiate the model
        model = cls(
            preprocessor=preprocessor,
            estimator_configs=state["estimator_configs"],
            postprocessor=postprocessor,
            anomaly_processor=anomaly_processor,
            n_jobs=state["n_jobs"],
            random_state=state["random_state"],
            name=state["name"],
        )

        # Restore fitted estimators
        bundle = str(Path(path) / name)

        for index, task in enumerate(model.tasks):
            config = model.estimator_configs[task.name]

            params = model._resolve_estimator_params(
                config,
                index,
                model.random_state,
            )

            estimator = config["class"](**params)

            model.estimators_[task.name] = model._load(
                estimator,
                bundle,
                f"estimator_{index:02d}",
            )

        # Restore fitted state
        model.type_UQ = state["type_UQ"]
        model.is_fitted = True

        return model
    
    
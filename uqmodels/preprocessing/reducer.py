# =============================================================================
# DIMENSIONALITY REDUCTION
# =============================================================================
# Generic dimensionality reduction framework supporting:
# - Standardized reducer protocols for standalone and pipeline integration.
# - Extensible catalogue of built-in and external reducers.
# - Unified reduction API for fitting and out-of-sample transformation.
# - Preprocessor adapter with save/load support.

import warnings
from typing import Any, Protocol

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from uqmodels.preprocessing.Preprocessor import Preprocessor


# -----------------------------------------------------------------------------
# Reducer Protocol
# -----------------------------------------------------------------------------

class ReducerProtocol(Protocol):
    """Minimum API for standalone dimensionality reduction."""

    def fit_transform(self, data: Any) -> Any:
        ...


class PipelineReducerProtocol(ReducerProtocol, Protocol):
    """Extended API for integration into processing pipelines."""

    def fit(self, data: Any) -> Any:
        ...

    def transform(self, data: Any) -> Any:
        ...

    def save(self, query: dict, name: str) -> None:
        ...

    def load(self, query: dict, name: str) -> Any:
        ...


# -----------------------------------------------------------------------------
# Dimensional Reduction
# -----------------------------------------------------------------------------

def make_umap(**kwargs) -> ReducerProtocol:
    """Instantiate UMAP with lazy dependency loading."""
    from umap import UMAP

    return UMAP(**kwargs)

DEFAULT_REDUCER_CATALOG = {
    "pca": {
        "Class": PCA,
        "Params": {
            "n_components": 2,
        },
    },
    "umap": {
        "Class": make_umap,
        "Params": {
            "n_components": 2,
            "n_neighbors": 50,
            "min_dist": 0.01,
        },
    },
    "tsne": {
        "Class": TSNE,
        "Params": {
            "n_components": 2,
            "perplexity": 30,
        },
    },
}


def build_reducer(
    mode: str = "umap",
    catalog: dict | None = None,
    **kwargs,
) -> ReducerProtocol:
    """Instantiate a reducer from a configurable catalogue."""

    catalog = DEFAULT_REDUCER_CATALOG if catalog is None else catalog

    if mode not in catalog:
        raise ValueError(
            f"Unknown reducer '{mode}'. "
            f"Available reducers: {list(catalog)}."
        )

    cfg_reducer = catalog[mode]

    params = {
        **cfg_reducer.get("Params", {}),
        **kwargs,
    }

    return cfg_reducer["Class"](**params)

def dimensional_reduction(
    data: Any,
    mode: str = "umap",
    reducer: ReducerProtocol | None = None,
    fit: bool = True,
    catalog: dict | None = None,
    **kwargs,
) -> tuple[Any, ReducerProtocol]:
    """Fit or apply a dimensionality reducer.

    Supports catalogue-based initialization and external reducers.
    Returns the reduced representation and the reducer instance.
    """
    if reducer is None:
        if not fit:
            raise ValueError("A fitted reducer is required when fit=False.")

        reducer = build_reducer(
            mode=mode,
            catalog=catalog,
            **kwargs,
        )

    elif kwargs:
        raise ValueError(
            "Initialization parameters cannot be supplied "
            "with an existing reducer."
        )

    method = "fit_transform" if fit else "transform"
    operation = getattr(reducer, method, None)

    if not callable(operation):
        raise TypeError(
            f"{type(reducer).__name__} does not implement {method}()."
        )

    return operation(data), reducer

# -----------------------------------------------------------------------------
# Preprocessor Adapter
# -----------------------------------------------------------------------------

class ReducerPreprocessor(Preprocessor):
    """Adapt a dimensionality reducer to the preprocessing API."""

    def __init__(
        self,
        reducer: PipelineReducerProtocol | None = None,
        mode: str = "umap",
        cfg_reducer: dict | None = None,
        catalog: dict | None = None,
        name: str = "dimensional_reduction",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)

        if reducer is None:
            reducer = build_reducer(
                mode=mode,
                catalog=catalog,
                **(cfg_reducer or {}),
            )

        elif cfg_reducer:
            raise ValueError(
                "Cannot configure an existing reducer instance."
            )

        for method in ("fit", "transform", "fit_transform"):
            if not callable(getattr(reducer, method, None)):
                raise TypeError(
                    f"{type(reducer).__name__} must implement "
                    f"'{method}()' for pipeline integration."
                )

        self.reducer = reducer
        self.mode = mode

    def fit(
        self,
        data: Any = None,
        query: dict | None = None,
        save_preprocessor: bool = False,
    ):
        """Fit the underlying reducer."""

        self.is_fitted = False
        self.reducer.fit(data)
        self.is_fitted = True

        super().fit(
            data=data,
            query=dict(query or {}),
            save_preprocessor=save_preprocessor,
        )

        return self

    def transform(
        self,
        data: Any = None,
        query: dict | None = None,
    ) -> Any:
        """Transform data using the fitted reducer."""

        if not self.is_fitted:
            raise RuntimeError(
                "The preprocessor must be fitted first."
            )

        embedding = self.reducer.transform(data)

        return super().transform(
            data=embedding,
            query=dict(query or {}),
        )

    def fit_transform(
        self,
        data: Any = None,
        query: dict | None = None,
    ) -> Any:
        """Fit the reducer and return its training embedding."""

        self.is_fitted = False
        embedding = self.reducer.fit_transform(data)
        self.is_fitted = True

        super().fit(
            data=data,
            query=dict(query or {}),
        )

        return super().transform(
            data=embedding,
            query=dict(query or {}),
        )


    def save(self, query=None, object=None, name="data"):
        """Save the reducer using native or generic persistence."""
        query = dict(query or {})

        if object is not None:
            return super().save(query, object, name)

        try:
            return self.reducer.save(query=query, name=name)
        except (AttributeError, TypeError, NotImplementedError):
            try:
                return super().save(query, self.reducer, name)
            except Exception as exc:
                warnings.warn(f"Reducer saving failed: {exc}", stacklevel=2)
                raise


    def load(self, query=None, name="data"):
        """Restore the reducer using native or generic persistence."""
        query = dict(query or {})

        try:
            self.reducer.load(query=query, name=name)
        except (AttributeError, TypeError, NotImplementedError):
            try:
                self.reducer = super().load(query, name)
            except Exception as exc:
                warnings.warn(f"Reducer loading failed: {exc}", stacklevel=2)
                raise

        self.is_fitted = True
        return self
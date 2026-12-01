# =============================================================================
# Coordinate Visualization
# =============================================================================
# Visualize precomputed coordinates in 2D/3D with categorical or continuous
# coloring and configurable Matplotlib axes.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

from .primitives import aux_plot_scatter
from uqmodels.preprocessing.reducer import dimensional_reduction


def visualize_coordinates(
    coords,
    labels=None,
    ax=None,
    config=None,
    title=None,
    axis_labels=None,
    figsize=(7, 5),
):
    """Visualize precomputed coordinates in 2D or 3D.

    Parameters
    ----------
    coords : ndarray, shape (N, 2) or (N, 3)
        Spatial coordinates.
    labels : array-like, optional
        Continuous or categorical coloring values.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    config : dict, optional
        Scatter visualization configuration.
    title : str, optional
        Plot title.
    axis_labels : sequence[str], optional
        Custom axis labels.
    figsize : tuple
        Figure size when creating new axes.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Generated or updated axes.
    """
    # --- Input validation ---
    coords = np.asarray(coords)

    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError("Coordinates must have shape (N, 2) or (N, 3).")

    if labels is not None and len(labels) != len(coords):
        raise ValueError("Coordinates and labels must have matching lengths.")

    n_components = coords.shape[1]

    if axis_labels is None:
        axis_labels = [
            f"Component {i + 1}" for i in range(n_components)
        ]

    if len(axis_labels) != n_components:
        raise ValueError("Expected one axis label per spatial dimension.")

    # --- Axes initialization ---
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(
            111,
            projection="3d" if n_components == 3 else None,
        )

    elif (getattr(ax, "name", None) == "3d") != (n_components == 3):
        raise ValueError("Axes and coordinate dimensions must match.")

    # --- Scatter visualization ---
    aux_plot_scatter(
        ax,
        coords,
        labels=labels,
        config=config,
    )

    # --- Axes annotation ---
    if title is not None:
        ax.set_title(title)

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])

    if n_components == 3:
        ax.set_zlabel(axis_labels[2])

    return ax

# =============================================================================
# Embedding Visualization
# =============================================================================
# Project high-dimensional embeddings into a visualization space using
# optional normalization and reusable dimensionality reduction estimators.
# =============================================================================

def visualize_embeddings(
    Z,
    labels=None,
    mode="umap",
    reducer=None,
    scaler=None,
    fit=True,
    normalize=True,
    catalog=None,
    ax=None,
    n_components=2,
    config=None,
    figsize=(7, 5),
    title=None,
    axis_labels=None,
    **kwargs,
):
    """Project and visualize high-dimensional embeddings.

    Parameters
    ----------
    Z : ndarray, shape (N, E)
        Input embeddings.
    labels : array-like, optional
        Continuous or categorical coloring values.
    mode : str
        Reduction method or 'none' for precomputed coordinates.
    reducer, scaler : estimator, optional
        Reusable reduction and normalization estimators.
    fit : bool
        Fit or reuse estimators.
    normalize : bool
        Apply standardization before reduction.
    catalog : dict, optional
        Custom reducer catalog.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    n_components : {2, 3}
        Target spatial dimension.
    config : dict, optional
        Scatter visualization configuration.
    figsize : tuple
        Figure size.
    title : str, optional
        Custom plot title.
    axis_labels : sequence[str], optional
        Custom axis labels.
    **kwargs
        Additional reduction parameters.

    Returns
    -------
    coords : ndarray, shape (N, n_components)
        Projected coordinates.
    reducer, scaler : estimator or None
        Fitted estimators.
    """
    Z = np.asarray(Z)

    # --- Input validation ---
    if Z.ndim != 2:
        raise ValueError("Z must have shape (N, E).")

    if n_components not in (2, 3):
        raise ValueError("n_components must be 2 or 3.")

    # --- Embedding projection ---
    if mode == "none":
        coords = Z
        reducer, scaler = None, None

    else:
        # Feature normalization
        if normalize:
            if fit:
                scaler = StandardScaler() if scaler is None else scaler
                scaler.fit(Z)
            elif scaler is None:
                raise ValueError(
                    "A fitted scaler is required when fit=False."
                )

            Z = scaler.transform(Z)
        else:
            scaler = None

        # Dimensionality reduction
        reducer_params = dict(kwargs)

        if reducer is None:
            reducer_params["n_components"] = n_components

        coords, reducer = dimensional_reduction(
            Z,
            mode=mode,
            reducer=reducer,
            fit=fit,
            catalog=catalog,
            **reducer_params,
        )

    # --- Projection validation ---
    coords = np.asarray(coords)

    if coords.shape != (len(Z), n_components):
        raise ValueError(
            f"Expected shape {(len(Z), n_components)}, got {coords.shape}."
        )

    # --- Coordinate visualization ---
    if title is None:
        method = "Direct" if mode == "none" else mode.upper()
        title = f"{method} - Latent Embeddings"

    visualize_coordinates(
        coords,
        labels=labels,
        ax=ax,
        config=config,
        title=title,
        axis_labels=axis_labels,
        figsize=figsize,
    )

    return coords, reducer, scaler

# =============================================================================
# Coordinate Grid Visualization
# =============================================================================
# Organize coordinate plots into configurable grids with input broadcasting,
# individual visualization settings, and optional common spatial limits.
# =============================================================================

def visualize_coordinates_grid(
    coords,
    labels=None,
    grid_shape=None,
    titles=None,
    shared_limits=False,
    subplot_configs=None,
    figsize=(7, 5),
    **kwargs,
):
    """Visualize multiple coordinate matrices or label sets in a grid.

    Parameters
    ----------
    coords : ndarray or list[ndarray]
        Single or multiple 2D/3D coordinate matrices.
    labels : ndarray or list[ndarray], optional
        Shared or per-plot coloring values.
    grid_shape : tuple[int, int], optional
        Grid dimensions (rows, columns), inferred when None.
    titles : list[str], optional
        Individual subplot titles.
    shared_limits : bool
        Apply common spatial limits across subplots.
    subplot_configs : list[dict], optional
        Per-plot visualization parameter overrides.
    figsize : tuple
        Figure size per subplot.
    **kwargs
        Shared parameters forwarded to `visualize_coordinates`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Generated figure.
    axes : ndarray, shape (n_rows, n_cols)
        Subplot axes, with None for unused positions.

    Notes
    -----
    Singleton inputs are broadcast across subplots.
    """
    # --- Input broadcasting ---
    coords_list = (
        coords if isinstance(coords, (list, tuple)) else [coords]
    )
    label_list = (
        labels if isinstance(labels, (list, tuple)) else [labels]
    )
    configs = subplot_configs if subplot_configs is not None else [{}]

    if not len(coords_list) or not len(label_list) or not len(configs):
        raise ValueError("Subplot inputs cannot be empty.")

    n_plots = max(len(coords_list), len(label_list), len(configs))

    def broadcast(values):
        """Broadcast singleton inputs across subplots."""
        if len(values) == 1:
            return list(values) * n_plots
        if len(values) != n_plots:
            raise ValueError("Incompatible number of subplot inputs.")
        return list(values)

    coords_list = broadcast(coords_list)
    label_list = broadcast(label_list)
    configs = broadcast(configs)

    if titles is not None and len(titles) != n_plots:
        raise ValueError("Expected one title per subplot.")

    # --- Coordinate validation ---
    coords_list = [np.asarray(c) for c in coords_list]

    for c in coords_list:
        if c.ndim != 2 or c.shape[1] not in (2, 3):
            raise ValueError("Coordinates must have shape (N, 2) or (N, 3).")

    # --- Grid initialization ---
    if grid_shape is None:
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        n_rows = int(np.ceil(n_plots / n_cols))
    else:
        n_rows, n_cols = grid_shape

    if n_rows < 1 or n_cols < 1 or n_rows * n_cols < n_plots:
        raise ValueError("Invalid grid shape for the number of plots.")

    fig = plt.figure(
        figsize=(figsize[0] * n_cols, figsize[1] * n_rows),
        layout="constrained",
    )

    axes = np.full((n_rows, n_cols), None, dtype=object)

    # --- Subplot generation ---
    for i, (ci, yi, config_i) in enumerate(
        zip(coords_list, label_list, configs)
    ):
        params = {**kwargs, **config_i}

        ax = fig.add_subplot(
            n_rows,
            n_cols,
            i + 1,
            projection="3d" if ci.shape[1] == 3 else None,
        )

        if titles is not None:
            params["title"] = titles[i]

        axes.flat[i] = visualize_coordinates(
            ci,
            labels=yi,
            ax=ax,
            **params,
        )

    # --- Shared spatial limits ---
    if shared_limits:
        active_axes = [ax for ax in axes.flat if ax is not None]

        for dim in ("x", "y", "z"):
            getter = f"get_{dim}lim"
            setter = f"set_{dim}lim"

            valid_axes = [
                ax for ax in active_axes if hasattr(ax, getter)
            ]

            if not valid_axes:
                continue

            limits = np.asarray([
                getattr(ax, getter)() for ax in valid_axes
            ])

            lower, upper = limits.min(), limits.max()

            for ax in valid_axes:
                getattr(ax, setter)(lower, upper)

    return fig, axes
import numpy as np
import pandas as pd
import itertools
import re
from fnmatch import fnmatch
from collections.abc import Iterable
from typing import Any, Callable, List, Optional, Union, Sequence

def extend_list_unique(list_old, lis_new):
    for elem in lis_new:
        if elem in list_old:
            list_old.append(elem)
    return list_old

def merge_dict(list_dicts):
    """
    Merge dictionaries with priority given to the first occurrence.
    """
    mergeded_dict = {}

    for dict in reversed(list_dicts):
        mergeded_dict.update(dict)

    return mergeded_dict

def concat(obj, axis: int = 0, newaxis: bool = False):
    """
    Combine homogeneous objects.

    Supports
    --------
    • numpy.ndarray
        newaxis=False → np.concatenate(args, axis)
        newaxis=True  → np.stack(args) then move the new axis to *axis*
    • pandas.DataFrame
        pd.concat(args, axis=axis)
    • list
        element-wise extend

    Parameters
    ----------
    obj     : objects to combine (all same type)
    axis     : int, target axis (concat axis or final position of stacked axis)
    newaxis  : bool, default False
               If True and objects are ndarrays, use stack instead of concat.

    Raises
    ------
    ValueError / TypeError on mismatch or unsupported types.
    """
    if not obj:
        raise ValueError("Need at least one argument")

    # ----- NumPy arrays -----------------------------------------------------
    if all(isinstance(a, np.ndarray) for a in obj):
        if newaxis:
            stacked = np.stack(obj, axis=0)      # add a leading axis
            return np.moveaxis(stacked, 0, axis)  # put it where requested
        return np.concatenate(obj, axis=axis)

    # ----- pandas DataFrames -----------------------------------------------
    if all(isinstance(a, pd.DataFrame) for a in obj):
        if newaxis:
            raise ValueError("newaxis applies only to ndarray")
        return pd.concat(obj, axis=axis)

    # ----- Python lists -----------------------------------------------------
    if all(isinstance(a, list) for a in obj):
        if newaxis:
            raise ValueError("newaxis applies only to ndarray")
        out = []
        for a in obj: out.extend(a)
        return out

    raise TypeError("Only ndarray, DataFrame or list are supported")

def Extract_dict(dictionaire, list_keys):
    """Extract list of values of dictionaire from list_of_keys
    return None if keys isn't in dictionaire


    Args:
        dictionaire (dict): dictionary
        list_keys (str list): list of keys

    Returns:
        list_of_values or values: return list of values,
            if len(list)=1 return value
    """
    list_extract = []
    for keys in list_keys:
        if keys in list(dictionaire.keys()):
            list_extract.append(dictionaire[keys])
        else:
            list_extract.append(None)

    if len(list_extract) == 1:
        list_extract = list_extract[0]
    return list_extract


def apply_mask_along_dim(
    array: np.ndarray,
    mask: Union[np.ndarray, Sequence[int]],
    dim_mask: int,
) -> np.ndarray:
    """
    Apply boolean mask or indices along a given dimension.
    If exactly one element is selected on that dimension, it is squeezed.
    """
    arr = np.asarray(array)

    if(mask is None):
        return(arr)

    # Bring dim_mask to front (axis 0)
    arr_moved = np.moveaxis(arr, dim_mask, 0)

    # Sanity check on boolean mask length if needed
    m = np.asarray(mask)
    if m.dtype == bool and m.shape[0] != arr_moved.shape[0]:
        raise ValueError(
            f"Boolean mask length {m.shape[0]} does not match size of dim {dim_mask} ({arr.shape[dim_mask]})."
        )

    # Apply mask along axis 0 using the generic helper
    masked = apply_mask(arr_moved, mask)

    # Move axis back to its original position
    masked = np.moveaxis(masked, 0, dim_mask)

    # Optional squeeze if only one element selected along dim_mask
    # (après masquage, si la taille de cette dimension est 1, on la squeeze)
    if masked.shape[dim_mask] == 1:
        masked = np.squeeze(masked, axis=dim_mask)

    return masked

def apply_mask(arr, mask):
    """
    Apply boolean or integer masking to `arr` while preserving its structure.

    Supported inputs:
    - ndarray,list,tuple,pandas.DataFrame,pandas.Series,dict(recursively)

    Behavior:
    - If `mask` is None: return `arr` unchanged.
    - If `mask` is boolean and has the same shape as `arr`:
        Use NumPy's standard boolean indexing (result may be flattened).
    - If `mask` is boolean and its shape matches the first dimension of `arr`,
      possibly with trailing singleton dimensions (e.g., (N,), (N,1), (N,1,1)...):
        Select slices along axis 0 only, preserving all remaining dimensions.
        Output shape becomes (num_selected, *arr.shape[1:]).
    - Otherwise, treat `mask` as integer indexing (NumPy standard rules).

    The original container type (list, tuple, ndarray, dict) is preserved.

    For dictionaries, the same mask is applied independently to each value.
    """
    if mask is None:
        return arr

    # Recursive handling of dictionaries
    if isinstance(arr, dict):
        return {
            key: apply_mask(value, mask)
            for key, value in arr.items()
        }

    m = np.asarray(mask)

    # Pandas DataFrame / Series
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        if m.dtype == bool:
            # Allow shapes: (N,), (N, 1), (N, 1, 1), ...
            if (
                m.ndim >= 1
                and m.shape[0] == len(arr)
                and all(s == 1 for s in m.shape[1:])
            ):
                m_1d = m.reshape(m.shape[0])
                return arr.loc[m_1d]

            raise ValueError(
                f"Boolean mask shape {m.shape} incompatible with "
                f"DataFrame/Series length {len(arr)}."
            )

        # Integer positional indexing
        return arr.iloc[m]

    is_list = isinstance(arr, list)
    is_tuple = isinstance(arr, tuple)

    arr_np = np.asarray(arr)

    # Boolean mask
    if m.dtype == bool:
        # 1) Same shape -> standard NumPy boolean indexing
        if m.shape == arr_np.shape:
            out = arr_np[m]

        # 2) Selection along axis 0
        elif (
            arr_np.ndim >= 1
            and m.ndim >= 1
            and m.shape[0] == arr_np.shape[0]
            and all(s == 1 for s in m.shape[1:])
        ):
            m_1d = m.reshape(m.shape[0])
            out = arr_np[m_1d, ...]

        else:
            raise ValueError(
                f"Boolean mask shape {m.shape} incompatible with "
                f"source shape {arr_np.shape}."
            )

    else:
        # Standard NumPy integer indexing
        out = arr_np[m]

    # Restore original container type
    if is_list:
        return out.tolist()

    if is_tuple:
        return tuple(out.tolist())

    return out

def stack_iterable_output(batch_iterable, stack_fn=np.concatenate):
    """
    Stack an iterable of outputs.

    Supported cases
    ---------------
    np.ndarray:
        Returned as-is.

    pd.DataFrame:
        Returned as-is.

    list with one element:
        Unpacked.

    iterable of numpy arrays:
        Concatenated directly along axis 0.

    iterable of tuples:
        Aggregated recursively by position.

    iterable of dictionaries:
        Recursively aggregated.
    """
    if isinstance(batch_iterable, np.ndarray):
        return batch_iterable

    if isinstance(batch_iterable, pd.DataFrame):
        return batch_iterable

    items = list(batch_iterable)

    if not items:
        raise ValueError("Input iterable is empty")

    if len(items) == 1:
        return items[0]

    # Critical fix: concatenate arrays directly on the batch axis.
    if all(isinstance(x, np.ndarray) for x in items):
        return stack_fn(items, axis=0)

    if all(isinstance(x, pd.DataFrame) for x in items):
        return pd.concat(items, axis=0, ignore_index=True)

    if all(isinstance(x, dict) for x in items):
        return aggregate_dicts(items)

    if all(isinstance(x, tuple) for x in items):
        return tuple(
            stack_iterable_output(values, stack_fn=stack_fn)
            for values in zip(*items)
        )

    # Generic fallback.
    try:
        return stack_fn(items, axis=0)
    except (TypeError, ValueError):
        return items

def build_ctx_mask(context: np.ndarray, list_ctx_constraint):
    """
    Build a boolean mask selecting rows in *context* that satisfy **all**
    the constraints given in *list_ctx_constraint*.

    Parameters
    ----------
    context : ndarray of shape (N, D)
        The contextual feature matrix; rows = samples, columns = variables.
    list_ctx_constraint : list[tuple]
        Each tuple describes a constraint:

        • (ctx, val)
            Keep rows where context[:, ctx] == val.
            - If *val* is a scalar → equality test.
            - If *val* is a collection (list / tuple / set / ndarray) →
              membership test (vectorised with `np.isin`).

        • (ctx, min_, max_)
            Keep rows where *min_* < context[:, ctx] < *max_*.
            *min_* or *max_* may be None to ignore that bound.

    Returns
    -------
    ctx_flag : ndarray bool of shape (N,)
        Boolean mask: True for rows that satisfy every constraint.
    """
    meta_flag = []  # will store one boolean vector per elementary condition

    for constraint in list_ctx_constraint:
        if len(constraint) == 3:                     # (ctx, min_, max_)
            ctx, min_, max_ = constraint
            col = context[:, ctx]

            # lower bound
            if min_ is not None:
                meta_flag.append(col > min_)

            # upper bound
            if max_ is not None:
                meta_flag.append(col < max_)

        elif len(constraint) == 2:             
            ctx, val = constraint
            col = context[:, ctx]

            # Case 1 ─ val is an iterable of allowed values (but not a string/bytes)
            if isinstance(val, Iterable) and not isinstance(val, (str, bytes)):
                meta_flag.append(np.isin(col, val))

            # Case 2 ─ val is a scalar → simple equality
            else:
                meta_flag.append(col == val)

        else:
            raise ValueError(
                "Each constraint must be a tuple of length 2 or 3."
            )

    # If there were no constraints, return an “all-True” mask
    if not meta_flag:
        return np.ones(context.shape[0], dtype=bool)

    # Combine all conditions with logical AND (every constraint must hold)
    ctx_flag = np.logical_and.reduce(meta_flag)
    return ctx_flag

def unique_with_nan(arr, return_inverse=True, nan_code=-1):
    """
    Encode an array (object or numeric) into integer codes while handling NaNs.

    Parameters
    ----------
    arr : np.ndarray
        1-D (or N-D) input array.
        • object dtype → may contain strings and np.nan  
        • numeric dtype → integers or floats (floats may include NaN)
    return_inverse : bool, default=True
        If True, returns *codes* aligned with *arr* (see Returns section).
    nan_code : int, default -1
        Integer code assigned to NaN positions (only relevant when NaNs exist).

    Returns
    -------
    uniques : np.ndarray
        Sorted unique non-NaN values.
    codes : np.ndarray
        Integer codes with the same shape as *arr*:
        • NaN → *nan_code*  
        • other values → index in *uniques* (0-based)

    Notes
    -----
    * For object arrays, NaNs are detected via ``x != x``.  
    * For numeric arrays, `np.isnan` is used when dtype is floating.  
    * Complexity dominated by `np.unique` on the non-NaN subset.
    """
    # ------------------------------------------------------------------
    # Fast path: NUMERIC ARRAY
    # ------------------------------------------------------------------
    if arr.dtype != object:
        if np.issubdtype(arr.dtype, np.floating):
            # Floats can contain NaNs → treat them explicitly
            nan_mask = np.isnan(arr)
            uniques, inv = np.unique(arr[~nan_mask], return_inverse=True)
            if not return_inverse:
                return uniques
            codes = np.full(arr.shape, nan_code, dtype=int)
            codes[~nan_mask] = inv
            return uniques, codes
        else:
            # Integer (or other numeric without NaN capability)
            uniques, inv = np.unique(arr, return_inverse=True)
            return (uniques, inv) if return_inverse else uniques

    # ------------------------------------------------------------------
    # OBJECT ARRAY: may mix strings and NaNs
    # ------------------------------------------------------------------
    nan_mask = arr != arr                       # True only for NaNs
    uniques, inv = np.unique(arr[~nan_mask], return_inverse=True)

    if not return_inverse:
        return uniques

    codes = np.full(arr.shape, nan_code, dtype=int)
    codes[~nan_mask] = inv
    return uniques, codes

def get_modality_indices(uniques, order=None):
    """Return modality indices in the requested order."""
    if order is None:
        return np.argsort(uniques, kind="stable").tolist()

    indices = pd.Index(uniques).get_indexer(order)

    if (
        len(indices) != len(uniques)
        or np.any(indices < 0)
        or len(np.unique(indices)) != len(uniques)
    ):
        raise ValueError(
            "Explicit modality order must contain "
            "each observed modality exactly once."
        )

    return indices.tolist()

def fixed_modalities_encoder(modalities):
    """Encode observations using a predefined modality vocabulary."""
    modalities = np.asarray(modalities)

    def encoder(values):
        codes = pd.Index(modalities).get_indexer(values)

        if np.any(codes < 0):
            raise ValueError("Unexpected contextual modalities.")

        return modalities, codes.astype(np.intp)

    return encoder

def build_sets(
    context,
    list_ctx,
    list_ctx_name=None,
    encoder=unique_with_nan,
    modality_orders=None,
):
    """
    Build context partitions using vectorized partition identifiers.

    Each context block defines a Cartesian product of variable modalities.
    Modality order can be explicitly specified or defaults to lexicographic
    sorting. Empty partitions are preserved.

    Parameters
    ----------
    context : np.ndarray or pd.DataFrame
        Context data of shape (N, D).
    list_ctx : list
        Variables or groups of variables defining partitions.
    list_ctx_name : list[str], optional
        Variable names (required for ndarray).
    encoder : callable
        Returns unique modalities and sample codes.
    modality_orders : dict, optional
        Explicit modality ordering per variable.

    Returns
    -------
    list_sets : list[list[np.ndarray]]
        Boolean partition masks.
    list_pairs : list[list[list[tuple]]]
        Variable-modality pairs describing each partition.
    """
    n_samples = len(context)
    is_df = isinstance(context, pd.DataFrame)

    if not is_df and list_ctx_name is None:
        raise ValueError("list_ctx_name is required for ndarray.")

    if list_ctx is None:
        return [[np.ones(n_samples, dtype=bool)]], [[[]]]

    # Cache column encodings across blocks.
    cache = {}
    list_sets, list_pairs = [], []

    for block in list_ctx:
        cols = (
            tuple(block)
            if isinstance(block, (list, tuple, np.ndarray))
            else (block,)
        )

        partition_ids = np.zeros(n_samples, dtype=np.intp)
        n_partitions = 1
        uniques_list, names_list, ordered_indices = [], [], []

        for col in cols:
            if col not in cache:
                values = (
                    context[col].to_numpy()
                    if is_df else context[:, int(col)]
                )
                uniq, codes = encoder(values)
                cache[col] = (
                    np.asarray(uniq),
                    np.asarray(codes, dtype=np.intp),
                )

            uniq, codes = cache[col]

            order = (
                None if modality_orders is None
                else modality_orders.get(col)
            )
            indices = np.asarray(
                get_modality_indices(uniq, order),
                dtype=np.intp,
            )

            # Map original encoder codes to ordered ranks.
            ranks = np.empty(len(uniq), dtype=np.intp)
            ranks[indices] = np.arange(len(uniq))

            # Mixed-radix encoding of context combinations.
            partition_ids = (
                partition_ids * len(uniq) + ranks[codes]
            )
            n_partitions *= len(uniq)

            if is_df:
                pos = context.columns.get_loc(col)
                name = (
                    col if list_ctx_name is None
                    else list_ctx_name[pos]
                )
            else:
                name = list_ctx_name[int(col)]

            uniques_list.append(uniq)
            names_list.append(name)
            ordered_indices.append(indices)

        # Generate all masks in one vectorized operation.
        mask_matrix = np.equal.outer(
            np.arange(n_partitions), partition_ids
        )
        list_sets.append(list(mask_matrix))

        # Preserve the requested modality ordering.
        block_infos = [
            [
                (name, uniques_list[k][target])
                for k, (name, target) in enumerate(
                    zip(names_list, combo)
                )
            ]
            for combo in itertools.product(*ordered_indices)
        ]
        list_pairs.append(block_infos)

    return list_sets, list_pairs

# ----------- Fonction d'aggrégation de dictionnaires -------- # 

def assert_same_structure(items: list[dict[str, Any]]) -> None:
    """
    Check that all dictionaries have the same recursive structure.

    Leaves must be numpy arrays. Nested dictionaries are supported.

    Raises
    ------
    ValueError
        If structures differ.
    TypeError
        If unsupported leaf types are found.
    """
    if not items:
        raise ValueError("Cannot validate an empty list.")

    def _check(ref: Any, obj: Any, path: str = "") -> None:
        if isinstance(ref, dict):
            if not isinstance(obj, dict):
                raise TypeError(f"Structure mismatch at '{path}': expected dict.")

            if set(ref.keys()) != set(obj.keys()):
                missing = set(ref.keys()) - set(obj.keys())
                extra = set(obj.keys()) - set(ref.keys())
                raise ValueError(
                    f"Key mismatch at '{path}': missing={missing}, extra={extra}"
                )

            for key in ref:
                next_path = f"{path}.{key}" if path else key
                _check(ref[key], obj[key], next_path)

        elif isinstance(ref, np.ndarray):
            if not isinstance(obj, np.ndarray):
                raise TypeError(
                    f"Structure mismatch at '{path}': expected np.ndarray, "
                    f"got {type(obj)}."
                )

            if ref.ndim != obj.ndim:
                raise ValueError(
                    f"Dimension mismatch at '{path}': "
                    f"expected ndim={ref.ndim}, got ndim={obj.ndim}."
                )

            if ref.shape[1:] != obj.shape[1:]:
                raise ValueError(
                    f"Shape mismatch at '{path}': "
                    f"expected trailing shape {ref.shape[1:]}, "
                    f"got {obj.shape[1:]}."
                )

        else:
            raise TypeError(
                f"Unsupported type at '{path}': {type(ref)}. "
                "Expected dict or np.ndarray."
            )

    ref = items[0]
    for i, obj in enumerate(items[1:], start=1):
        _check(ref, obj, path=f"item[{i}]")

def aggregate_dicts(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate batched dictionaries recursively.

    Supported values
    ----------------
    dict:
        Recursively aggregate matching keys.
    np.ndarray:
        Concatenate along the sample axis (axis=0).
    list:
        Flatten batch-level lists while preserving sample elements.

    Supports variable-length time series stored as lists of arrays.
    """
    if not items:
        raise ValueError("Input cannot be empty.")

    def _aggregate(values: list[Any]) -> Any:
        first = values[0]

        if isinstance(first, dict):
            keys = first.keys()
            if any(
                not isinstance(v, dict) or v.keys() != keys
                for v in values
            ):
                raise ValueError("Inconsistent dictionary structure.")

            return {
                key: _aggregate([v[key] for v in values])
                for key in keys
            }

        if isinstance(first, np.ndarray):
            return np.concatenate(values, axis=0)

        if isinstance(first, list):
            return [item for batch in values for item in batch]

        raise TypeError(f"Unsupported leaf type: {type(first)}")

    return _aggregate(items)

# ------------ # 

def stack_iterable_output_old(batch_iterable, stack_fn=np.concatenate):
    """
    Takes an iterable of tuples (e.g., (X, y, context)), and stacks the elements by position.
    
    Args:
        batch_iterable: iterable of tuples of equal length
        stack_fn: function to stack each field, e.g., np.stack, torch.stack, tf.stack

    Returns:
        tuple of stacked outputs (e.g., stacked_X, stacked_y, stacked_context)
    """
    if(type(batch_iterable) in [np.array,np.ndarray]):
        return(batch_iterable)
    
    elif (type(batch_iterable) is list) & (len(batch_iterable)==1):
        return(batch_iterable[0])
    else:
        items = list(batch_iterable)
        
        if not items:
            raise ValueError("Input iterable is empty")

        # Transpose list of tuples into tuple of lists
        stack_output = [list(i) for i in list(zip(*items))]
        for i in range(len(stack_output)):
            try:
                stack_output[i] = stack_fn(stack_output[i], axis=0)
            except:
                try:
                    stack_output[i] = stack_fn(stack_output[i])
                except:
                    None
        # Apply stacking function to each group
            if(len(stack_output)==1):
                stack_output = stack_output[0]
        return stack_output
    

def _apply_quantization(
    df: pd.DataFrame,
    quantize: Mapping[str, Any],
    *,
    cat_prefix: str,
) -> pd.DataFrame:
    """Apply categorical encoding to selected columns."""

    for col, spec in quantize.items():
        if col not in df.columns:
            raise KeyError(f"Cannot categorize missing column {col!r}")

        if (
            isinstance(spec, tuple)
            and len(spec) == 2
            and isinstance(spec[0], str)
        ):
            mode, qspec = spec
        else:
            mode, qspec = "quantile", spec

        try:
            name, values = categorize_series(
                df[col],
                qspec,
                mode=mode,
                cat_prefix=cat_prefix,
                colname=col,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Categorization failed for column {col!r} "
                f"(mode={mode!r})"
            ) from exc

        if name in df.columns:
            raise ValueError(
                f"Categorization would overwrite column {name!r}"
            )

        if (
            not isinstance(values, pd.Series)
            or not values.index.equals(df.index)
        ):
            raise ValueError(
                f"Categorization of {col!r} changed the row index"
            )

        df[name] = values

    return df

def categorize_series(
    s: pd.Series,
    spec: Optional[Sequence[float | Hashable]] = None,   # new generic name
    *,
    mode: Literal["quantile", "boundary", "vocab","pattern"] = "quantile",
    cat_prefix: str,
    colname: str,
    include_lowest: bool = True,
    right: bool = True,
    expand_outside: bool = True
    ) -> tuple[str, pd.Series]:
    """
    Categorize a pandas Series into ordinal integer classes (1..K).

    Modes
    -----
    - "quantile": `spec` is quantiles in [0,1] → uses pd.qcut(..., duplicates="drop")
    - "boundary": `spec` is numeric boundaries → uses pd.cut(..., include_lowest, right)
                  if expand_outside=True, extend to (-inf, +inf)
    - "vocab":   `spec` is a sequence of *unique tokens* → map token -> 1..K
                 Unseen tokens / missing -> <NA>

    Returns
    -------
    (output_name, categorized_series[Int64])
    """

    n = len(s)
    name = f"{cat_prefix}{colname}"
    na_series = pd.Series(pd.array([pd.NA] * n, dtype="Int64"), index=s.index)

    if mode == "quantile":
        q = np.asarray(spec, dtype=float)
        q = np.clip(q, 0.0, 1.0)
        # enforce strict monotonicity
        q = q[np.concatenate(([True], np.diff(q) > 0))]
        if q.size < 2:
            return name, na_series
        try:
            cats = pd.qcut(s, q=q, labels=False, duplicates="drop")
            out = (cats.astype(float) + 1).astype("Int64")
        except ValueError:
            out = na_series

    elif mode == "boundary":
        edges = np.asarray(spec, dtype=float)
        # strictly increasing
        edges = edges[np.concatenate(([True], np.diff(edges) > 0))]
        if edges.size < 2:
            return name, na_series
        if expand_outside:
            if np.isfinite(edges[0]):   edges = np.concatenate(([-np.inf], edges))
            if np.isfinite(edges[-1]):  edges = np.concatenate((edges, [np.inf]))
        cats = pd.cut(s, bins=edges, labels=False, include_lowest=include_lowest, right=right)
        out = (cats.astype(float) + 1).astype("Int64")

    elif mode == "vocab":
        # --- token -> id mapping (1..K), preserving order & uniqueness --- #
        # remove missing in spec and keep first occurrence only
        seen, vocab = set(), []
        for tok in (spec or []):
            if tok is pd.NA or tok is None:  # skip missing tokens in spec
                continue
            if tok not in seen:
                seen.add(tok)
                vocab.append(tok)
        if len(vocab) == 0:
            return name, na_series

        mapping = {tok: i + 1 for i, tok in enumerate(vocab)}  # 1-based classes
        # map tokens in s → integers; unknowns/missing → <NA>
        out = s.map(mapping).astype("Int64")
    elif mode == "pattern":
        # `spec` must be a dict {pattern: weight}
        if not isinstance(spec, Mapping) or not spec:
            raise TypeError('spec shoulh be Mapping')
        # Case-insensitive, substring match, count max once per pattern
        flags = re.IGNORECASE

        compiled = []
        for pat, w in spec.items():
            p = re.escape(str(pat))          # literal substring
            creg = re.compile(p, flags=flags)
            compiled.append((creg, float(w)))

        s_str = s.astype("string")
        total = pd.Series(0.0, index=s.index)

        for creg, w in compiled:
            m = s_str.str.contains(creg, na=False)    # True if present at least once
            total = total.add(m.astype(float) * w, fill_value=0.0)

        total = total.mask(s_str.isna(), other=np.nan)

        # If sums are integer-valued, return Int64; else Float64
        if all(isinstance(v, (int,float)) and float(v).is_integer() for v in spec.values()) \
        and (total.dropna() % 1 == 0).all():
            out = total.round().astype("Int64")
        else:
            out = total.astype("Float64")
    else:
        raise ValueError("`mode` must be 'quantile', 'boundary', or 'vocab'.")

    return name, out

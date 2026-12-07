"""
Data interfaces for Abench.

This module defines an abstraction layer between problem-specific
data representations and Abench experimentation workflows.

A DataInterface encapsulates the operations required to validate,
manipulate, persist and expose information objects without imposing
a fixed internal representation.

The module also provides ABDataInterface, implementing the
historical Abench data contract:

    ((X, y), context, metadata)

Extension patterns
------------------
CustomDataInterface(DataInterface):
    Define an independent information contract. Implement only the
    operations required by the intended workflow.
CustomABDataInterface(ABDataInterface):
    Extend the historical Abench contract and reuse its projections,
    aggregation and persistence mechanisms.

DataInterface provides generic orchestration and optional integrity
checks, but no representation-specific or storage implementation.
Unsupported operations raise NotImplementedError on use.
Public methods are overridden directly unless common orchestration
(e.g. integrity verification) requires a protected implementation hook.
"""

from abc import ABC
from typing import Any, Iterable, Optional
from abench.store.store import read, write
from abench.utils import stack_iterable_output

class DataInterface(ABC):
    """
    Base interface for problem-specific data representations.

    Defines the operations required by Abench to manipulate
    information objects independently of their internal structure.

    Data objects may be arbitrary Python objects, provided that
    the associated interface supports the required operations.
    """

    def validate(self, data: Any) -> None:
        """
        Validate an object against the information contract.

        Raises
        ------
        TypeError
            If the object type is incompatible.
        ValueError
            If the object violates the data contract.

        Notes
        -----
        The default implementation imposes no constraints.
        """
        pass

    def check_integrity(self, data: Any) -> bool:
        """
        Check the internal consistency of a data object.

        Custom implementations may verify alignment, completeness,
        referential consistency or domain-specific constraints.

        The default implementation performs no integrity checks.
        """
        return True

    def _assert_integrity(self, data: Any) -> None:
        """Raise an exception if the data integrity check fails."""
        if not self.check_integrity(data):
            raise ValueError(
                f"Data integrity check failed for "
                f"{type(self).__name__}."
            )

    # ------------------------------------------------------------------
    # Data persistence
    # ------------------------------------------------------------------

    def save(
        self,
        storing: Any,
        keys: list[str],
        data: Any,
        *,
        check_integrity: bool = True,
        **kwargs: Any,
    ) -> None:
        """Persist a data object with optional integrity verification."""

        if check_integrity:
            self._assert_integrity(data)

        self._save(storing, keys, data, **kwargs)

    def _save(
        self, storing: Any, keys: list[str], data: Any, **kwargs: Any,
    ) -> None:
        """Implement data-specific persistence."""
        raise NotImplementedError

    def load(
        self,
        storing: Any,
        keys: list[str],
        *,
        check_integrity: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Load a data object with optional integrity verification."""

        data = self._load(storing, keys, **kwargs)

        if check_integrity:
            self._assert_integrity(data)

        return data

    def _load(
        self, storing: Any, keys: list[str], **kwargs: Any,
    ) -> Any:
        """Implement data-specific reconstruction."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Data aggregation
    # ------------------------------------------------------------------

    def aggregate_data(
        self,
        data_objects: Iterable[Any],
        *,
        check_integrity: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Aggregate data objects with optional integrity verification."""

        data = self._aggregate_data(data_objects, **kwargs)

        if check_integrity:
            self._assert_integrity(data)

        return data

    def _aggregate_data(
        self,
        data_objects: Iterable[Any],
        **kwargs: Any,
    ) -> Any:
        """Implement contract-specific data aggregation."""
        raise NotImplementedError


    # ------------------------------------------------------------------
    # Output aggregation
    # ------------------------------------------------------------------

    def aggregate_outputs(
        self,
        outputs: Iterable[Any],
        **kwargs: Any,
    ) -> Any:
        """Aggregate successive model outputs."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Output persistence
    # ------------------------------------------------------------------

    def save_output(
        self,
        storing: Any,
        keys: list[str],
        output: Any,
        **kwargs: Any,
    ) -> None:
        """Persist a model output."""
        raise NotImplementedError

    def load_output(
        self,
        storing: Any,
        keys: list[str],
        **kwargs: Any,
    ) -> Any:
        """Restore a model output."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Information projection
    # ------------------------------------------------------------------

    def get_components(self) -> tuple[str, ...]:
        """Return the names of the exposed information components."""
        raise NotImplementedError

    def get_component(
        self,
        data: Any,
        name: str,
        **kwargs: Any,
    ) -> Any:
        """Extract a named information component from a data object."""
        raise NotImplementedError(
            f"Component '{name}' is not exposed by "
            f"{type(self).__name__}."
        )

    def model_arguments(
        self,
        data: Any,
        *,
        operation: str,
        **kwargs: Any,
    ) -> tuple[tuple, dict]:
        """Project a data object into model execution arguments.
        operation enables fit/predict/tuning-specific projections."""
        raise NotImplementedError

    def metric_data_arguments(
        self,
        data: Any,
        **kwargs: Any,
    ) -> tuple[tuple, dict]:
        """Project data into metric arguments without model outputs."""
        raise NotImplementedError

    def metric_arguments(
        self,
        data: Any,
        output: Any,
        **kwargs: Any,
    ) -> tuple[tuple, dict]:
        """Combine data and model outputs into metric arguments."""
        raise NotImplementedError


# ------------------------------------------------------------------
# Defaults ABDataInterface
# ------------------------------------------------------------------

class ABDataInterface(DataInterface):
    """
    Data interface implementing the historical Abench contract.

    Data representation:
        ((X, y), context, metadata)
    """

    def validate(self, data: Any) -> None:
        """Validate the historical Abench data structure."""

        if not isinstance(data, (tuple, list)) or len(data) != 3:
            raise ValueError(
                "Expected ((X, y), context, metadata)."
            )

        model_data, _, _ = data

        if (
            not isinstance(model_data, (tuple, list))
            or len(model_data) != 2
        ):
            raise ValueError(
                "Expected model data structured as (X, y)."
            )

    def check_integrity(self, data: Any) -> bool:
        """Check the minimum integrity requirements of Abench data."""

        try:
            self.validate(data)
        except (TypeError, ValueError):
            return False

        _, _, metadata = data

        return metadata is None or isinstance(metadata, dict)

    def get_components(self) -> tuple[str, ...]:
        """Return the historical Abench information components."""
        return ("X", "y", "context", "metadata")

    def get_component(
        self,
        data: Any,
        name: str,
        **kwargs: Any) -> Any:
        """Extract a named component from an Abench data object."""

        (X, y), context, metadata = data

        components = {
            "X": X,
            "y": y,
            "context": context,
            "metadata": metadata,
        }

        return components[name]

    def model_arguments(
        self,
        data: Any,
        *,
        operation: str,
        target_arg: Optional[dict] = None,
        **kwargs: Any,
    ) -> tuple[tuple, dict]:
        """Build arguments for legacy Abench model execution. 
        operation enables fit/predict/tuning-specific projections."""

        (X, y), _, _ = data

        arguments = dict(target_arg or {})
        arguments.update(kwargs)

        return (X, y), arguments

    def metric_data_arguments(
        self,
        data: Any,
        *,
        target_arg: Optional[dict] = None,
        **kwargs: Any,
    ) -> tuple[tuple, dict]:
        """Extract legacy metric data arguments."""
        (_, y), context, _ = data
        return (y,), {"context": context, "target_arg": target_arg, **kwargs}

    def metric_arguments(
        self,
        data: Any,
        output: Any,
        **kwargs: Any,
    ) -> tuple[tuple, dict]:
        """Combine legacy metric data arguments with model outputs."""
        args, arguments = self.metric_data_arguments(data, **kwargs)
        return (*args, output), arguments

    # ------------------------------------------------------------------
    # Data persistence
    # ------------------------------------------------------------------

    def _save(
        self, storing: Any, keys: list[str], data: Any, **kwargs: Any,
    ) -> None:
        """Persist data using the Abench storage backend."""
        write(storing, keys, data, **kwargs)

    def _load(
        self, storing: Any, keys: list[str], **kwargs: Any,
    ) -> Any:
        """Restore data using the Abench storage backend."""
        return read(storing, keys, **kwargs)

    # ------------------------------------------------------------------
    # Data aggregation
    # ------------------------------------------------------------------

    def _aggregate_data(
        self,
        data_objects: Iterable[Any],
        *,
        keep_X: bool = True,
    ) -> Any:
        """Aggregate data objects following the historical Abench contract."""

        list_X = []
        list_y = []
        list_context = []
        metadata = {}
        n_batches = 0

        for data in data_objects:
            self.validate(data)

            (X, y), context, batch_metadata = data
            n_batches += 1

            if keep_X:
                list_X.append(X)

            list_y.append(y)

            if context is not None:
                list_context.append(context)

            if batch_metadata is not None:
                for key, value in batch_metadata.items():
                    metadata.setdefault(key, value)

        if n_batches == 0:
            raise ValueError("Cannot aggregate an empty collection.")

        X = stack_iterable_output(list_X) if keep_X else None
        y = stack_iterable_output(list_y)

        context = (
            stack_iterable_output(list_context)
            if list_context else None
        )

        return (X, y), context, metadata

    # ------------------------------------------------------------------
    # Output aggregation
    # ------------------------------------------------------------------

    def aggregate_outputs(
        self,
        outputs: Iterable[Any],
        **kwargs: Any,
    ) -> Any:
        """Aggregate outputs following historical Abench conventions."""

        return stack_iterable_output(list(outputs), **kwargs)

    # ------------------------------------------------------------------
    # Output persistence
    # ------------------------------------------------------------------

    def save_output(
        self,
        storing: Any,
        keys: list[str],
        output: Any,
        **kwargs: Any,
    ) -> None:
        """Persist outputs using the Abench storage backend."""
        write(storing, keys, output, **kwargs)

    def load_output(
        self,
        storing: Any,
        keys: list[str],
        **kwargs: Any,
    ) -> Any:
        """Restore outputs using the Abench storage backend."""
        return read(storing, keys, **kwargs)

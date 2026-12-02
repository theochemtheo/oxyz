"""Convert extxyz frames to `metatomic.torch.System`.

`read`/`iread` mirror `oxyz.ase`'s entry points and match
`metatomic.torch.systems_to_torch(ase.io.read(...))` without ASE.
`SystemSource` parses once and serves `systems()` plus per-key tensors.
Frames convert independently, so metadata keys may differ between them.

Needs `pip install oxyz[metatomic]`.
"""

from __future__ import annotations

__lazy_modules__ = [
    "collections.abc",
    "metatomic.torch",
    "oxyz._remote",
    "oxyz._schema_match",
    "oxyz._schema_spec",
    "oxyz._torch",
    "pathlib",
    "torch",
]

import warnings
from functools import partial
from typing import overload

import numpy as np

from oxyz import _summary
from oxyz._convert import FieldError, MissingSpeciesError, UnknownSpeciesError, numbers
from oxyz._convert import cell as _resolve_cell
from oxyz._convert import pbc as _resolve_pbc
from oxyz._frames import (
    Compression,
    Frame,
    _read_all,
    _require_schema_for_mode,
)
from oxyz._optional import require
from oxyz._rust import OxyzError
from oxyz._select import frames_for_read, nth_frame, parse_index, sliced_frames

require(
    ("torch", "metatomic.torch"),
    "oxyz.metatomic requires the optional dependencies 'torch' and "
    "'metatomic-torch'; install them with: pip install oxyz[metatomic]",
)

from collections.abc import Iterator
from pathlib import Path

import torch
from metatomic.torch import System

from oxyz._remote import StorageOptions
from oxyz._schema_match import Conformance
from oxyz._schema_spec import Mode, SchemaSpec
from oxyz._torch import resolve_dtype, to_tensor

__all__ = ["SystemSource", "ToSystemError", "iread", "read"]

# A TorchScript class takes no `|` at run time; the alias is evaluated lazily.
type _Systems = System | list[System]

# systems_to_torch's warning; the parity test matches "non-zero cell vectors".
_PBC_CELL_MISMATCH = (
    "A conversion to `System` was requested for a frame with one or more "
    "non-zero cell vectors but where the corresponding boundary conditions are "
    "set to `False`. The corresponding cell vectors will be set to zero."
)


class ToSystemError(OxyzError):
    """The frame has no faithful `System` representation (strict: no repair)."""


@overload
def read(
    path: str | Path,
    index: int,
    *,
    dtype: torch.dtype | None = ...,
    device: torch.device | None = ...,
    positions_requires_grad: bool = ...,
    cell_requires_grad: bool = ...,
    threads: int | None = ...,
    schema: SchemaSpec | str | Path | None = ...,
    conformance: Conformance = ...,
    mode: Mode | None = ...,
    compression: Compression = ...,
    member: str | None = ...,
    storage_options: StorageOptions | None = ...,
) -> System: ...


@overload
def read(
    path: str | Path,
    index: slice = ...,
    *,
    dtype: torch.dtype | None = ...,
    device: torch.device | None = ...,
    positions_requires_grad: bool = ...,
    cell_requires_grad: bool = ...,
    threads: int | None = ...,
    schema: SchemaSpec | str | Path | None = ...,
    conformance: Conformance = ...,
    mode: Mode | None = ...,
    compression: Compression = ...,
    member: str | None = ...,
    storage_options: StorageOptions | None = ...,
) -> list[System]: ...


@overload
def read(
    path: str | Path,
    index: str,
    *,
    dtype: torch.dtype | None = ...,
    device: torch.device | None = ...,
    positions_requires_grad: bool = ...,
    cell_requires_grad: bool = ...,
    threads: int | None = ...,
    schema: SchemaSpec | str | Path | None = ...,
    conformance: Conformance = ...,
    mode: Mode | None = ...,
    compression: Compression = ...,
    member: str | None = ...,
    storage_options: StorageOptions | None = ...,
) -> _Systems: ...


def read(  # noqa: PLR0913  keyword options mirror the System data model
    path: str | Path,
    index: int | str | slice = ":",
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    positions_requires_grad: bool = False,
    cell_requires_grad: bool = False,
    threads: int | None = None,
    schema: SchemaSpec | str | Path | None = None,
    conformance: Conformance = "required",
    mode: Mode | None = None,
    compression: Compression = "infer",
    member: str | None = None,
    storage_options: StorageOptions | None = None,
) -> _Systems:
    """Read frames into `System`s.

    Parameters
    ----------
    path
        File path or a remote URL; see `oxyz.read`.
    index
        `":"` (default) reads every frame; an `int` returns one `System`; a
        slice or slice-string returns a list.
    dtype
        Float dtype for positions/cell. `None` follows
        `torch.get_default_dtype()`, as `systems_to_torch` does.
    device
        Target device for the returned tensors.
    positions_requires_grad
        Whether the returned `positions` tensor requires grad.
    cell_requires_grad
        Accepted for signature parity with `systems_to_torch`; not applied.
    threads
        Parallel parse for a whole-file read (`None`: all cores).
    schema
        A `SchemaSpec`, or a path to a schema file. See `oxyz.SchemaSpec`.
    conformance
        How a schema deviation is handled: `"strict"`, `"required"`
        (default), or `"warn"`.
    mode
        Overrides the schema's own `mode`.
    compression
        Forces a codec instead of inferring it from `path`; see `oxyz.read`.
    member
        Selects one entry from an archive holding more than one, or all of them
        with `"*"`; see `read`.
    storage_options
        Endpoint/credentials for a remote store; see `oxyz.read`.

    Returns
    -------
    System or list[System]
        A single `System` for an integer index, otherwise a list.

    Raises
    ------
    ToSystemError
        If a frame has no faithful `System` representation.

    Examples
    --------
    >>> import torch
    >>> import oxyz.metatomic
    >>> systems = oxyz.metatomic.read(DATA / "water.extxyz", dtype=torch.float64)
    >>> len(systems)
    3
    """
    _require_schema_for_mode(schema, mode)
    to_system = partial(
        _to_system,
        dtype=dtype,
        device=device,
        positions_requires_grad=positions_requires_grad,
        cell_requires_grad=cell_requires_grad,
    )
    selection = parse_index(index)
    if isinstance(selection, int):
        frame = nth_frame(
            path,
            selection,
            schema=schema,
            conformance=conformance,
            mode=mode,
            compression=compression,
            member=member,
            storage_options=storage_options,
        )
        return to_system(frame)
    return [
        to_system(frame)
        for frame in frames_for_read(
            path,
            selection,
            threads,
            schema=schema,
            conformance=conformance,
            mode=mode,
            compression=compression,
            member=member,
            storage_options=storage_options,
        )
    ]


def iread(  # noqa: PLR0913  keyword options mirror the System data model
    path: str | Path,
    index: int | str | slice = ":",
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    positions_requires_grad: bool = False,
    cell_requires_grad: bool = False,
    schema: SchemaSpec | str | Path | None = None,
    conformance: Conformance = "required",
    mode: Mode | None = None,
    compression: Compression = "infer",
    member: str | None = None,
    storage_options: StorageOptions | None = None,
) -> Iterator[System]:
    """Stream `System`s one at a time, in bounded memory.

    Parameters
    ----------
    path
        File path or a remote URL; see `oxyz.read`.
    index
        `":"` (default) yields every frame; see `read`.
    dtype
        Float dtype for positions/cell; see `read`.
    device
        Target device for the returned tensors.
    positions_requires_grad
        Whether each `positions` tensor requires grad.
    cell_requires_grad
        Accepted for signature parity; not applied.
    schema
        A `SchemaSpec`, or a path to a schema file; see `read`.
    conformance
        How a schema deviation is handled; see `read`.
    mode
        Overrides the schema's own `mode`; see `read`.
    compression
        Forces a codec instead of inferring it from `path`; see `read`.
    member
        Selects one entry from an archive holding more than one, or all of them
        with `"*"`; see `read`.
    storage_options
        Endpoint/credentials for a remote store.

    Returns
    -------
    Iterator[System]
        Systems in file order.

    Raises
    ------
    ToSystemError
        If a frame has no faithful `System` representation.
    """
    _require_schema_for_mode(schema, mode)
    to_system = partial(
        _to_system,
        dtype=dtype,
        device=device,
        positions_requires_grad=positions_requires_grad,
        cell_requires_grad=cell_requires_grad,
    )
    selection = parse_index(index)
    if isinstance(selection, int):
        frame = nth_frame(
            path,
            selection,
            schema=schema,
            conformance=conformance,
            mode=mode,
            compression=compression,
            member=member,
            storage_options=storage_options,
        )
        return iter((to_system(frame),))
    return (
        to_system(frame)
        for frame in sliced_frames(
            path,
            selection,
            schema=schema,
            conformance=conformance,
            mode=mode,
            compression=compression,
            member=member,
            storage_options=storage_options,
        )
    )


class SystemSource:
    """Parse a file once; serve `System`s and per-key tensors from the result.

    Parameters
    ----------
    path
        File path or a remote URL; see `oxyz.read`.
    threads
        Parallel parse (`None`: all cores).
    compression
        Forces a codec instead of inferring it from `path`.
    member
        Selects one entry from an archive holding more than one, or all of them
        with `"*"`; see `read`.
    storage_options
        Endpoint/credentials for a remote store.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        threads: int | None = None,
        compression: Compression = "infer",
        member: str | None = None,
        storage_options: StorageOptions | None = None,
    ) -> None:
        self._frames: list[Frame] = _read_all(
            path,
            threads=threads,
            compression=compression,
            member=member,
            storage_options=storage_options,
        )

    def __len__(self) -> int:
        """Return the number of frames in the source."""
        return len(self._frames)

    def __repr__(self) -> str:
        """Count frames and atoms."""
        n_atoms = np.array([frame.n_atoms for frame in self._frames], dtype=np.intp)
        return (
            f"SystemSource(n_frames={len(self._frames)}, "
            f"total_atoms={int(n_atoms.sum())}{_summary.atom_range(n_atoms)})"
        )

    def systems(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        positions_requires_grad: bool = False,
        cell_requires_grad: bool = False,
    ) -> list[System]:
        """Convert every frame to a `System`.

        Parameters
        ----------
        dtype
            Float dtype for positions/cell. `None` follows
            `torch.get_default_dtype()`.
        device
            Target device for the returned tensors.
        positions_requires_grad
            Whether each `positions` tensor requires grad.
        cell_requires_grad
            Accepted for signature parity; not applied.

        Returns
        -------
        list[System]
            One `System` per frame, in file order.

        Raises
        ------
        ToSystemError
            If a frame has no faithful `System` representation.
        """
        return [
            _to_system(
                frame,
                dtype,
                device,
                positions_requires_grad=positions_requires_grad,
                cell_requires_grad=cell_requires_grad,
            )
            for frame in self._frames
        ]

    def per_config(
        self,
        key: str,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Stack one metadata value across frames: `(n_frames, *value_shape)`.

        Scalars give a 1-D tensor; arrays keep their width.

        Parameters
        ----------
        key
            The metadata key to extract.
        dtype
            Target tensor dtype. `None` resolves via `oxyz._torch.resolve_dtype`.
        device
            Target device.

        Returns
        -------
        torch.Tensor
            Shape `(n_frames, *value_shape)`.

        Raises
        ------
        ValueError
            If the source has no frames, the key is absent from any frame, or
            its shape drifts between frames.
        """
        self._require_frames(key)
        values = [
            _require(frame.metadata, key, "metadata", i)
            for i, frame in enumerate(self._frames)
        ]
        try:
            stacked = np.array(values)
        except ValueError:
            raise ValueError(
                f"metadata {key!r} has inconsistent shapes across frames"
            ) from None
        if stacked.dtype == object:
            raise ValueError(f"metadata {key!r} has inconsistent shapes across frames")
        return to_tensor(stacked, key, resolve_dtype(dtype), device)

    def per_atom(
        self,
        key: str,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Concatenate one per-atom column across frames, with frame offsets.

        Parameters
        ----------
        key
            The column key to extract.
        dtype
            Target tensor dtype. `None` resolves via `oxyz._torch.resolve_dtype`.
        device
            Target device.

        Returns
        -------
        values : torch.Tensor
            Shape `(total_atoms, *width)`.
        offsets : numpy.ndarray
            Length `n_frames + 1`; frame `i` is
            `values[offsets[i]:offsets[i + 1]]`.

        Raises
        ------
        ValueError
            If the source has no frames or the key is absent from any frame.
        """
        self._require_frames(key)
        columns = [
            np.asarray(_require(frame.columns, key, "column", i))
            for i, frame in enumerate(self._frames)
        ]
        offsets = np.zeros(len(self._frames) + 1, dtype=np.intp)
        offsets[1:] = np.cumsum([frame.n_atoms for frame in self._frames])
        values = np.concatenate(columns, axis=0)
        return to_tensor(values, key, resolve_dtype(dtype), device), offsets

    def _require_frames(self, key: str) -> None:
        """Raise if the source has no frames to extract `key` from."""
        if not self._frames:
            raise ValueError(f"cannot extract {key!r}: the source has no frames")


def _require(mapping: dict, key: str, kind: str, frame_index: int) -> object:
    """Look up `key` in `mapping`, raising with `kind`/`frame_index` context."""
    if key not in mapping:
        raise ValueError(f"{kind} {key!r} missing from frame {frame_index}")
    return mapping[key]


def _to_system(
    frame: Frame,
    dtype: torch.dtype | None,
    device: torch.device | None,
    *,
    positions_requires_grad: bool,
    cell_requires_grad: bool,  # noqa: ARG001  accepted for systems_to_torch parity; see below
) -> System:
    """Convert one frame, reproducing `systems_to_torch`'s cell/pbc handling."""
    resolved = resolve_dtype(dtype)

    pos = frame.columns.get("pos")
    if pos is None:
        raise ToSystemError("frame has no 'pos' column to use as positions")
    positions = torch.tensor(
        np.asarray(pos),
        dtype=resolved,
        device=device,
        requires_grad=positions_requires_grad,
    )

    types = torch.tensor(_numbers(frame), dtype=torch.int32, device=device)

    cell, pbc = _cell_and_pbc(frame)
    if not np.all(np.any(cell != 0, axis=1) == pbc):
        # stacklevel=3, as systems_to_torch uses, to reach the user's call.
        warnings.warn(_PBC_CELL_MISMATCH, stacklevel=3)
    pbc_tensor = torch.tensor(pbc, dtype=torch.bool, device=device)
    cell_tensor = torch.zeros((3, 3), dtype=resolved, device=device)
    # As systems_to_torch does: keep only the periodic cell vectors.
    cell_tensor[pbc_tensor] = torch.tensor(cell[pbc], dtype=resolved, device=device)

    return System(types=types, positions=positions, cell=cell_tensor, pbc=pbc_tensor)


def _numbers(frame: Frame) -> np.ndarray:
    """Atomic numbers, with the missing/unknown cases as `ToSystemError`s."""
    try:
        return numbers(frame.columns)
    except MissingSpeciesError:
        raise ToSystemError("frame has neither a 'species' nor a 'Z' column") from None
    except UnknownSpeciesError as error:
        raise ToSystemError(str(error)) from None


def _cell_and_pbc(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """ASE's `(cell, pbc)` for a frame, raising this target's error type."""
    try:
        return _resolve_cell(frame.metadata), _resolve_pbc(frame.metadata)
    except FieldError as error:
        raise ToSystemError(str(error)) from None

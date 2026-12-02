"""Writing frames: the unified `write` and the incremental `Writer`."""

from __future__ import annotations

__lazy_modules__ = ["types"]

import io
import os
from collections.abc import Iterable
from types import TracebackType
from typing import TYPE_CHECKING, Protocol, Self, cast

import numpy as np

from oxyz import _rust
from oxyz._convert import FieldError
from oxyz._frames import ColumnValues, Compression, Frame, MetadataValue
from oxyz._optional import Deferred

if TYPE_CHECKING:
    import ase as _ase
else:
    _ase = Deferred("ase")

# Expanding an alias imports its module; defining one imports nothing.
type Atoms = _ase.Atoms


class SupportsWrite[T](Protocol):
    """A stream whose `write` takes `T`."""

    def write(self, s: T, /) -> object: ...


# A single item `write` and `Writer.write` accept. A `type` statement keeps
# ase unimported and has no docstring slot.
type Writable = Frame | Atoms

__all__ = ["Writable", "Writer", "write"]


def write(
    path: str | os.PathLike[str] | SupportsWrite[str] | SupportsWrite[bytes],
    obj: Writable | Iterable[Writable],
    *,
    append: bool = False,
    compression: Compression = "infer",
    level: int | None = None,
    threads: int | None = None,
) -> None:
    """Write frames to a path or a stream; a path's extension picks the codec.

    Columns are written `species`, `pos`, then the rest; the comment line
    `Lattice`, `pbc`, `Properties`, then the remaining metadata. Reals use the
    shortest round-trippable form, so `read` then `write` is lossless. A frame
    without `species` and `pos` columns is rejected.

    Parameters
    ----------
    path : str, path-like, or writable stream
        Output location. The codec follows the extension (`.xyz`, `.extxyz`,
        `.gz`, `.zip`, `.tar`, `.tar.gz`) unless `compression` overrides it.
        `"-"` writes to stdout. An object with a `write` method is a stream,
        written from its current position. It is sent `str` if it is an
        `io.TextIOBase` (such as `io.StringIO` or `sys.stdout`), or if it is
        not a binary `io` stream and has a text `mode` or, lacking a `mode`,
        an `encoding`; any other stream is sent `bytes`. A stream is written
        plain unless `compression="gzip"`, which needs a binary stream;
        archives need a path. The stream is flushed but never closed.
    obj : Writable or iterable of Writable
        A single `Frame`/`ase.Atoms`, or an iterable mixing them.
    append : bool, optional
        Add to an existing plain or gzip file. Rejected for archives, stdout
        and streams.
    compression : Compression, optional
        Codec, overriding the one inferred from `path`. zstd cannot be
        written.
    level : int, optional
        Deflate level, `0..=9`, for the compressed codecs.
    threads : int, optional
        Workers to serialise frames across; `None` (the default) uses every
        core, `1` is serial. The bytes are identical; parallel serialisation
        holds every frame's text in memory before writing.

    Examples
    --------
    >>> import tempfile, pathlib, oxyz
    >>> frames = oxyz.read(DATA / "water.extxyz")
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = pathlib.Path(d) / "out.extxyz"
    ...     oxyz.write(out, frames)
    ...     len(oxyz.read(out))
    3

    A stream takes the same frames:

    >>> import io
    >>> buf = io.StringIO()
    >>> oxyz.write(buf, frames[0])
    >>> buf.getvalue().splitlines()[0]
    '3'
    """
    target = _as_path(path)
    if target is None:
        text = _check_stream_options(path, append=append, compression=compression)
        payloads = [_payload(item) for item in _items(obj)]
        _rust.write_stream(path, payloads, text, compression, level, threads)
    else:
        payloads = [_payload(item) for item in _items(obj)]
        _rust.write(target, payloads, compression, level, append, threads)


class Writer:
    """Write frames incrementally, in bounded memory for the streaming codecs.

    A context manager; exiting, or `close`, finalises the output. The target
    is a path or a writable stream, and options and accepted items match
    `write`.

    Examples
    --------
    >>> import tempfile, pathlib, oxyz
    >>> frames = oxyz.read(DATA / "water.extxyz")
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = pathlib.Path(d) / "out.extxyz"
    ...     with oxyz.Writer(out) as writer:
    ...         for frame in frames:
    ...             writer.write(frame)
    ...     len(oxyz.read(out))
    3
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | SupportsWrite[str] | SupportsWrite[bytes],
        *,
        append: bool = False,
        compression: Compression = "infer",
        level: int | None = None,
        batch: int | None = None,
    ) -> None:
        """Open `path`, or a stream, for incremental writing.

        Parameters
        ----------
        path : str, path-like, or writable stream
            Output location. The codec follows the extension unless
            `compression` overrides it. A stream is written from its current
            position and flushed on `close`, never closed; see `write`.
        append : bool, optional
            Add to an existing plain or gzip file. Rejected for archives,
            stdout and streams.
        compression : Compression, optional
            Codec, overriding the one inferred from `path`.
        level : int, optional
            Deflate level, `0..=9`, for the compressed codecs.
        batch : int, optional
            Buffer `batch` frames and serialise each full batch in parallel.
            `None` (the default) writes each frame as it comes. The output is
            identical.
        """
        target = _as_path(path)
        if target is None:
            text = _check_stream_options(path, append=append, compression=compression)
            self._inner = _rust.FrameWriter.to_stream(
                path, text, compression, level, batch
            )
        else:
            self._inner = _rust.FrameWriter(target, compression, level, append, batch)
        self._target_repr = repr(path if target is None else target)
        options = {
            "append": (append, False),
            "compression": (compression, "infer"),
            "level": (level, None),
            "batch": (batch, None),
        }
        self._options = "".join(
            f", {name}={value!r}"
            for name, (value, default) in options.items()
            if value != default
        )
        self._frames_written = 0
        self._closed = False

    def __repr__(self) -> str:
        """Name the file, its non-default options, and progress so far."""
        closed = ", closed=True" if self._closed else ""
        return (
            f"Writer({self._target_repr}{self._options}, "
            f"frames_written={self._frames_written}{closed})"
        )

    def write(self, obj: Writable | Iterable[Writable]) -> None:
        """Write `obj`: a `Frame`/`ase.Atoms`, or an iterable mixing them."""
        for item in _items(obj):
            self._inner.write(_payload(item))
            self._frames_written += 1

    def close(self) -> None:
        """Finalise the encoder and close the file; a stream is flushed, not closed.

        Further calls do nothing, even if finalisation failed.
        """
        try:
            self._inner.close()
        finally:
            self._closed = True

    def __enter__(self) -> Self:
        """Return `self`; writing happens via `write`."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Finalise the output, via `close`."""
        try:
            self.close()
        except BaseException as error:
            # The stream's exception is already propagating; re-raising it
            # would replace the traceback that names the failing `write`.
            if error is not exc:
                raise
            error.__traceback__ = tb


def _as_path(path: object) -> str | None:
    """Return `path` as a filesystem path, or `None` for a writable stream.

    Raises `TypeError` for anything else, a bytes path included.
    """
    if isinstance(path, (str, os.PathLike)):
        fspath = os.fspath(path)
        if isinstance(fspath, str):
            return fspath
    elif callable(getattr(path, "write", None)):
        return None
    raise TypeError(
        f"write needs a path or a writable stream, not {type(path).__name__}"
    )


def _check_stream_options(
    stream: object, *, append: bool, compression: Compression
) -> bool:
    """Reject options a stream cannot take; return whether it is a text stream."""
    if append:
        raise ValueError(
            "append applies to paths; a stream is written at its current position"
        )
    text = _is_text_stream(stream)
    if text and compression == "gzip":
        raise ValueError("compressed output needs a binary stream, not a text stream")
    return text


def _is_text_stream(stream: object) -> bool:
    """Whether `stream` takes `str`: a text stream, or an unknown one hinting text."""
    if isinstance(stream, io.TextIOBase):
        return True
    if isinstance(stream, (io.BufferedIOBase, io.RawIOBase)):
        return False
    mode = getattr(stream, "mode", None)
    if isinstance(mode, str):
        return "b" not in mode
    return getattr(stream, "encoding", None) is not None


def _items(obj: Writable | Iterable[Writable]) -> list[Writable]:
    """Normalise `obj` to a list of writables.

    `ase.Atoms` iterates over its atoms, so it is matched as one item first.
    """
    if isinstance(obj, Frame) or _looks_like(obj, "ase.atoms", "Atoms"):
        return [cast("Writable", obj)]
    if isinstance(obj, Iterable):
        return list(obj)
    return [cast("Writable", obj)]


def _payload(obj: Writable) -> _rust.FrameData:
    """Convert `obj` to the binding's payload, or raise `TypeError`."""
    if isinstance(obj, Frame):
        return _frame_payload(obj)
    if _looks_like(obj, "ase.atoms", "Atoms"):
        from oxyz.ase import from_atoms

        return _frame_payload(from_atoms(cast("Atoms", obj)))
    raise TypeError(
        f"oxyz.write cannot write {type(obj).__name__!r}; expected a Frame, an "
        "ase.Atoms, or an iterable of them"
    )


def _frame_payload(frame: Frame) -> _rust.FrameData:
    """Convert `frame` to canonical dtypes, checking row counts against `n_atoms`.

    The encoder would panic on a short column and drop atoms from a long one.
    A 0-D value counts as one row.
    """
    columns: dict[str, ColumnValues] = {}
    for name, values in frame.columns.items():
        try:
            rows = 1 if getattr(values, "ndim", 1) == 0 else len(values)
        except TypeError:
            raise FieldError(
                f"column {name!r} is not a per-atom sequence; "
                f"expected an array or a list of strings, got {type(values).__name__}"
            ) from None
        if rows != frame.n_atoms:
            raise FieldError(
                f"column {name!r} has {rows} rows, but the frame declares "
                f"n_atoms={frame.n_atoms}"
            )
        columns[name] = _canonical_column(values)
    return {
        "n_atoms": frame.n_atoms,
        "columns": columns,
        "metadata": {
            key: _canonical_meta(value) for key, value in frame.metadata.items()
        },
    }


def _canonical_column(values: ColumnValues) -> ColumnValues:
    """Coerce `values` via `_canonical_array` if it is an array; else pass through."""
    return _canonical_array(values) if isinstance(values, np.ndarray) else values


def _canonical_meta(value: MetadataValue) -> MetadataValue:
    """Coerce `value` via `_canonical_array` if it is an array; else pass through."""
    return _canonical_array(value) if isinstance(value, np.ndarray) else value


def _canonical_array(array: np.ndarray) -> np.ndarray | list:
    """Coerce `array` to a dtype the binding moves without copying.

    Floats become float64 and ints int64; a string array becomes a list.
    """
    kind = array.dtype.kind
    if kind == "f":
        return np.asarray(array, dtype=np.float64)
    if kind in "iu":
        return np.asarray(array, dtype=np.int64)
    if kind in "US":
        return array.tolist()
    return array


def _looks_like(obj: object, module: str, name: str) -> bool:
    """Report whether `obj`'s type or any base is `module.name`, without importing."""
    return any(
        base.__module__ == module and base.__name__ == name
        for base in type(obj).__mro__
    )

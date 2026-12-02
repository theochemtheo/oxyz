"""The annotation parser and the closed set of record field types."""

from __future__ import annotations

import dataclasses
import math
import types
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    TypeAliasType,
    Union,
    get_args,
    get_origin,
)

import numpy as np
import numpy.typing as npt

from oxyz import _summary
from oxyz._project import _fill_matches_kind
from oxyz._schema import KIND_TO_LETTER, Kind, column_sig, metadata_sig
from oxyz._schema_match import SchemaError, column_signature, metadata_signature

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from oxyz._record import FieldSpec, Fill

type _Form = Literal["scalar", "array", "list", "rows"]

_SCALAR_TYPES: dict[Kind, type] = {
    Kind.REAL: float,
    Kind.INT: int,
    Kind.BOOL: bool,
    Kind.STR: str,
}
_DTYPES: dict[Kind, np.dtype] = {
    Kind.REAL: np.dtype(np.float64),
    Kind.INT: np.dtype(np.int64),
    Kind.BOOL: np.dtype(np.bool_),
}
_NUMPY_KINDS: dict[str, Kind] = {
    "f": Kind.REAL,
    "i": Kind.INT,
    "u": Kind.INT,
    "b": Kind.BOOL,
}
_ARRAY_ANNOTATIONS: dict[Kind, Any] = {
    Kind.REAL: npt.NDArray[np.float64],
    Kind.INT: npt.NDArray[np.int64],
    Kind.BOOL: npt.NDArray[np.bool_],
}
_STRING_ANNOTATIONS: tuple[Any, ...] = (str, list[str], list[list[str]])


@dataclass(frozen=True)
class FieldType:
    """How one record field is typed, checked, cast and batched.

    The frame form describes a record's value; the batch form (`batch_form`)
    the value a batch holds, with a leading frame axis on per-frame fields.
    `has_unit` marks a type whose file unit is resolved at binding.
    """

    has_unit: ClassVar[bool] = False

    kind: Kind
    axis: Literal["column", "metadata"]
    width: int = 1
    shape: tuple[int, ...] = ()
    optional: bool = False
    layout: Literal["plain", "cell", "matrix3"] = "plain"
    batch_form: bool = False

    def check(self, value: object, *, rows: int | None) -> None:
        """Raise unless `value` has this form's type and shape.

        `rows` is the expected leading length, or `None` to leave it
        unchecked. A wrong Python type or dtype is a `TypeError`; a wrong
        width, shape or row count a `ValueError`.
        """
        if value is None:
            if not self.optional:
                raise TypeError("is None but the field is not optional")
            if self.batch_form:
                raise TypeError("is None, which a batch never holds")
            return
        leading, trailing = self._value_shape()
        if self.kind == Kind.STR:
            dims = [(k, "items") for k in trailing]
            _check_strings(value, [(rows, "rows"), *dims] if leading else dims)
        elif leading or trailing:
            self._check_array(value, rows=rows, leading=leading, trailing=trailing)
        elif not _scalar_matches(value, self.kind):
            expected = _SCALAR_TYPES[self.kind].__name__
            raise TypeError(f"expected {expected}, got {type(value).__name__}")

    def cast(self, raw: object, *, owned: bool) -> object:
        """Turn a stored value into the field value.

        Unless `owned`, an array comes back read-only and a list as a copy.
        """
        if isinstance(raw, np.ndarray):
            return self._cast_array(raw, owned=owned)
        if isinstance(raw, list):
            if self.axis == "metadata" and not self.batch_form and _nested(raw):
                return _flattened(raw)
            if owned:
                return raw
            return [list(row) if isinstance(row, list) else row for row in raw]
        if (
            self.kind == Kind.REAL
            and isinstance(raw, int)
            and not isinstance(raw, bool)
        ):
            return float(raw)
        return raw

    def unbox(self, row: object) -> object:
        """Turn one batch row into the frame value."""
        if isinstance(row, np.generic):
            return row.item()
        if isinstance(row, list):
            return list(row)
        return row

    def signature(self) -> str:
        """Return the signature of this field's value in a file: `R:3`, `R[9]`."""
        if self.axis == "column":
            return column_sig(self.kind, self.width)
        return metadata_sig(self.kind, self.shape)

    def declaration(self) -> str:
        """Describe the field as declared, for diagnostics: its signature here."""
        return self.signature()

    def takes(self, kind: Kind | None, *, strict: bool) -> bool:
        """Report whether a value of `kind` fits this field.

        It fits if it has the field's kind, or is an integer for a float
        field unless `strict`.
        """
        return kind == self.kind or (not strict and self._promotes(kind))

    def strict_note(self, kind: Kind | None) -> str:
        """Return the note on a refused `kind` that only strictness refuses."""
        return "; the record is strict" if self._promotes(kind) else ""

    def batch_fill(self, fill: Fill | None) -> Fill | None:
        """Return what a batch fills an absent value with, given the declared `fill`.

        An optional float field defaults to NaN; `None` means nothing fills it.
        """
        if fill is None and self.optional and self.kind == Kind.REAL:
            return math.nan
        return fill

    def no_null(self) -> str:
        """Describe why `batch_fill` found nothing, for an optional field."""
        letter = KIND_TO_LETTER[self.kind]
        return f"an optional {letter} field has no natural null; give it a fill="

    def batched(self) -> FieldType:
        """Return the batch form of this field type."""
        return self if self.batch_form else dataclasses.replace(self, batch_form=True)

    def annotation(self) -> object:
        """Return the canonical annotation of this form's value."""
        leading, trailing = self._value_shape()
        depth = int(leading) + len(trailing)
        if self.kind == Kind.STR:
            bare = _STRING_ANNOTATIONS[depth]
        elif depth:
            bare = _ARRAY_ANNOTATIONS[self.kind]
        else:
            bare = _SCALAR_TYPES[self.kind]
        return bare | None if self.optional and not self.batch_form else bare

    def accepts(self, annotation: object) -> bool:
        """Report whether `annotation` declares this form's value."""
        value, optional = _strip_none(_bare(annotation))
        own_value, own_optional = _strip_none(_bare(self.annotation()))
        found = _describe(value)
        return (
            found is not None
            and found == _describe(own_value)
            and optional == own_optional
        )

    def filled(self, fill: Fill, *, rows: int, owned: bool = True) -> object:
        """Return `fill` as a value of this form; `rows` sizes a leading row axis.

        Unless `owned`, an array comes back read-only.
        """
        dims = self._stored_shape(rows)
        if self.kind == Kind.STR:
            return _repeated(fill, dims)
        if not dims:
            return _SCALAR_TYPES[self.kind](fill)
        full = np.full(dims, fill, dtype=_DTYPES[self.kind])
        return self._cast_array(full, owned=owned)

    def empty(self) -> object:
        """Return a zero-row value of the batch form."""
        if self.kind == Kind.STR:
            return []
        _, trailing = self._value_shape()
        return np.empty((0, *trailing), dtype=_DTYPES[self.kind])

    def equal(self, a: object, b: object) -> bool:
        """Report whether two field values hold the same data, NaN equal to NaN."""
        return _summary.values_equal(a, b)

    def summarise(self, value: object) -> str:
        """Describe a field value: a scalar by its repr, an array by dtype and shape."""
        if isinstance(value, (np.ndarray, list)):
            return _summary.summarise(value)
        return repr(value)

    def shown(self, value: object, rows: int | None = None) -> tuple[object, str]:  # noqa: ARG002 — an array is shown whole
        """Return the numbers a notebook shows for a value, and their unit or `""`.

        With `rows`, only an array's first `rows` rows need be returned.
        """
        return value, ""

    def outline(self, value: object) -> object:
        """Return a value with the dtype and shape a notebook shows for `value`."""
        return value

    def _promotes(self, kind: Kind | None) -> bool:
        return kind == Kind.INT and self.kind == Kind.REAL

    def _stored_shape(self, rows: int) -> tuple[int, ...]:
        """Return the shape a reader stores this form's value in, before any cast."""
        if self.axis == "column":
            return (rows,) if self.width == 1 else (rows, self.width)
        return (rows, *self.shape) if self.batch_form else self.shape

    def _value_shape(self) -> tuple[bool, tuple[int, ...]]:
        """Whether the value has a leading row axis, and its shape after it."""
        if self.axis == "column":
            return True, (() if self.width == 1 else (self.width,))
        trailing = self.shape if self.layout == "plain" else (3, 3)
        return self.batch_form, trailing

    def _check_array(
        self,
        value: object,
        *,
        rows: int | None,
        leading: bool,
        trailing: tuple[int, ...],
    ) -> None:
        if not isinstance(value, np.ndarray):
            raise TypeError(f"expected a numpy array, got {type(value).__name__}")
        dtype = _DTYPES[self.kind]
        if value.dtype != dtype:
            raise TypeError(f"expected dtype {dtype}, got {value.dtype}")
        found = value.shape[1:] if leading else value.shape
        if value.ndim != int(leading) + len(trailing) or found != trailing:
            expected = ("n", *trailing) if leading else trailing
            raise ValueError(
                f"expected shape {_shape(expected)}, got {_shape(value.shape)}"
            )
        if leading and rows is not None and value.shape[0] != rows:
            raise ValueError(f"expected {rows} rows, got {value.shape[0]}")

    def _cast_array(self, raw: np.ndarray, *, owned: bool) -> np.ndarray:
        out = raw
        if self.axis == "metadata" and not self.batch_form and raw.ndim > 1:
            # A nested 3x3 flattened by column is its flat Fortran-order form.
            out = out.reshape(-1, order="F" if self.layout == "matrix3" else "C")
        if self.kind == Kind.REAL and out.dtype.kind in "iu":
            out = out.astype(np.float64)
        if self.layout == "cell":
            out = out.reshape(-1, 3, 3) if self.batch_form else out.reshape(3, 3)
        elif self.layout == "matrix3":
            out = (
                out.reshape(-1, 3, 3).transpose(0, 2, 1)
                if self.batch_form
                else out.reshape(3, 3, order="F")
            )
        if not owned:
            if out is raw:
                out = raw.view()
            out.flags.writeable = False
        return out


def field_value(
    field: FieldType,
    spec: FieldSpec[Any],
    stored: Mapping[str, object],
    *,
    rows: int,
    strict: bool,
    owned: bool,
    checked: bool,
) -> object:
    """Look a field's key up in `stored` and cast it, checking it if `checked`.

    An absent key gives `None` for an optional field, else the declared fill.
    Unless `owned`, arrays come back read-only. With `checked`, for values
    nothing validated upstream, the stored value's kind and width or shape
    must match the field, an integer satisfying a REAL field unless `strict`,
    and the cast value must pass `FieldType.check`, columns at `rows` rows.
    Without it, a present value is trusted to fit, as after projection.
    Raises `SchemaError` naming the key.
    """
    key = spec.key
    assert key is not None  # noqa: S101 — type-narrowing only
    if key not in stored:
        if field.optional:
            return None
        if spec.fill is None:
            raise SchemaError(f"{field.axis} {key!r}: missing (required)", name=key)
        return field.filled(spec.fill, rows=rows, owned=owned)
    raw = stored[key]
    if not checked:
        return field.cast(raw, owned=owned)
    _check_signature(field, key, raw, strict=strict)
    _check_dtype(field, key, raw)
    value = field.cast(raw, owned=owned)
    try:
        field.check(value, rows=rows if field.axis == "column" else None)
    except (TypeError, ValueError) as error:
        raise SchemaError(f"{field.axis} {key!r}: {error}", name=key) from None
    return value


def batch_value(
    field: FieldType,
    batched: FieldType,
    spec: FieldSpec[Any],
    stored: Mapping[str, object],
    *,
    rows: int,
    strict: bool,
) -> tuple[object, bool]:
    """Look a field's key up in a plain batch's `stored` values and cast it.

    `batched` is `field.batched()`. Returns the batch-form value, read-only,
    and whether the key was there.
    An absent key gives the field's fill over `rows` rows, NaN for an
    optional REAL field declared without one. A stored value must have the
    field's kind, an integer satisfying a REAL field unless `strict`, its
    dtype, and `rows` rows of its width or shape. Raises `SchemaError`
    naming the key.
    """
    key = spec.key
    assert key is not None  # noqa: S101 — type-narrowing only
    where = f"{field.axis} {key!r}"
    if key not in stored:
        fill = field.batch_fill(spec.fill)
        if fill is None:
            reason = (
                f"absent, and {field.no_null()}"
                if field.optional
                else "missing (required)"
            )
            raise SchemaError(f"{where}: {reason}", name=key)
        return batched.filled(fill, rows=rows, owned=False), False
    raw = stored[key]
    found = _stored_kind(raw)
    if not field.takes(found, strict=strict):
        described = (
            _summary.summarise(raw)
            if isinstance(raw, (np.ndarray, list))
            else type(raw).__name__
        )
        raise SchemaError(
            f"{where}: expected {field.signature()}, found {described}"
            f"{field.strict_note(found)}",
            name=key,
        )
    _check_dtype(field, key, raw)
    try:
        shape = batched._stored_shape(rows)  # noqa: SLF001 — same module
        if isinstance(raw, np.ndarray) and raw.shape != shape:
            raise ValueError(f"expected shape {_shape(shape)}, got {_shape(raw.shape)}")  # noqa: TRY301 — reported with the check's errors
        value = batched.cast(raw, owned=False)
        batched.check(value, rows=rows)
    except (TypeError, ValueError) as error:
        raise SchemaError(f"{where}: {error}", name=key) from None
    return value, True


def _check_dtype(field: FieldType, key: str, raw: object) -> None:
    """Raise unless a stored array has the field's dtype, or promotes to it.

    Checked before the cast, which may convert to the field's dtype.
    """
    if not isinstance(raw, np.ndarray) or field.kind not in _DTYPES:
        return
    expected = _DTYPES[field.kind]
    promotes = field._promotes(_NUMPY_KINDS.get(raw.dtype.kind))  # noqa: SLF001 — same module
    if raw.dtype != expected and not promotes:
        raise SchemaError(
            f"{field.axis} {key!r}: expected dtype {expected}, got {raw.dtype}",
            name=key,
        )


def _stored_kind(raw: object) -> Kind | None:
    if isinstance(raw, np.ndarray):
        return _NUMPY_KINDS.get(raw.dtype.kind)
    if isinstance(raw, list):
        return Kind.STR
    return None


def _check_signature(field: FieldType, key: str, raw: object, *, strict: bool) -> None:
    if isinstance(raw, np.ndarray) and raw.dtype.kind not in _NUMPY_KINDS:
        raise SchemaError(
            f"{field.axis} {key!r}: an array of dtype {raw.dtype} is not a value",
            name=key,
        )
    if field.axis == "column":
        kind, width = column_signature(raw)
        found = column_sig(kind, width)
        agrees = width == field.width
    else:
        kind, shape = _metadata_signature(raw, key)
        found = metadata_sig(kind, shape)
        agrees = shape == field.shape
    if not (agrees and field.takes(kind, strict=strict)):
        note = field.strict_note(kind) if agrees else ""
        raise SchemaError(
            f"{field.axis} {key!r}: expected {field.signature()}, found {found}{note}",
            name=key,
        )


def _metadata_signature(raw: object, key: str) -> tuple[Kind, tuple[int, ...]]:
    """`metadata_signature`, counting a 2-D array or list as its flattened length."""
    if isinstance(raw, np.ndarray) and raw.ndim != 1:
        if raw.ndim == 0:
            raise SchemaError(f"metadata {key!r}: a 0-d array is not a value", name=key)
        raw = raw.reshape(-1)
    elif isinstance(raw, list) and _nested(raw):
        raw = _flattened(raw)
    try:
        return metadata_signature(raw)
    except TypeError as error:
        raise SchemaError(f"metadata {key!r}: {error}", name=key) from None


def _nested(raw: list[Any]) -> bool:
    """Report whether `raw` is a non-empty list of lists: 2-D string metadata."""
    return bool(raw) and all(isinstance(row, list) for row in raw)


def _flattened(rows: list[list[Any]]) -> list[Any]:
    return [item for row in rows for item in row]


def unwrap(annotation: object) -> tuple[object, tuple[object, ...]]:
    """Strip type aliases and `Annotated`; return the bare annotation and metadata."""
    metadata: list[object] = []
    while True:
        origin = get_origin(annotation)
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif isinstance(origin, TypeAliasType):
            annotation = origin.__value__[get_args(annotation)]
        elif origin is Annotated:
            annotation, *extra = get_args(annotation)
            metadata.extend(extra)
        else:
            return annotation, tuple(metadata)


def field_type(annotation: object, spec: FieldSpec[Any]) -> FieldType:
    """Parse a field's unwrapped annotation against its specifier.

    Raises `TypeError` for an annotation outside the supported set.
    """
    if get_origin(annotation) is not type(spec):
        raise TypeError(
            f"annotation {annotation!r} is not {type(spec).__name__}[...], "
            f"the class of its specifier"
        )
    (value,) = get_args(annotation)
    if _holds_unit(value):
        name = type(spec).__name__
        raise TypeError(
            f"a unit inside {name}[...] is not read; write "
            f"Annotated[{name}[...], unit] or {name}(unit=...)"
        )
    value, optional = _strip_none(_bare(value))
    if _from_quantype(value):
        from oxyz._record_quantype import quantity_field

        return quantity_field(value, spec, optional=optional)
    if spec.unit is not None:
        raise TypeError(f"a unit is given, but {annotation!r} is not a quantity")
    found = _describe(value)
    if found is None or found not in _allowed_forms(spec):
        raise _unsupported(annotation, spec)
    kind, _ = found
    if spec.fill is not None and not _fill_matches_kind(spec.fill, kind):
        raise TypeError(
            f"fill {spec.fill!r} is not a valid {kind} value for {annotation!r}"
        )
    return FieldType(
        kind,
        spec.axis,
        width=spec.width,
        shape=spec.shape,
        optional=optional,
        layout=spec.layout,
    )


def _holds_unit(value: object, expanding: frozenset[object] = frozenset()) -> bool:
    """Whether a value type carries a unit in `Annotated` anywhere within it.

    `expanding` holds the aliases being expanded, so a recursive alias ends.
    """
    alias = value if isinstance(value, TypeAliasType) else get_origin(value)
    if isinstance(alias, TypeAliasType):
        if alias in expanding:
            return False
        expanding |= {alias}
    bare, metadata = unwrap(value)
    return any(is_unit(item) for item in metadata) or any(
        _holds_unit(arg, expanding) for arg in get_args(bare)
    )


def is_unit(item: object) -> bool:
    """Whether `item` is a quantype `Unit`, without importing quantype."""
    return _derives(type(item), "Unit")


def _from_quantype(value: object) -> bool:
    """Whether a value type is quantype's, or a quantity of any catalogue."""
    return any(
        in_quantype(getattr(candidate, "__module__", None))
        or _derives(candidate, "Quantity")
        for candidate in (value, get_origin(value))
    )


def _derives(cls: object, name: str) -> bool:
    """Whether `cls` is or subclasses quantype's class `name`."""
    return isinstance(cls, type) and any(
        base.__name__ == name and in_quantype(base.__module__) for base in cls.__mro__
    )


def in_quantype(module: object) -> bool:
    """Whether `module` names quantype or one of its submodules."""
    return isinstance(module, str) and (
        module == "quantype" or module.startswith("quantype.")
    )


def _allowed_forms(spec: FieldSpec[Any]) -> set[tuple[Kind, _Form]]:
    if spec.layout != "plain":
        return {(Kind.REAL, "array")}
    arrays: set[tuple[Kind, _Form]] = {(kind, "array") for kind in _DTYPES}
    if spec.axis == "column":
        if spec.width < 1 or spec.shape:
            return set()
        return arrays | {(Kind.STR, "list" if spec.width == 1 else "rows")}
    if spec.width != 1 or len(spec.shape) > 1 or min(spec.shape, default=1) < 1:
        return set()
    if spec.shape:
        return arrays | {(Kind.STR, "list")}
    return {(kind, "scalar") for kind in _SCALAR_TYPES}


def _describe(value: object) -> tuple[Kind, _Form] | None:
    """Classify a bare value type by kind and form, or `None` if unsupported."""
    for kind, scalar in _SCALAR_TYPES.items():
        if value is scalar:
            return kind, "scalar"
    origin, args = get_origin(value), get_args(value)
    if origin is np.ndarray and len(args) == 2:  # noqa: PLR2004 — shape and dtype
        dtype = _bare(args[1])
        if get_origin(dtype) is np.dtype:
            (scalar,) = get_args(dtype)
            for kind, expected in _DTYPES.items():
                if scalar is expected.type:
                    return kind, "array"
        return None
    if origin is list and len(args) == 1:
        item = _bare(args[0])
        if item is str:
            return Kind.STR, "list"
        if get_origin(item) is list and tuple(map(_bare, get_args(item))) == (str,):
            return Kind.STR, "rows"
    return None


def _bare(annotation: object) -> object:
    return unwrap(annotation)[0]


def _strip_none(value: object) -> tuple[object, bool]:
    if get_origin(value) not in {Union, types.UnionType}:
        return value, False
    members = [_bare(member) for member in get_args(value)]
    rest = [member for member in members if member is not type(None)]
    if len(rest) == 1 and len(members) == 2:  # noqa: PLR2004 — `X | None`
        return rest[0], True
    return value, False


def _unsupported(annotation: object, spec: FieldSpec[Any]) -> TypeError:
    if spec.axis == "column":
        parameters = f"width={spec.width}"
    else:
        parameters = f"shape={spec.shape}"
    return TypeError(f"{annotation!r} with {parameters} is not a supported field type")


def _scalar_matches(value: object, kind: Kind) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return kind == Kind.BOOL
    if kind == Kind.INT:
        return isinstance(value, (int, np.integer))
    if kind == Kind.REAL:
        return isinstance(value, (int, float, np.integer, np.floating))
    if kind == Kind.STR:
        return isinstance(value, str)
    return False


def _repeated(fill: Fill, dims: tuple[int, ...]) -> object:
    if not dims:
        return fill
    return [_repeated(fill, dims[1:]) for _ in range(dims[0])]


def _check_strings(value: object, dims: Sequence[tuple[int | None, str]]) -> None:
    if not dims:
        if not isinstance(value, str):
            raise TypeError(f"expected str, got {type(value).__name__}")
        return
    if not isinstance(value, list):
        raise TypeError(f"expected a list, got {type(value).__name__}")
    (expected, unit), *inner = dims
    if expected is not None and len(value) != expected:
        raise ValueError(f"expected {expected} {unit}, got {len(value)}")
    for item in value:
        _check_strings(item, inner)


def _shape(shape: tuple[object, ...]) -> str:
    return "(" + ", ".join(map(str, shape)) + ("," if len(shape) == 1 else "") + ")"

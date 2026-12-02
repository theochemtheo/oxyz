"""Record fields whose values are quantype quantities."""

from __future__ import annotations

import dataclasses
import functools
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeGuard, cast

import numpy as np
import numpy.typing as npt
import quantype

_MIN = (0, 6)
_BELOW = (0, 7)


def _check_version(version: str) -> None:
    found = re.match(r"(\d+)\.(\d+)", version)
    if found is None or not _MIN <= (int(found[1]), int(found[2])) < _BELOW:
        supported = f">={'.'.join(map(str, _MIN))},<{'.'.join(map(str, _BELOW))}"
        raise ImportError(
            f"oxyz needs quantype{supported} for quantity fields, found {version}; "
            f"install oxyz[quantype]"
        )


# Before quantype's other imports, which an older release may lack.
_check_version(getattr(quantype, "__version__", "unknown"))

from quantype import Unit  # noqa: E402
from quantype.systems import SI, NoSystem, UnitSystem, system_named  # noqa: E402
from quantype.typing import quantity_type  # noqa: E402

from oxyz import _summary  # noqa: E402
from oxyz._project import _fill_matches_kind  # noqa: E402
from oxyz._record import system_label  # noqa: E402
from oxyz._record_fields import (  # noqa: E402
    FieldType,
    _allowed_forms,
    _bare,
    _describe,
    _strip_none,
    _unsupported,
)
from oxyz._schema import Kind  # noqa: E402
from oxyz._schema_match import SchemaError  # noqa: E402
from oxyz._schema_spec import UNIT_SYSTEMS  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from quantype import Quantity
    from quantype.systems import AnySystem

    from oxyz._record import FieldSpec, Fill
    from oxyz._schema_spec import ColumnRule, MetadataRule, SchemaSpec

    type _Fields = tuple[tuple[str, FieldType, FieldSpec[Any]], ...]
    type _Cast = Callable[[Any, bool], Quantity[Any, Any, Any]]
    type _Default = tuple[type, str | type[UnitSystem] | None, Collection[str]]


@dataclass(frozen=True)
class QuantityField(FieldType):
    """A REAL field whose value is a quantity of one kind, in an optional system.

    `declared` is the unit given on the field, unresolved; `unit` the file's
    unit for the field, set at binding, and left out of `==` and `hash`.
    Only a field with `unit` set can cast, fill or build an empty value.
    """

    has_unit: ClassVar[bool] = True

    quantity: type[Quantity[Any, Any, Any]] | None = None
    system: type[AnySystem] = NoSystem
    declared: Unit[Any] | str | None = None
    unit: Unit[Any] | None = dataclasses.field(default=None, compare=False)
    _wrap: _Cast | None = dataclasses.field(
        default=None, init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.unit is not None:
            object.__setattr__(self, "_wrap", self._cast_for(self.unit))

    def resolved(self, unit: Unit[Any]) -> QuantityField:
        """Return this field with the file's unit set, and its cast chosen."""
        return dataclasses.replace(self, unit=unit)

    def check(self, value: object, *, rows: int | None) -> None:
        """Raise unless `value` is this field's kind and system, of its storage form.

        A wrong kind, system or dtype is a `TypeError`; a wrong shape or row
        count a `ValueError`.
        """
        if value is None:
            super().check(value, rows=rows)
            return
        if not self._holds(value):
            kind = self._kind().kind
            raise TypeError(f"expected {kind}, got {type(value).__name__}")
        if value.system is not self.system:
            raise TypeError(
                f"expected system {self.system.__name__}, got {value.system.__name__}"
            )
        super().check(self._numbers(value), rows=rows)

    def cast(self, raw: object, *, owned: bool) -> object:
        """Turn a stored value, in the file's unit, into the field's quantity.

        Unless `owned`, its numbers are read-only: a view of `raw` where the
        file's unit is stored as given, else a converted copy.
        """
        return self._cast()(super().cast(raw, owned=owned), owned)

    def unbox(self, row: object) -> object:
        """Turn one batch row into the frame value: a float quantity for a scalar."""
        if self.axis == "metadata" and not self.shape and self.layout == "plain":
            return cast("Quantity[Any, Any, Any]", row).item()
        return row

    def filled(self, fill: Fill, *, rows: int, owned: bool = True) -> object:
        """Return `fill`, a number in the file's unit, as this form's quantity."""
        return self._cast()(super().filled(fill, rows=rows, owned=owned), owned)

    def empty(self) -> object:
        """Return a zero-row quantity of the batch form."""
        return self._cast()(super().empty(), True)  # noqa: FBT003 — a fresh array is owned

    def equal(self, a: object, b: object) -> bool:
        """Report whether two quantities share kind and system and hold equal values.

        A system field compares the values in its system. Otherwise they
        compare as quantype's `==` does, by the numbers each stores, whatever
        unit it is shown in: in two units, equal when either converts exactly
        onto the other. NaN equals NaN.
        """
        if not (self._holds(a) and self._holds(b)):
            return a is b
        if type(a) is not type(b) or a.system is not b.system:
            return False
        if a.system is not NoSystem:
            return _summary.values_equal(a.value, b.value)
        if a.shape != b.shape:
            return False
        same = np.asarray(a == b)
        if same.all():
            return True
        missing = np.isnan(a.magnitude()) & np.isnan(b.magnitude())
        return bool((same | missing).all())

    def summarise(self, value: object) -> str:
        """Describe a quantity: `Force(float64[3, 3] eV/Å, ASE)`, `Energy(-1.5 Ha)`."""
        if not self._holds(value):
            return super().summarise(value)
        system = "" if value.system is NoSystem else f", {value.system.__name__}"
        numbers = value.magnitude() if value.ndim == 0 else self.outline(value)
        plain = super().summarise(numbers)
        return f"{type(value).__name__}({plain} {_symbol(value)}{system})"

    def shown(self, value: object, rows: int | None = None) -> tuple[object, str]:
        """Return a quantity's magnitude in its display unit, and that unit's symbol.

        With `rows`, an array is cut to its first `rows` rows before converting.
        """
        if not self._holds(value):
            return value, ""
        if rows is not None and value.ndim:
            value = value[:rows]
        return value.magnitude(), _symbol(value)

    def outline(self, value: object) -> object:
        """Return a stand-in with a quantity's dtype and shape, converting nothing."""
        if not self._holds(value):
            return value
        if value.ndim == 0:
            return 0.0  # a scalar quantity field stores a float
        return np.broadcast_to(np.empty((), dtype=value.dtype), value.shape)

    def annotation(self) -> object:
        """Return the canonical annotation of this form's value."""
        # A type checker cannot subscript `type[Quantity]`; quantype can at runtime.
        kind: Any = self.quantity
        storage = self._storage()
        bare = kind[storage] if self.system is NoSystem else kind[storage, self.system]
        return bare | None if self.optional and not self.batch_form else bare

    def accepts(self, annotation: object) -> bool:
        """Report whether `annotation` declares this form's value."""
        value, optional = _strip_none(_bare(annotation))
        try:
            found = quantity_type(value)
        except TypeError:
            return False
        return (
            found is not None
            and found.kind is self.quantity
            and found.system is self.system
            and found.storage is not None
            and _describe(_bare(found.storage)) == _describe(_bare(self._storage()))
            and optional == (self.optional and not self.batch_form)
        )

    def declaration(self) -> str:
        """Describe the field as declared: `R:3 Force[ASE] in Ha/a0`."""
        assert self.quantity is not None  # noqa: S101 — type-narrowing only
        described = f"{self.signature()} {self.quantity.kind}"
        if self.system is not NoSystem:
            described += f"[{self.system.__name__}]"
        if isinstance(self.declared, Unit):
            described += f" in {self.declared.symbol}"
        elif self.declared is not None:
            described += f" in {self.declared}"
        return described

    def _storage(self) -> object:
        leading, trailing = self._value_shape()
        return npt.NDArray[np.float64] if leading or trailing else float

    def _kind(self) -> type[Quantity[Any, Any, Any]]:
        assert self.quantity is not None  # noqa: S101 — type-narrowing only
        return self.quantity

    def _holds(self, value: object) -> TypeGuard[Quantity[Any, Any, Any]]:
        return isinstance(value, self._kind())

    def _numbers(self, value: Quantity[Any, Any, Any]) -> object:
        """Return a quantity's numbers: its value in its system, else its magnitude."""
        return value.magnitude() if self.system is NoSystem else value.value

    def _cast(self) -> _Cast:
        if self._wrap is None:
            raise TypeError(f"{self.declaration()} has no file unit; bind it first")
        return self._wrap

    def _cast_for(self, unit: Unit[Any]) -> _Cast:
        """Choose the cast for numbers in `unit`: wrap them as given, or convert."""
        # A type checker cannot subscript `type[Quantity]`; quantype can at runtime.
        kind: Any = self._kind()
        system = self.system
        storage = self._storage()
        if system is NoSystem:
            stored = _stored_in(kind, unit)
            if stored is not unit:
                return _constructed(kind, storage, unit, stored)
            from_magnitude = kind.from_magnitude
            return lambda raw, _owned: from_magnitude(raw, unit)
        system = cast("type[UnitSystem]", system)
        from_value = kind.from_value
        if unit == system.unit_for(kind):
            return lambda raw, _owned: from_value(raw, system)
        converted = kind[storage, system]
        # quantype refuses a conversion factor beyond float64 on any value.
        converted(_zero(storage), unit, display=False)

        def convert(raw: object, owned: bool) -> Quantity[Any, Any, Any]:  # noqa: FBT001 — the cast's positional signature
            value = converted(raw, unit, display=False)
            numbers = value.value
            if owned or not isinstance(numbers, np.ndarray):
                return value
            # quantype keeps the array for a unit of equal scale under another name.
            if np.may_share_memory(numbers, raw):
                numbers = numbers.copy()
                value = from_value(numbers, system)
            numbers.flags.writeable = False
            return value

        return convert


def quantity_field(
    value_type: object, spec: FieldSpec[Any], *, optional: bool
) -> QuantityField:
    """Parse a quantity value type, `| None` already stripped, against its specifier.

    Raises `TypeError` for a value type from quantype that is not a named kind
    with float or float64 array storage, as the specifier's REAL field takes.
    """
    found = quantity_type(value_type)
    if found is None:
        raise TypeError(f"{value_type!r} is not a quantity type")
    if found.storage is None:
        raise TypeError(
            f"{value_type!r} has no storage; write {found.kind.__name__}[float] "
            f"or {found.kind.__name__}[NDArray[np.float64]]"
        )
    if not found.kind.kind.isidentifier():
        raise TypeError(f"{value_type!r} is not a named kind")
    built = type(found.kind.from_value(0.0, SI))
    if built is not found.kind:
        raise TypeError(
            f"{value_type!r}: quantype builds {built.__name__} in its place; "
            f"annotate the field with {built.__name__}"
        )
    form = _describe(_bare(found.storage))
    if form is None or form[0] != Kind.REAL or form not in _allowed_forms(spec):
        raise _unsupported(value_type, spec)
    if spec.unit is not None and not isinstance(spec.unit, (str, Unit)):
        raise _not_a_unit(spec.unit)
    if spec.fill is not None and not _fill_matches_kind(spec.fill, Kind.REAL):
        raise TypeError(
            f"fill {spec.fill!r} is not a valid {Kind.REAL} value for {value_type!r}"
        )
    return QuantityField(
        Kind.REAL,
        spec.axis,
        width=spec.width,
        shape=spec.shape,
        optional=optional,
        layout=spec.layout,
        quantity=found.kind,
        system=found.system,
        declared=spec.unit,
    )


def resolve_unit(
    name_or_unit: str | Unit[Any], quantity: type[Quantity[Any, Any, Any]]
) -> Unit[Any]:
    """Return the unit of `quantity`'s kind that `name_or_unit` names or is.

    Raises `ValueError` for a unit of another kind or a name quantype cannot
    resolve for the kind, and `TypeError` for anything but a name or a `Unit`.
    """
    if isinstance(name_or_unit, str):
        return quantity.unit_named(name_or_unit)
    if not isinstance(name_or_unit, Unit):
        raise _not_a_unit(name_or_unit)
    # `define_unit` checks the kind nominally, so another catalogue's Energy fails.
    try:
        quantity.define_unit(name_or_unit.name, reference=name_or_unit)
    except ValueError as error:
        raise ValueError(f"{error} (unit {name_or_unit.name!r})") from error
    return name_or_unit


def resolve_system(name_or_class: str | type[UnitSystem]) -> type[UnitSystem]:
    """Return the unit system a built-in system's name names, or the class given.

    Raises `ValueError` for a name not in `UNIT_SYSTEMS`, case-sensitively, and
    `TypeError` for anything but a name or a `UnitSystem` subclass.
    """
    if isinstance(name_or_class, str):
        if name_or_class not in UNIT_SYSTEMS:
            raise ValueError(
                f"unknown unit system {name_or_class!r}; use one of "
                f"{', '.join(UNIT_SYSTEMS)}"
            )
        return system_named(name_or_class)
    if (
        isinstance(name_or_class, type)
        and issubclass(name_or_class, UnitSystem)
        and name_or_class is not UnitSystem
    ):
        return name_or_class
    raise TypeError(
        f"a unit system is a built-in system's name or a UnitSystem class, "
        f"got {name_or_class!r}"
    )


def _not_a_unit(unit: object) -> TypeError:
    return TypeError(f"unit {unit!r} is not a unit name or a quantype Unit")


def resolve_fields(
    fields: _Fields,
    *,
    units: str | type[UnitSystem] | None,
    schema: SchemaSpec | None,
    defaults: Sequence[_Default],
    name: str,
) -> _Fields:
    """Return `fields` with each quantity field's file unit resolved.

    A unit on the field, or in `schema`'s rule for its key, wins; they must
    agree. Otherwise the field takes its kind's unit in the file's unit
    system: `units`, the read's, or `schema.units`, which `bind` has
    checked agree, else the class default of the members that declare the
    field, which must be one. `defaults` holds each member, its default
    and the names of the fields it declares. `name` names the record or
    union in errors.

    Raises `SchemaError` naming the key for disagreeing units or systems, a
    unit quantype cannot resolve for the kind, a system with no unit for
    it, a rule naming another quantity, or no unit at all.
    """
    union = len(defaults) > 1
    found: dict[tuple[type, ...], type[UnitSystem]] = {}

    def file_system(field_name: str) -> type[UnitSystem]:
        # A member that does not declare the field lends it no default.
        declaring = [(m, d) for m, d, names in defaults if field_name in names]
        members = tuple(member for member, _ in declaring)
        if members not in found:
            found[members] = _file_system(units, schema, declaring)
        return found[members]

    resolved: list[tuple[str, FieldType, FieldSpec[Any]]] = []
    for field_name, field, spec in fields:
        if not isinstance(field, QuantityField):
            resolved.append((field_name, field, spec))
            continue
        key = spec.key
        assert key is not None  # noqa: S101 — type-narrowing only
        where = f"{field_name} (in {name})" if union else f"{name}.{field_name}"
        try:
            own = _resolved(
                field,
                _rule(schema, field.axis, key),
                functools.partial(file_system, field_name),
            )
        except _Unresolved as error:
            raise SchemaError(f"{where}: {error}", name=key) from error.__cause__
        resolved.append((field_name, own, spec))
    return tuple(resolved)


def describe_quantities(
    spec: SchemaSpec,
    fields: _Fields,
    *,
    name: str,
    union: bool,
) -> SchemaSpec:
    """Return `spec` with each quantity field's kind and declared unit on its rule.

    Raises `ValueError`, naming the field, for a declared `Unit` that its
    name does not give back.
    """
    described: dict[tuple[str, str], tuple[str, str | None]] = {}
    for field_name, field, key in fields:
        if isinstance(field, QuantityField):
            assert key.key is not None  # noqa: S101 — type-narrowing only
            where = f"{field_name} (in {name})" if union else f"{name}.{field_name}"
            kind = field._kind()  # noqa: SLF001 — same module
            described[field.axis, key.key] = (kind.__name__, _written(field, where))

    def rule[R: (ColumnRule, MetadataRule)](rule: R, axis: str, key: str) -> R:
        found = described.get((axis, key))
        if found is None:
            return rule
        quantity, unit = found
        return dataclasses.replace(rule, quantity=quantity, unit=unit)

    return dataclasses.replace(
        spec,
        columns=tuple(rule(c, "column", c.name) for c in spec.columns),
        metadata=tuple(rule(m, "metadata", m.key) for m in spec.metadata),
    )


def _written(field: QuantityField, where: str) -> str | None:
    """Return the field's declared unit as a schema writes it: a `Unit` by name."""
    declared = field.declared
    if not isinstance(declared, Unit):
        return declared
    try:
        named = resolve_unit(declared.name, field._kind())  # noqa: SLF001 — same module
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    if named != declared:
        raise ValueError(
            f"{where}: unit {declared.name!r} names {named.symbol} in quantype, "
            f"not the declared {declared.symbol}, so a schema cannot carry it"
        )
    return declared.name


class _Unresolved(Exception):  # noqa: N818 — re-raised as a SchemaError
    pass


def _resolved(
    field: QuantityField,
    rule: ColumnRule | MetadataRule | None,
    file_system: Callable[[], type[UnitSystem]],
) -> QuantityField:
    unit = _field_unit(field, rule)
    # A custom system's `unit_for` may refuse a kind, here or in the cast.
    try:
        if unit is None:
            unit = file_system().unit_for(field._kind())  # noqa: SLF001 — same module
        resolved = field.resolved(unit)
        resolved.batched()  # chooses the batch cast now, not once a read has begun
    except (LookupError, TypeError, ValueError) as error:
        raise _Unresolved(str(error)) from error
    return resolved


def _rule(
    schema: SchemaSpec | None, axis: Literal["column", "metadata"], key: str
) -> ColumnRule | MetadataRule | None:
    return None if schema is None else schema.rule_for(key, axis)


def _field_unit(
    field: QuantityField, rule: ColumnRule | MetadataRule | None
) -> Unit[Any] | None:
    """Return the unit the field or its schema rule declares, or `None`."""
    kind = field._kind()  # noqa: SLF001 — same module
    if rule is not None and rule.quantity not in {None, kind.__name__}:
        raise _Unresolved(
            f"schema= gives quantity {rule.quantity!r}, the record reads "
            f"{kind.__name__}"
        )
    sources = [
        (declared, where)
        for declared, where in (
            (field.declared, "on the field"),
            (None if rule is None else rule.unit, "in schema="),
        )
        if declared is not None
    ]
    units = []
    for declared, _ in sources:
        try:
            units.append(resolve_unit(declared, kind))
        except (TypeError, ValueError) as error:
            raise _Unresolved(str(error)) from error
    if any(unit != units[0] for unit in units):
        given = " and ".join(f"{_unit_name(d)!r} {where}" for d, where in sources)
        raise _Unresolved(f"units disagree: {given}")
    return units[0] if units else None


def _file_system(
    units: str | type[UnitSystem] | None,
    schema: SchemaSpec | None,
    defaults: Sequence[tuple[type, str | type[UnitSystem] | None]],
) -> type[UnitSystem]:
    """Return the file's unit system: the read's or the schema's, else the classes'."""
    if units is None and schema is not None:
        units = schema.units
    if units is not None:
        return resolve_system(units)
    found = [
        (member, None if default is None else resolve_system(default))
        for member, default in defaults
    ]
    systems = {system for _, system in found}
    if len(systems) > 1:
        members = ", ".join(
            f"{member.__name__} ({_system_label(system)})" for member, system in found
        )
        raise _Unresolved(
            f"the members' class units differ: {members}; name the file's units "
            "with units= on the read or in the schema"
        )
    system = next(iter(systems), None)
    if system is None:
        raise _Unresolved(
            "no unit declared; give the field a unit=, or name the file's unit "
            "system with units= on the read, in the schema or on the class"
        )
    return system


def _system_label(system: type[UnitSystem] | None) -> str:
    return "none" if system is None else system_label(system)


def _constructed(
    kind: Any,  # noqa: ANN401 — a quantity class, subscripted at runtime
    storage: object,
    unit: Unit[Any],
    stored: Unit[Any] | None,
) -> _Cast:
    """Return the typed-constructor cast, which stores numbers in another unit.

    Unless owned, the array it stores is detached from the input and made
    read-only. `stored` is the unit quantype stores it in, whose magnitude
    is that array itself.
    """
    typed = kind[storage]
    if storage is float:
        typed(0.0, unit)  # quantype checks the conversion here, not mid-read
        return lambda raw, _owned: typed(raw, unit)
    probe = typed(np.zeros(1), unit)
    if stored is None or probe.magnitude(stored) is not probe.magnitude(stored):
        raise _Unresolved(
            f"quantype stores {kind.kind} in {unit.symbol} in a unit oxyz cannot "
            "find, so the numbers could not be kept read-only"
        )

    def construct(raw: object, owned: bool) -> Quantity[Any, Any, Any]:  # noqa: FBT001 — the cast's positional signature
        value = typed(raw, unit)
        if owned:
            return value
        numbers = value.magnitude(stored)
        # A unit normalised at scale 1 keeps the array it was given.
        if np.may_share_memory(numbers, raw):
            value = typed(np.array(raw), unit)
            numbers = value.magnitude(stored)
        numbers.flags.writeable = False
        return value

    return construct


def _zero(storage: object) -> object:
    return 0.0 if storage is float else np.zeros(1)


def _stored_in(kind: Any, unit: Unit[Any]) -> Unit[Any] | None:  # noqa: ANN401 — a quantity class
    """Return the unit quantype stores numbers given in `unit` in, if oxyz finds it.

    That is `unit` itself, unless quantype cannot keep it as given, as for
    an offset or a normalised unit: then the kind's canonical unit.
    """
    try:
        kind.from_magnitude(np.zeros(()), unit)
    except ValueError:
        return _canonical(kind, unit)
    return unit


def _canonical(kind: Any, unit: Unit[Any]) -> Unit[Any] | None:  # noqa: ANN401 — a quantity class
    """Return the canonical unit of `unit`'s kind, from the kind's own catalogue."""
    name = getattr(unit.semantic, "canonical_unit", None)
    return None if name is None else kind.unit_named(name)


def _symbol(value: Quantity[Any, Any, Any]) -> str:
    unit = value.unit
    return "" if unit is None else unit.symbol


def _unit_name(unit: str | Unit[Any]) -> str:
    return unit if isinstance(unit, str) else unit.name

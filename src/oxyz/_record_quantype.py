"""Record fields whose values are quantype quantities."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import quantype
from quantype import Unit
from quantype.systems import BUILTIN_SYSTEMS, NoSystem, UnitSystem, system_named
from quantype.typing import quantity_type

from oxyz._project import _fill_matches_kind
from oxyz._record_fields import (
    FieldType,
    _allowed_forms,
    _bare,
    _describe,
    _strip_none,
    _unsupported,
)
from oxyz._schema import Kind
from oxyz._schema_spec import UNIT_SYSTEMS

if TYPE_CHECKING:
    from quantype import Quantity
    from quantype.systems import AnySystem

    from oxyz._record import FieldSpec

_MIN = (0, 5)
_BELOW = (0, 6)


def _check_version(version: str) -> None:
    found = re.match(r"(\d+)\.(\d+)", version)
    if found is None or not _MIN <= (int(found[1]), int(found[2])) < _BELOW:
        supported = f">={'.'.join(map(str, _MIN))},<{'.'.join(map(str, _BELOW))}"
        raise ImportError(
            f"oxyz needs quantype{supported} for quantity fields, found {version}; "
            f"install oxyz[quantype]"
        )


_check_version(getattr(quantype, "__version__", "unknown"))


@dataclass(frozen=True)
class QuantityField(FieldType):
    """A REAL field whose value is a quantity of one kind, in an optional system.

    `declared` is the unit given on the field, unresolved; `unit` the file's
    unit for the field, set at binding, and left out of `==` and `hash`.
    """

    quantity: type[Quantity[Any, Any, Any]] | None = None
    system: type[AnySystem] = NoSystem
    declared: Unit[Any] | str | None = None
    unit: Unit[Any] | None = dataclasses.field(default=None, compare=False)

    def resolved(self, unit: Unit[Any]) -> QuantityField:
        """Return this field with the file's unit set."""
        return dataclasses.replace(self, unit=unit)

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
    if name_or_unit.kind != quantity.kind:
        raise ValueError(
            f"Expected {quantity.kind}; received {name_or_unit.kind} "
            f"(unit {name_or_unit.name!r})"
        )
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


def system_name(system: type[UnitSystem]) -> str:
    """Return a built-in system's name; raise `ValueError` for any other system."""
    if system not in BUILTIN_SYSTEMS:
        raise ValueError(
            f"unit system {system.name!r} is not built in, so a schema cannot name it"
        )
    return system.name

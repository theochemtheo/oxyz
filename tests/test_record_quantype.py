from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import pytest

pytest.importorskip("quantype")

from quantype import (
    Energy,
    Force,
    Length,
    Pressure,
    Unit,  # noqa: F401 — named in DEFINITION_ERRORS
    u,
)
from quantype.products import ForceAtomCount  # noqa: F401 — named in DEFINITION_ERRORS
from quantype.systems import ASE, BUILTIN_SYSTEMS, NoSystem, UnitSystem
from quantype.typing import quantity_type

from oxyz import Cell, Column, Matrix3, Meta, Record, _record_quantype
from oxyz._record_fields import FieldType
from oxyz._record_quantype import (
    QuantityField,
    resolve_system,
    resolve_unit,
    system_name,
)
from oxyz._schema import Kind
from oxyz._schema_spec import UNIT_SYSTEMS

DATA = Path(__file__).parent / "data"
MAD = DATA / "mad_r2scan_sample.extxyz"

type Array = npt.NDArray[np.float64]


class Sample(Record):
    species: Column[list[str]] = Column()
    positions: Column[Length[Array, ASE]] = Column("pos", width=3)
    forces: Column[Force[Array, ASE]] = Column(width=3)
    energy: Meta[Energy[float, ASE]] = Meta()
    cell: Cell[Length[Array, ASE]] = Cell(fill=0.0)
    stress: Matrix3[Pressure[Array, ASE] | None] = Matrix3()


class MadSample(Sample, units=ASE): ...


class Loose(Record):
    forces: Column[Force[Array]] = Column(width=3)
    energy: Meta[Energy[float]] = Meta()


class MySystem(UnitSystem, name="mine"):
    length = u.angstrom
    energy = u.electron_volt
    time = u.femtosecond


def define(body: str) -> type[Any]:
    """Exec `class Bad(Record):` with `body` here; return `Bad`."""
    source = "class Bad(Record):\n" + "".join(
        f"    {line}\n" for line in body.splitlines()
    )
    namespace = dict(globals())
    exec(compile(source, "<record>", "exec"), namespace)
    return namespace["Bad"]


def fields_of(cls: type[Any]) -> dict[str, FieldType]:
    return {name: ft for name, ft, _ in cls.__record_fields__}


def test_unit_systems_match_quantypes_builtins() -> None:
    assert set(UNIT_SYSTEMS) == {s.name for s in BUILTIN_SYSTEMS}


def test_quantity_field_types() -> None:
    fields = fields_of(Sample)
    forces = fields["forces"]
    assert isinstance(forces, QuantityField)
    assert (
        forces.kind,
        forces.axis,
        forces.width,
        forces.quantity,
        forces.system,
    ) == (Kind.REAL, "column", 3, Force, ASE)
    energy = fields["energy"]
    assert isinstance(energy, QuantityField)
    assert (energy.shape, energy.quantity) == ((), Energy)
    assert fields["cell"].layout == "cell"
    assert fields["stress"].layout == "matrix3"
    assert fields["stress"].optional
    loose = fields_of(Loose)["forces"]
    assert isinstance(loose, QuantityField)
    assert loose.system is NoSystem
    assert type(fields["species"]) is FieldType


def test_a_quantity_field_has_its_real_fields_signature() -> None:
    fields = fields_of(Sample)
    assert [fields[name].signature() for name in fields] == [
        "S:1",
        "R:3",
        "R:3",
        "R",
        "R[9]",
        "R[9]",
    ]


def test_class_units_are_validated_and_inherited() -> None:
    assert MadSample.__record_units__ is ASE
    assert Sample.__record_units__ is None

    class Child(MadSample): ...

    class Named(Record, units="atomic"):
        energy: Meta[Energy[float]] = Meta()

    class Custom(Record, units=MySystem):
        energy: Meta[Energy[float]] = Meta()

    assert Child.__record_units__ is ASE
    assert Named.__record_units__ == "atomic"
    assert Custom.__record_units__ is MySystem
    with pytest.raises(ValueError, match="atomistic, ase, metal"):

        class Bad(Record, units="imperial"): ...


@pytest.mark.parametrize("units", ["ASE", NoSystem, UnitSystem, Energy, 1])
def test_class_units_reject_what_is_not_a_system(units: object) -> None:
    error = ValueError if isinstance(units, str) else TypeError
    with pytest.raises(error, match=r"^Bad: units"):
        type("Bad", (Record,), {}, units=units)


def test_unit_declaration_forms_reach_the_key() -> None:
    class A(Record):
        e: Meta[Energy[float]] = Meta("energy", unit="hartree")

    class B(Record):
        e: Annotated[Meta[Energy[float]], Meta("energy"), u.hartree]

    assert A.e.unit == "hartree"
    assert B.e.unit is u.hartree
    assert fields_of(A)["e"] == QuantityField(
        Kind.REAL, "metadata", quantity=Energy, declared="hartree"
    )
    declared = fields_of(B)["e"]
    assert isinstance(declared, QuantityField)
    assert declared.declared is u.hartree


type HartreeEnergy = Annotated[Meta[Energy[float]], Meta("energy"), u.hartree]
SHARED = Meta("energy")
type SharedEnergy = Annotated[Meta[Energy[float]], SHARED]


def test_an_annotated_unit_leaves_a_shared_specifier_alone() -> None:
    class A(Record):
        e: HartreeEnergy

    class B(Record):
        e: SharedEnergy

    class C(Record):
        e: Annotated[SharedEnergy, u.electron_volt]

    assert (A.e.unit, B.e.unit, C.e.unit) == (u.hartree, None, u.electron_volt)
    assert SHARED.unit is None


def test_every_specifier_takes_a_unit() -> None:
    specs = [
        Column(width=3, unit="eV/Ang"),
        Meta(unit="eV"),
        Cell(unit=u.angstrom),
        Matrix3(unit="eV/Ang^3"),
    ]
    assert [spec.unit for spec in specs] == ["eV/Ang", "eV", u.angstrom, "eV/Ang^3"]
    assert Column().unit is None


DEFINITION_ERRORS = [
    (
        "unit-twice",
        'e: Annotated[Meta[Energy[float]], u.hartree] = Meta(unit="hartree")',
        "e",
        "both unit= and a unit in Annotated",
    ),
    (
        "two-annotated-units",
        "e: Annotated[Meta[Energy[float]], Meta(), u.hartree, u.electron_volt]",
        "e",
        "more than one unit in Annotated",
    ),
    ("unit-on-plain", 'e: Meta[float] = Meta(unit="eV")', "e", "not a quantity"),
    (
        "annotated-unit-on-plain",
        "e: Annotated[Meta[float], Meta(), u.hartree]",
        "e",
        "not a quantity",
    ),
    ("float-column", "f: Column[Force[float]] = Column(width=3)", "f", "not a supp"),
    ("array-scalar-meta", "e: Meta[Energy[Array]] = Meta()", "e", "not a supp"),
    ("float-shaped-meta", "e: Meta[Energy[float]] = Meta(shape=(3,))", "e", "not a s"),
    ("float-cell", "c: Cell[Length[float]] = Cell()", "c", "not a supported"),
    (
        "float32",
        "f: Column[Force[npt.NDArray[np.float32]]] = Column(width=3)",
        "f",
        "not a supported",
    ),
    (
        "int64",
        "f: Column[Force[npt.NDArray[np.int64]]] = Column(width=3)",
        "f",
        "not a supported",
    ),
    ("int-meta", "e: Meta[Energy[int]] = Meta()", "e", "not a supported"),
    ("bare-kind", "f: Column[Force] = Column(width=3)", "f", "no storage"),
    (
        "product",
        "f: Column[ForceAtomCount[Array]] = Column(width=3)",
        "f",
        "not a named kind",
    ),
    ("not-a-quantity", "e: Meta[Unit] = Meta()", "e", "not a quantity type"),
    ("unit-type", "e: Meta[Energy[float]] = Meta(unit=3)", "e", "unit 3 is not"),
    ("fill", 'e: Meta[Energy[float]] = Meta(fill="x")', "e", "fill 'x'"),
]


@pytest.mark.parametrize(
    ("body", "field", "reason"),
    [pytest.param(*case, id=case_id) for case_id, *case in DEFINITION_ERRORS],
)
def test_definition_errors(body: str, field: str, reason: str) -> None:
    with pytest.raises(TypeError, match=rf"^Bad\.{field}: .*{reason}"):
        define(body)


def test_declared_unit_takes_part_in_equality_and_the_resolved_unit_does_not() -> None:
    declared = QuantityField(Kind.REAL, "metadata", quantity=Energy, declared="eV")
    other = QuantityField(Kind.REAL, "metadata", quantity=Energy, declared="hartree")
    assert declared != other
    resolved = declared.resolved(u.electron_volt)
    assert resolved.unit is u.electron_volt
    assert resolved == declared
    assert hash(resolved) == hash(declared)
    assert declared != FieldType(Kind.REAL, "metadata")


def test_batch_form_of_a_quantity() -> None:
    energy = fields_of(Sample)["energy"].batched()
    assert isinstance(energy, QuantityField)
    assert (energy.quantity, energy.system, energy.batch_form) == (Energy, ASE, True)
    assert quantity_type(energy.annotation()) == quantity_type(
        Energy[npt.NDArray[np.float64], ASE]
    )
    assert energy.accepts(Energy[Array, ASE])
    assert not energy.accepts(Energy[Array])
    assert not energy.accepts(Force[Array, ASE])
    assert not energy.accepts(Energy[float, ASE])
    assert not energy.accepts(Energy[Array, ASE] | None)
    assert not energy.accepts(Array)


def test_frame_form_annotation_of_a_quantity() -> None:
    fields = fields_of(Sample)
    assert fields["energy"].annotation() == Energy[float, ASE]
    assert fields["stress"].annotation() == (
        Pressure[npt.NDArray[np.float64], ASE] | None
    )
    assert fields["stress"].accepts(Pressure[Array, ASE] | None)
    assert not fields["stress"].accepts(Pressure[Array, ASE])
    assert fields_of(Loose)["energy"].annotation() == Energy[float]
    assert fields_of(Loose)["energy"].accepts(Energy[float])


def test_declaration_names_kind_system_and_declared_unit() -> None:
    class Declared(Record):
        forces: Column[Force[Array, ASE]] = Column(width=3, unit=u.hartree_per_bohr)
        energy: Meta[Energy[float]] = Meta(unit="hartree")
        stress: Matrix3[Pressure[Array, ASE] | None] = Matrix3()
        step: Meta[int] = Meta()

    assert [ft.declaration() for ft in fields_of(Declared).values()] == [
        "R:3 Force[ASE] in Ha/a0",
        "R Energy in hartree",
        "R[9] Pressure[ASE]",
        "I",
    ]


def test_resolve_unit_and_system() -> None:
    assert resolve_unit("hartree_per_bohr", Force) is resolve_unit("Ha/a0", Force)
    assert resolve_unit(u.hartree, Energy) is u.hartree
    with pytest.raises(ValueError, match="Expected Force; received Energy"):
        resolve_unit(u.hartree, Force)
    with pytest.raises(ValueError, match="hartre"):
        resolve_unit("hartre", Energy)
    assert resolve_system("ase") is ASE
    assert resolve_system(ASE) is ASE
    assert resolve_system(MySystem) is MySystem
    assert system_name(ASE) == "ase"
    with pytest.raises(ValueError, match="atomistic, ase"):
        resolve_system("ASE")
    with pytest.raises(TypeError):
        resolve_system(NoSystem)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        resolve_system(UnitSystem)
    with pytest.raises(TypeError, match="unit 3 is not"):
        resolve_unit(3, Energy)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="mine"):
        system_name(MySystem)


@pytest.mark.parametrize("version", ["0.4.0", "0.6.0", "1.0", "unknown"])
def test_unsupported_quantype_version_gives_the_install_hint(version: str) -> None:
    with pytest.raises(
        ImportError,
        match=rf"quantype>=0\.5,<0\.6 .*found {version}; install oxyz\[quantype\]",
    ):
        _record_quantype._check_version(version)


@pytest.mark.parametrize("version", ["0.5.0", "0.5.12", "0.5.1rc1"])
def test_supported_quantype_versions_pass(version: str) -> None:
    _record_quantype._check_version(version)

from __future__ import annotations

import dataclasses
import importlib
import pickle
import re
import sys
import tempfile
import types
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import pytest

pytest.importorskip("quantype")

from quantype import (
    Dimensionless,
    Energy,
    Force,
    Length,
    Pressure,
    Temperature,
    Unit,
    u,
)
from quantype import testing as qt
from quantype.products import ForceAtomCount  # noqa: F401 — named in DEFINITION_ERRORS
from quantype.systems import ASE, BUILTIN_SYSTEMS, Atomic, NoSystem, UnitSystem
from quantype.typing import quantity_type

import oxyz
from oxyz import (
    Cell,
    Column,
    Matrix3,
    Meta,
    MetadataRule,
    Record,
    SchemaError,
    SchemaSpec,
    _record_quantype,
)
from oxyz._record_bind import bind
from oxyz._record_fields import FieldType
from oxyz._record_quantype import (
    QuantityField,
    resolve_system,
    resolve_unit,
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


EV_PER_NM = Force.unit_named("eV/nm")


@pytest.mark.parametrize("units", [None, "ase"])
def test_an_annotated_composed_unit_is_honoured(units: str | None) -> None:
    class Annotation(Record, units=units):
        forces: Annotated[Column[Force[Array, ASE]], Column(width=3), EV_PER_NM]

    class Field(Record, units=units):
        forces: Column[Force[Array, ASE]] = Column(width=3, unit=EV_PER_NM)

    assert type(EV_PER_NM) is not Unit
    assert Annotation.forces.unit is EV_PER_NM
    annotated = oxyz.read(MAD, 150, record=Annotation).forces.value
    np.testing.assert_array_equal(
        annotated, oxyz.read(MAD, 150, record=Field).forces.value
    )
    plain = np.asarray(oxyz.read(MAD, 150).columns["forces"])
    np.testing.assert_allclose(annotated, plain / 10, rtol=1e-12)


def test_every_specifier_takes_a_unit() -> None:
    specs = [
        Column(width=3, unit="eV/Ang"),
        Meta(unit="eV"),
        Cell(unit=u.angstrom),
        Matrix3(unit="eV/Ang^3"),
    ]
    assert [spec.unit for spec in specs] == ["eV/Ang", "eV", u.angstrom, "eV/Ang^3"]
    assert Column().unit is None


type InnerHartree = Annotated[Energy[float, ASE], u.hartree]


class TaggedEnergy(Energy): ...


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
    (
        "unit-inside-specifier",
        "e: Meta[Annotated[Energy[float, ASE], u.hartree]] = Meta()",
        "e",
        r"a unit inside Meta\[\.\.\.\] is not read; write Annotated\[Meta",
    ),
    (
        "unit-inside-optional",
        "e: Meta[Annotated[Energy[float], u.hartree] | None] = Meta()",
        "e",
        r"a unit inside Meta\[",
    ),
    (
        "unit-inside-alias",
        "e: Meta[InnerHartree] = Meta()",
        "e",
        r"a unit inside Meta\[",
    ),
    (
        "unit-in-storage",
        "e: Meta[Energy[Annotated[float, u.hartree], ASE]] = Meta()",
        "e",
        r"a unit inside Meta\[",
    ),
    (
        "unit-in-array-storage",
        "f: Column[Force[Annotated[Array, u.hartree_per_bohr]]] = Column(width=3)",
        "f",
        r"a unit inside Column\[",
    ),
    (
        "quantity-subclass",
        "e: Meta[TaggedEnergy[float]] = Meta()",
        "e",
        "quantype builds Energy in its place; annotate the field with Energy",
    ),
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
    with pytest.raises(ValueError, match="atomistic, ase"):
        resolve_system("ASE")
    with pytest.raises(TypeError):
        resolve_system(NoSystem)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        resolve_system(UnitSystem)
    with pytest.raises(TypeError, match="unit 3 is not"):
        resolve_unit(3, Energy)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("version", ["0.5.0", "0.7.0", "1.0", "unknown"])
def test_unsupported_quantype_version_gives_the_install_hint(version: str) -> None:
    with pytest.raises(
        ImportError,
        match=rf"quantype>=0\.6,<0\.7 .*found {version}; install oxyz\[quantype\]",
    ):
        _record_quantype._check_version(version)


@pytest.mark.parametrize("version", ["0.6.0", "0.6.12", "0.6.1rc1"])
def test_supported_quantype_versions_pass(version: str) -> None:
    _record_quantype._check_version(version)


def test_a_quantype_too_old_to_import_from_gives_the_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = types.ModuleType("quantype")
    old.__dict__.update(__version__="0.4.0", Unit=Unit)
    systems = types.ModuleType("quantype.systems")
    systems.__dict__.update(NoSystem=NoSystem, UnitSystem=UnitSystem)
    monkeypatch.setitem(sys.modules, "quantype", old)
    monkeypatch.setitem(sys.modules, "quantype.systems", systems)
    monkeypatch.delitem(sys.modules, "oxyz._record_quantype")
    with pytest.raises(ImportError, match=r"found 0\.4\.0; install oxyz\[quantype\]"):
        importlib.import_module("oxyz._record_quantype")


def _in_atomic(value: Any, kind: Any) -> Any:
    return kind.from_value(value, ASE).magnitude(Atomic.unit_for(kind))


@pytest.fixture(scope="module")
def atomic_twin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The first 20 MAD frames rewritten in hartree, bohr and Ha/a0, with oxyz.write."""
    frames = []
    for frame in oxyz.read(MAD, slice(0, 20)):
        columns = dict(frame.columns)
        columns["pos"] = _in_atomic(columns["pos"], Length)
        columns["forces"] = _in_atomic(columns["forces"], Force)
        metadata = dict(frame.metadata)
        metadata["energy"] = _in_atomic(metadata["energy"], Energy)
        if "Lattice" in metadata:
            metadata["Lattice"] = _in_atomic(metadata["Lattice"], Length)
        if "stress" in metadata:
            metadata["stress"] = _in_atomic(metadata["stress"], Pressure)
        frames.append(oxyz.Frame(frame.n_atoms, columns, metadata))
    path = tmp_path_factory.mktemp("twin") / "atomic.extxyz"
    oxyz.write(path, frames)
    return path


def unparseable(tmp_path: Path) -> Path:
    """A file whose first line is not an atom count, so reading it fails."""
    path = tmp_path / "unparseable.xyz"
    path.write_text("not an atom count\n")
    return path


def test_golden_against_quantype() -> None:
    plain = oxyz.read(MAD, 150)
    r = oxyz.read(MAD, 150, record=Sample, units=ASE)
    qt.assert_allclose(r.forces, Force.from_value(plain.columns["forces"], ASE))
    qt.assert_allclose(r.positions, Length.from_value(plain.columns["pos"], ASE))
    qt.assert_allclose(r.energy, Energy.from_value(plain.metadata["energy"], ASE))
    lattice = np.asarray(plain.metadata["Lattice"]).reshape(3, 3)
    qt.assert_allclose(r.cell, Length.from_value(lattice, ASE))
    stress = np.asarray(plain.metadata["stress"]).reshape(3, 3, order="F")
    assert r.stress is not None
    qt.assert_allclose(r.stress, Pressure.from_value(stress, ASE))
    assert type(r.energy.value) is float


def test_no_system_field_keeps_the_file_unit(atomic_twin: Path) -> None:
    r = oxyz.read(atomic_twin, 0, record=Loose, units="atomic")
    assert r.forces.system is NoSystem
    assert r.forces.unit is u.hartree_per_bohr
    assert r.energy.unit is u.hartree
    plain = oxyz.read(atomic_twin, 0)
    np.testing.assert_array_equal(r.forces.magnitude(), plain.columns["forces"])
    assert r.energy.magnitude() == plain.metadata["energy"]


def test_zero_copy_paths() -> None:
    f = oxyz.read(MAD, 0)
    r = bind(Sample, units=ASE).cast_frame(f, owned=False)
    assert isinstance(r, Sample)
    assert np.shares_memory(r.forces.value, f.columns["forces"])
    assert not r.forces.value.flags.writeable
    assert oxyz.read(MAD, 0, record=MadSample).forces.value.flags.writeable
    loose = bind(Loose, units=ASE).cast_frame(f, owned=False)
    assert isinstance(loose, Loose)
    assert np.shares_memory(loose.forces.magnitude(), f.columns["forces"])
    assert not loose.forces.magnitude().flags.writeable


def test_numbers_in_the_wanted_unit_take_the_trusted_wrap(
    monkeypatch: pytest.MonkeyPatch, atomic_twin: Path
) -> None:
    # The typed constructor also keeps an array it need not scale, so only the
    # constructor's cost, not memory, tells the paths apart.
    class Fresh(Record):
        forces: Column[Force[Array, ASE]] = Column(width=3)
        energy: Meta[Energy[float]] = Meta()

    calls: list[str] = []
    from_value, from_magnitude = Force.from_value, Energy.from_magnitude

    def counted_value(raw: Any, system: Any) -> Any:
        calls.append("from_value")
        return from_value(raw, system)

    def counted_magnitude(raw: Any, unit: Any) -> Any:
        if not (isinstance(raw, np.ndarray) and raw.ndim == 0):  # binding's probe
            calls.append("from_magnitude")
        return from_magnitude(raw, unit)

    monkeypatch.setattr(Force, "from_value", counted_value)
    monkeypatch.setattr(Energy, "from_magnitude", counted_magnitude)
    oxyz.read(MAD, 0, record=Fresh, units=ASE)
    oxyz.read(atomic_twin, 0, record=Fresh, units="atomic")
    assert sorted(calls) == ["from_magnitude", "from_magnitude", "from_value"]


def test_a_converted_field_never_shares_memory(atomic_twin: Path) -> None:
    f = oxyz.read(atomic_twin, 0)
    r = bind(Sample, units="atomic").cast_frame(f, owned=False)
    assert isinstance(r, Sample)
    assert not np.shares_memory(r.forces.value, f.columns["forces"])
    assert not r.forces.value.flags.writeable
    assert oxyz.read(
        atomic_twin, 0, record=Sample, units="atomic"
    ).forces.value.flags.writeable


def test_one_record_two_files(atomic_twin: Path) -> None:
    a = oxyz.read(MAD, slice(0, 20), record=Sample, units=ASE)
    b = oxyz.read(atomic_twin, record=Sample, units="atomic")
    for x, y in zip(a, b, strict=True):
        qt.assert_allclose(x.forces, y.forces, rtol=1e-9)
        qt.assert_allclose(x.positions, y.positions, rtol=1e-9)
        qt.assert_allclose(x.energy, y.energy, rtol=1e-9)


def _part(text: str, field: str) -> str:
    found = re.search(rf"{field}=(\w+\([^)]*\))", text)
    assert found is not None, text
    return found[1]


def test_converted_and_wrapped_fields_print_alike(atomic_twin: Path) -> None:
    a = oxyz.read(MAD, 0, record=Sample, units=ASE)
    b = oxyz.read(atomic_twin, 0, record=Sample, units="atomic")
    assert _part(repr(a), "forces") == _part(repr(b), "forces")
    assert _part(repr(a), "forces") == f"Force(float64[{a.n_atoms}, 3] eV/Å, ASE)"
    assert _part(repr(a), "energy").startswith("Energy(-")
    assert _part(repr(a), "energy").endswith(" eV, ASE)")
    loose = repr(oxyz.read(atomic_twin, 0, record=Loose, units="atomic"))
    assert _part(loose, "forces") == f"Force(float64[{a.n_atoms}, 3] Ha/a0)"
    html = a._repr_html_()
    assert "eV/Å" in html
    energy = re.search(
        r"<tr><td>energy</td>(?:<td>[^<]*</td>){2}<td>([^<]*)</td>", html
    )
    assert energy is not None, html
    assert re.fullmatch(r"-\d+\.\d+ eV", energy[1]), energy[1]


def test_declaration_forms_give_identical_records(atomic_twin: Path) -> None:
    class Field(Record):
        energy: Meta[Energy[float, ASE]] = Meta(unit="hartree")

    class Annotation(Record):
        energy: Annotated[Meta[Energy[float, ASE]], Meta(), u.hartree]

    class Plain(Record):
        energy: Meta[Energy[float, ASE]] = Meta()

    class Default(Plain, units="atomic"): ...

    rule = SchemaSpec(
        metadata=(MetadataRule("energy", Kind.REAL, quantity="Energy", unit="hartree"),)
    )
    read = [
        oxyz.read(atomic_twin, record=Field),
        oxyz.read(atomic_twin, record=Annotation),
        oxyz.read(atomic_twin, record=Plain, schema=rule),
        oxyz.read(atomic_twin, record=Plain, units="atomic"),
        oxyz.read(atomic_twin, record=Default),
    ]
    energies = [[r.energy.value for r in records] for records in read]
    assert all(found == energies[0] for found in energies)
    expected = [
        Energy[float, ASE](f.metadata["energy"], u.hartree, display=False).value
        for f in oxyz.read(atomic_twin)
    ]
    assert energies[0] == expected
    assert oxyz.read(MAD, record=Sample, units=ASE) == oxyz.read(
        MAD, record=Sample, units="ase"
    )


class NoUnit(Record):
    energy: Meta[Energy[float]] = Meta()


class ElectronVolts(Record):
    energy: Meta[Energy[float]] = Meta(unit="eV")


class Stressed(Record):
    stress: Matrix3[Pressure[Array] | None] = Matrix3()


class WrongKind(Record):
    forces: Column[Force[Array]] = Column(width=3, unit="eV")


class Typo(Record):
    energy: Meta[Energy[float]] = Meta(unit="hartre")


class AseMolecule(Record, units="ase"):
    energy: Meta[Energy[float]] = Meta()
    subset: Meta[str] = Meta()


class AtomicCrystal(Record, units="atomic"):
    energy: Meta[Energy[float]] = Meta()
    cell: Cell[Array] = Cell()


def _energy_rule(**rule: Any) -> SchemaSpec:
    return SchemaSpec(metadata=(MetadataRule("energy", Kind.REAL, **rule),))


RESOLUTION_ERRORS = [
    ("no-unit", NoUnit, {}, "energy", r"NoUnit\.energy: no unit"),
    (
        "field-and-rule-differ",
        ElectronVolts,
        {"schema": _energy_rule(quantity="Energy", unit="hartree")},
        "energy",
        r"ElectronVolts\.energy: .*'eV'.*'hartree'",
    ),
    (
        "rule-names-another-kind",
        Stressed,
        {
            "units": "ase",
            "schema": SchemaSpec(
                metadata=(
                    MetadataRule(
                        "stress", Kind.REAL, shape=(9,), quantity="EnergyDensity"
                    ),
                )
            ),
        },
        "stress",
        r"Stressed\.stress: .*EnergyDensity.*Pressure",
    ),
    ("wrong-kind", WrongKind, {}, "forces", r"WrongKind\.forces: Expected Force"),
    ("unknown-unit", Typo, {}, "energy", r"Typo\.energy: .*'hartre'"),
    (
        "unknown-unit-in-rule",
        NoUnit,
        {"schema": _energy_rule(quantity="Energy", unit="hartre")},
        "energy",
        r"NoUnit\.energy: .*'hartre'",
    ),
    (
        "members-differ",
        AseMolecule | AtomicCrystal,
        {},
        "energy",
        r"energy.*AseMolecule \(ase\).*AtomicCrystal \(atomic\)",
    ),
]


@pytest.mark.parametrize(
    ("record", "options", "name", "pattern"),
    [pytest.param(*case, id=case_id) for case_id, *case in RESOLUTION_ERRORS],
)
def test_unit_resolution_errors(
    tmp_path: Path,
    record: Any,
    options: dict[str, Any],
    name: str,
    pattern: str,
) -> None:
    with pytest.raises(SchemaError, match=pattern) as e:
        oxyz.read(unparseable(tmp_path), record=record, **options)
    assert (e.value.name, e.value.frame_index) == (name, None)


def test_quantypes_refusal_is_kept_as_the_cause(tmp_path: Path) -> None:
    with pytest.raises(SchemaError) as e:
        oxyz.read(unparseable(tmp_path), record=WrongKind)
    assert isinstance(e.value.__cause__, ValueError)
    assert "Expected Force; received Energy" in str(e.value.__cause__)


@pytest.mark.parametrize("units", ["ASE", "imperial", u.hartree, NoSystem])
def test_unknown_read_units_raise_before_reading(tmp_path: Path, units: Any) -> None:
    error = ValueError if isinstance(units, str) else TypeError
    with pytest.raises(error, match="units"):
        oxyz.read(unparseable(tmp_path), record=Sample, units=units)


@pytest.mark.parametrize(("units", "twin"), [(ASE, False), ("atomic", True)])
def test_iread_takes_units_as_read_does(
    atomic_twin: Path, units: Any, *, twin: bool
) -> None:
    path = atomic_twin if twin else MAD
    expected = oxyz.read(path, record=Sample, units=units)
    assert list(oxyz.iread(path, record=Sample, units=units)) == expected


@pytest.mark.parametrize(("units", "twin"), [(ASE, False), ("atomic", True)])
def test_iread_batch_takes_units_as_read_batch_does(
    atomic_twin: Path, units: Any, *, twin: bool
) -> None:
    path = atomic_twin if twin else MAD
    form = oxyz.RecordBatch[Sample]
    full = oxyz.read_batch(path, record=form, units=units)
    batches = list(oxyz.iread_batch(path, record=form, units=units, frames_per_batch=8))
    assert sum(map(len, batches)) == len(full)
    assert all(b == full[i * 8 : (i + 1) * 8] for i, b in enumerate(batches))


@pytest.mark.parametrize(
    ("record", "units", "error", "pattern"),
    [
        (NoUnit, None, SchemaError, "no unit declared"),
        (Sample, "imperial", ValueError, "'imperial' is not a built-in unit system"),
    ],
)
def test_lazy_reads_raise_unit_errors_from_the_call(
    tmp_path: Path, record: Any, units: Any, error: type[Exception], pattern: str
) -> None:
    path = unparseable(tmp_path)
    with pytest.raises(error, match=pattern):
        oxyz.iread(path, record=record, units=units)
    batch = oxyz.RecordBatch[record]
    with pytest.raises(error, match=pattern):
        oxyz.iread_batch(path, record=batch, units=units, frames_per_batch=1)


def test_class_default_is_overridden_by_the_read_and_the_schema(
    atomic_twin: Path,
) -> None:
    expected = oxyz.read(MAD, slice(0, 20), record=MadSample)
    by_read = oxyz.read(atomic_twin, record=MadSample, units="atomic")
    by_schema = oxyz.read(
        atomic_twin, record=MadSample, schema=SchemaSpec(units="atomic")
    )
    agreeing = oxyz.read(
        atomic_twin,
        record=MadSample,
        units="atomic",
        schema=SchemaSpec(units="atomic"),
    )
    for records in (by_read, by_schema, agreeing):
        for x, y in zip(expected, records, strict=True):
            qt.assert_allclose(x.forces, y.forces, rtol=1e-9)
            qt.assert_allclose(x.energy, y.energy, rtol=1e-9)


def test_field_unit_overrides_every_system() -> None:
    class Hartree(Sample, units="atomic"):
        energy: Meta[Energy[float, ASE]] = Meta(unit="hartree")

    plain = oxyz.read(MAD, 0)
    rule = _energy_rule(quantity="Energy", unit="hartree")
    for r in (
        oxyz.read(MAD, 0, record=Sample, units=ASE, schema=rule),
        oxyz.read(MAD, 0, record=MadSample, schema=rule),
        oxyz.read(MAD, 0, record=Hartree, units=ASE),
    ):
        raw = plain.metadata["energy"]
        assert r.energy.value == Energy[float, ASE](raw, u.hartree, display=False).value
        np.testing.assert_array_equal(r.forces.value, plain.columns["forces"])


def test_agreeing_sources_are_not_an_error() -> None:
    class Volts(Record):
        energy: Meta[Energy[float, ASE]] = Meta(unit="eV")

    class Tagged(Record):
        energy: Annotated[Meta[Energy[float, ASE]], Meta(), u.electron_volt]

    raw = oxyz.read(MAD, 0).metadata["energy"]
    rule = _energy_rule(quantity="Energy", unit="electron_volt")
    for r in (
        oxyz.read(MAD, 0, record=Volts, units="ase"),
        oxyz.read(MAD, 0, record=Volts, schema=rule),
        oxyz.read(MAD, 0, record=Tagged, schema=rule),
        oxyz.read(MAD, 0, record=Tagged, units="atomic", schema=rule),
    ):
        assert r.energy.value == raw


def test_units_without_a_record_raise() -> None:
    with pytest.raises(ValueError, match="record="):
        oxyz.read(MAD, 0, units="ase")  # ty: ignore[no-matching-overload]
    with pytest.raises(ValueError, match="record="):
        oxyz.iread(MAD, units="ase")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="record="):
        oxyz.read_batch(MAD, units="ase")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="record="):
        oxyz.iread_batch(MAD, frames_per_batch=2, units="ase")  # ty: ignore[invalid-argument-type]


def test_bindings_are_cached_per_units() -> None:
    ase = bind(Sample, units="ase")
    assert ase is bind(Sample, units="ase")
    assert ase is not bind(Sample, units="atomic")
    assert bind(Sample, units="atomic").cast_frame(
        oxyz.read(MAD, 0), owned=True
    ) != ase.cast_frame(oxyz.read(MAD, 0), owned=True)


def test_plain_fields_ignore_schema_and_read_units() -> None:
    class Plain(Record):
        energy: Meta[float] = Meta()

    spec = SchemaSpec(
        units="ase",
        metadata=(
            MetadataRule("energy", Kind.REAL, quantity="Energy", unit="hartree"),
        ),
    )
    raw = oxyz.read(MAD, 0).metadata["energy"]
    assert oxyz.read(MAD, 0, record=Plain, schema=spec).energy == raw
    assert oxyz.read(MAD, 0, record=Plain, units="atomic").energy == raw
    assert isinstance(oxyz.read(MAD, 0, record=Plain, units=ASE).energy, float)


def test_integer_values_are_promoted_then_wrapped() -> None:
    class C(Record):
        cell: Cell[Length[Array, ASE]] = Cell()

    class S(Record, strict=True):
        cell: Cell[Length[Array, ASE]] = Cell()

    mace = DATA / "mace_ref_energy_forces_stress.xyz"
    r = oxyz.read(mace, 0, record=C, units=ASE)
    assert r.cell.value.dtype == np.float64
    assert r.cell.value[0, 0] == 5.0
    converted = oxyz.read(mace, 0, record=C, units="atomic")
    assert converted.cell.value[0, 0] == pytest.approx(
        5.0 * u.bohr.scale / u.angstrom.scale
    )
    with pytest.raises(SchemaError) as e:
        oxyz.read(mace, 0, record=S, units=ASE)
    assert (e.value.frame_index, e.value.name) == (0, "Lattice")


def test_offset_units_take_the_constructor_path(tmp_path: Path) -> None:
    class T(Record):
        t: Meta[Temperature[float]] = Meta("T", unit="degC")

    path = tmp_path / "t.xyz"
    path.write_text("1\nProperties=species:S:1:pos:R:3 T=25.0\nH 0 0 0\n")
    r = oxyz.read(path, 0, record=T)
    assert r.t == Temperature[float](25.0, u.celsius)
    assert r.t.unit is u.celsius
    assert r.t.magnitude() == 25.0
    assert oxyz.read(path, 0, record=T) == r


def test_a_batch_row_equals_the_frame_read_in_an_offset_unit(tmp_path: Path) -> None:
    class T(Record):
        t: Meta[Temperature[float]] = Meta("T", unit="degC")

    path = tmp_path / "t.xyz"
    path.write_text("1\nProperties=species:S:1:pos:R:3 T=20.1\nH 0 0 0\n")
    row = oxyz.read_batch(path, record=oxyz.RecordBatch[T])[0]
    assert _both_ways(row, oxyz.read(path, 0, record=T)) == (True, True)


def test_an_offset_unit_column_is_read_only_unless_owned(tmp_path: Path) -> None:
    class T(Record):
        t: Column[Temperature[Array]] = Column(unit="degC")

    path = tmp_path / "t.xyz"
    path.write_text(
        "2\nProperties=species:S:1:pos:R:3:t:R:1\nH 0 0 0 25.0\nH 0 0 1 30.0\n"
    )
    f = oxyz.read(path, 0)
    view = bind(T).cast_frame(f, owned=False)
    assert isinstance(view, T)
    np.testing.assert_array_equal(view.t.magnitude(), [25.0, 30.0])
    assert not view.t.magnitude(u.kelvin).flags.writeable
    assert oxyz.read(path, 0, record=T).t.magnitude(u.kelvin).flags.writeable


class Ratio(Record):
    ratio: Column[Dimensionless[Array]] = Column(unit="delta_celsius/delta_kelvin")


def test_a_normalised_unit_column_is_copied_from_a_frame_and_a_batch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ratio.xyz"
    path.write_text(
        "2\nProperties=species:S:1:pos:R:3:ratio:R:1\nH 0 0 0 0.5\nH 0 0 1 2.0\n"
    )
    frame = oxyz.read(path, 0)
    batch = oxyz.read_batch(path)
    from_frame = Ratio.from_frame(frame)
    from_batch = oxyz.RecordBatch[Ratio].from_batch(batch)
    for source in (frame.columns["ratio"], batch.columns["ratio"]):
        assert isinstance(source, np.ndarray)
        source[0] = 9.0
    np.testing.assert_array_equal(from_frame.ratio.magnitude(), [0.5, 2.0])
    np.testing.assert_array_equal(from_batch["ratio"].magnitude(), [0.5, 2.0])
    assert not from_frame.ratio.magnitude(u.one).flags.writeable


class Partial(UnitSystem, name="partial"):
    length = u.angstrom
    energy = u.electron_volt
    time = u.femtosecond

    @classmethod
    def unit_for(cls, kind: Any) -> Any:
        if kind is Temperature:
            raise ValueError("partial has no temperature unit")
        return super().unit_for(kind)


class FileTemperature(Record):
    t: Meta[Temperature[float]] = Meta("T")


class PartialTemperature(Record):
    t: Meta[Temperature[float, Partial]] = Meta("T", unit="kelvin")


@pytest.mark.parametrize(
    ("record", "units"),
    [(FileTemperature, Partial), (PartialTemperature, None)],
    ids=["file-system", "field-system"],
)
def test_a_system_without_the_kinds_unit_is_a_schema_error(
    tmp_path: Path, record: Any, units: Any
) -> None:
    with pytest.raises(SchemaError, match=r"\.t: .*no temperature unit") as e:
        oxyz.read(unparseable(tmp_path), record=record, units=units)
    assert (e.value.name, e.value.frame_index) == ("T", None)
    assert isinstance(e.value.__cause__, ValueError)


def _same_named_members() -> Any:
    class Member(Record, units="ase"):
        energy: Meta[Energy[float]] = Meta()
        subset: Meta[str] = Meta()

    first = Member

    class Member(Record, units="atomic"):
        energy: Meta[Energy[float]] = Meta()
        cell: Cell[Array] = Cell()

    return first | Member


def test_same_named_members_with_different_defaults_raise(tmp_path: Path) -> None:
    with pytest.raises(SchemaError, match=r"Member \(ase\).*Member \(atomic\)") as e:
        oxyz.read(unparseable(tmp_path), record=_same_named_members())
    assert (e.value.name, e.value.frame_index) == ("energy", None)


def test_init_checks_kind_system_and_storage() -> None:
    forces = np.zeros((2, 3))

    def build(**changes: Any) -> Sample:
        values: dict[str, Any] = {
            "n_atoms": 2,
            "species": ["H", "H"],
            "positions": Length.from_value(np.zeros((2, 3)), ASE),
            "forces": Force.from_value(forces, ASE),
            "energy": Energy.from_value(-1.0, ASE),
            "cell": Length.from_value(np.zeros((3, 3)), ASE),
            "stress": None,
        }
        return Sample(**(values | changes))

    assert build().forces.value is forces
    with pytest.raises(TypeError, match=r"^Sample\.forces: expected Force, got Energy"):
        build(forces=Energy.from_value(forces, ASE))
    with pytest.raises(
        TypeError, match=r"^Sample\.forces: expected system ASE, got Atomic"
    ):
        build(forces=Force.from_value(forces, Atomic))
    with pytest.raises(
        TypeError, match=r"^Sample\.forces: expected system ASE, got NoSystem"
    ):
        build(forces=Force.from_magnitude(forces, u.eV_per_angstrom))
    with pytest.raises(TypeError, match=r"^Sample\.forces: expected dtype float64"):
        build(forces=Force.from_value(forces.astype(np.float32), ASE))
    with pytest.raises(ValueError, match=r"^Sample\.forces: expected shape \(n, 3\)"):
        build(forces=Force.from_value(np.zeros((2, 2)), ASE))
    with pytest.raises(
        TypeError, match=r"^Sample\.forces: expected Force, got ndarray"
    ):
        build(forces=forces)
    with pytest.raises(TypeError, match=r"^Sample\.energy: expected float"):
        build(energy=Energy.from_value(np.array([1.0]), ASE))
    loose = Loose(
        n_atoms=2,
        forces=Force.from_magnitude(forces, u.hartree_per_bohr),
        energy=Energy.from_magnitude(1.0, u.hartree),
    )
    assert loose.forces.unit is u.hartree_per_bohr
    with pytest.raises(TypeError, match=r"^Loose\.forces: expected system NoSystem"):
        Loose(
            n_atoms=2,
            forces=Force.from_value(forces, ASE),  # ty: ignore[invalid-argument-type]
            energy=loose.energy,
        )


def test_equality_of_quantity_records() -> None:
    a = oxyz.read(MAD, 0, record=Sample, units=ASE)
    assert a == oxyz.read(MAD, 0, record=Sample, units=ASE)
    nan = np.full((1, 3), np.nan)

    def loose(forces: Any, energy: Any) -> Loose:
        return Loose(n_atoms=1, forces=forces, energy=energy)

    e = Energy.from_magnitude(1.0, u.hartree)
    assert loose(Force.from_magnitude(nan, u.hartree_per_bohr), e) == loose(
        Force.from_magnitude(nan.copy(), u.hartree_per_bohr), e
    )
    f = Force.from_magnitude(np.ones((1, 3)), u.hartree_per_bohr)
    assert loose(f, e) != loose(f, Energy.from_magnitude(1.0, u.electron_volt))
    assert loose(f, e) != loose(f, Energy.from_magnitude(2.0, u.hartree))
    fields = fields_of(Sample)
    assert not fields["energy"].equal(
        Energy.from_value(1.0, ASE), Energy.from_value(1.0, Atomic)
    )
    assert not fields["energy"].equal(
        Energy.from_value(1.0, ASE), Energy.from_magnitude(1.0, u.electron_volt)
    )
    assert not fields["energy"].equal(
        Energy.from_value(1.0, ASE), Force.from_value(1.0, ASE)
    )


class AseEnergy(Record):
    energy: Meta[Energy[float, ASE]] = Meta()
    t: Meta[Temperature[float, ASE] | None] = Meta("T")


class PlainEnergy(Record):
    energy: Meta[Energy[float]] = Meta()
    t: Meta[Temperature[float] | None] = Meta("T")


DEGC, KELVIN = Temperature.unit_named("degC"), u.kelvin


def _both_ways(a: object, b: object) -> tuple[bool, bool]:
    return a == b, b == a


@pytest.mark.parametrize(
    ("cls", "energy", "temperature"),
    [
        (AseEnergy, Energy[float, ASE], Temperature[float, ASE]),
        (PlainEnergy, Energy[float], Temperature[float]),
    ],
)
def test_quantity_equality_across_display_units(
    cls: Any, energy: Any, temperature: Any
) -> None:
    def record(e: float, unit: Any, t: tuple[float, Any] | None = None) -> Any:
        t_value = None if t is None else temperature(*t)
        return cls(n_atoms=1, energy=energy(e, unit), t=t_value)

    one_ha = record(1.0, u.hartree)
    assert _both_ways(one_ha, record(27.211386245981, u.hartree)) == (False, False)
    assert _both_ways(one_ha, record(27.211386245981, u.electron_volt)) == (
        True,
        True,
    )
    hot = record(1.0, u.hartree, (300.0, DEGC))
    assert _both_ways(hot, record(1.0, u.hartree, (573.15, KELVIN))) == (True, True)
    assert _both_ways(hot, record(1.0, u.hartree, (300.0, KELVIN))) == (
        False,
        False,
    )


class Distance(Record):
    d: Meta[Length[float]] = Meta()


def test_same_unit_measurements_compare_unconverted() -> None:
    near, far = 1.6000000000000005, 1.6000000000000008
    assert near != far
    assert Length[float](near, u.nm).magnitude(u.angstrom) == Length[float](
        far, u.nm
    ).magnitude(u.angstrom)
    a = Distance(n_atoms=1, d=Length[float](near, u.nm))
    b = Distance(n_atoms=1, d=Length[float](far, u.nm))
    assert _both_ways(a, b) == (False, False)
    shown = [dataclasses.replace(r, d=r.d.to(u.angstrom)) for r in (a, b)]
    assert shown[0].d.unit is u.angstrom
    assert _both_ways(*shown) == (False, False)
    assert _both_ways(a, shown[0]) == (True, True)


def test_no_system_equality_is_symmetric_when_a_conversion_rounds() -> None:
    # Reading the eV side in Ha rounds differently from the reverse.
    ha = PlainEnergy(
        n_atoms=1, energy=Energy[float](87.01448475755365, u.hartree), t=None
    )
    ev = PlainEnergy(
        n_atoms=1, energy=Energy[float](2367.7847537328184, u.electron_volt), t=None
    )
    found = _both_ways(ha, ev)
    assert found[0] == found[1]


def test_batch_equality_compares_a_system_field_in_its_system(
    mad_batch: SampleBatch,
) -> None:
    two = mad_batch[0:2]

    def energies(magnitude: float, unit: Any) -> SampleBatch:
        energy = Energy[Array, ASE](np.full(2, magnitude), unit)
        return dataclasses.replace(two, energy=energy)

    one_ha = energies(1.0, u.hartree)
    assert _both_ways(one_ha, energies(27.211386245981, u.hartree)) == (False, False)
    assert _both_ways(one_ha, energies(27.211386245981, u.electron_volt)) == (
        True,
        True,
    )


def test_a_display_unit_prints_with_its_own_numbers() -> None:
    r = AseEnergy(n_atoms=1, energy=Energy[float, ASE](1.0, u.hartree), t=None)
    assert _part(repr(r), "energy") == "Energy(1.0 Ha, ASE)"
    assert fields_of(AseEnergy)["energy"].shown(r.energy) == (1.0, "Ha")
    html = r._repr_html_()
    energy = re.search(
        r"<tr><td>energy</td>(?:<td>[^<]*</td>){2}<td>([^<]*)</td>", html
    )
    assert energy is not None, html
    assert energy[1] == "1.0 Ha"


def _row(html: str, field: str) -> list[str]:
    found = re.search(rf"<tr><td>{field}</td>((?:<td>[^<]*</td>){{3}})</tr>", html)
    assert found is not None, html
    return re.findall(r"<td>([^<]*)</td>", found[1])


def _in_hartree(batch: SampleBatch) -> SampleBatch:
    energy = Energy[Array, ASE](np.ones(len(batch)), u.hartree)
    return dataclasses.replace(batch, energy=energy)


def test_a_batch_display_converts_only_the_rows_it_shows(
    monkeypatch: pytest.MonkeyPatch, mad_batch: SampleBatch
) -> None:
    batch = _in_hartree(mad_batch)
    converted: list[tuple[int, ...]] = []
    magnitude = Energy.magnitude

    def counted(self: Any, unit: Any = None) -> Any:
        converted.append(self.shape)
        return magnitude(self, unit)

    monkeypatch.setattr(Energy, "magnitude", counted)
    assert _part(repr(batch), "energy") == "Energy(float64[201] Ha, ASE)"
    assert converted == []
    row = _row(batch._repr_html_(), "energy")
    assert row == ["float64", "(201,)", "1.0, 1.0, 1.0, … Ha"]
    assert converted
    assert all(shape[0] < len(batch) for shape in converted)


def test_a_failing_conversion_still_renders_the_table(
    monkeypatch: pytest.MonkeyPatch, mad_batch: SampleBatch
) -> None:
    def refuse(self: Any, unit: Any = None) -> Any:
        raise RuntimeError

    record = oxyz.read(MAD, 150, record=Sample, units=ASE)
    batch = _in_hartree(mad_batch)
    monkeypatch.setattr(Energy, "magnitude", refuse)
    for html in (record._repr_html_(), batch._repr_html_()):
        assert _row(html, "energy")[2] == "Energy"
        assert "eV/Å" in _row(html, "forces")[2]


def test_quantity_records_survive_pickling() -> None:
    a = oxyz.read(MAD, 150, record=Sample, units=ASE)
    b = pickle.loads(pickle.dumps(a))
    assert b.forces.system is ASE
    assert b == a
    assert b.energy.magnitude(u.hartree) == a.energy.magnitude(u.hartree)
    np.testing.assert_array_equal(
        b.forces.magnitude(u.hartree_per_bohr), a.forces.magnitude(u.hartree_per_bohr)
    )


def test_optional_quantity_is_none_where_absent() -> None:
    recs = oxyz.read(MAD, record=MadSample)
    assert [r.stress is None for r in recs] == [
        "stress" not in f.metadata for f in oxyz.read(MAD)
    ]
    assert all(r.cell.value.shape == (3, 3) for r in recs)
    assert not recs[0].cell.value.any()


def test_batch_rows_are_the_frame_records() -> None:
    batch = oxyz.read_batch(MAD, record=oxyz.RecordBatch[MadSample])
    records = oxyz.read(MAD, record=MadSample)
    assert batch["energy"].system is ASE
    assert type(batch[0].energy.value) is float
    assert list(batch) == records


def test_from_frame_with_units_equals_the_read() -> None:
    assert Sample.from_frame(oxyz.read(MAD, 150), units=ASE) == oxyz.read(
        MAD, 150, record=Sample, units=ASE
    )
    assert MadSample.from_frame(oxyz.read(MAD, 150)) == oxyz.read(
        MAD, 150, record=MadSample
    )


def test_from_frame_values_are_read_only_views_or_copies(atomic_twin: Path) -> None:
    frame = oxyz.read(MAD, 0)
    r = MadSample.from_frame(frame)
    assert np.shares_memory(r.forces.value, frame.columns["forces"])
    assert not r.forces.value.flags.writeable
    twin = oxyz.read(atomic_twin, 0)
    converted = MadSample.from_frame(twin, units="atomic")
    assert converted == oxyz.read(atomic_twin, 0, record=MadSample, units="atomic")
    assert not np.shares_memory(converted.forces.value, twin.columns["forces"])
    assert not converted.forces.value.flags.writeable


OTHER_ANGSTROM = Length.define_unit("other_angstrom", reference=u.angstrom)


class OtherAngstrom(Record, units=ASE):
    positions: Column[Length[Array, ASE]] = Column("pos", width=3, unit=OTHER_ANGSTROM)


def test_an_equal_valued_unit_under_another_name_is_copied_from_a_frame() -> None:
    frame = oxyz.read(MAD, 0)
    source = frame.columns["pos"]
    assert isinstance(source, np.ndarray)
    r = OtherAngstrom.from_frame(frame)
    before = r.positions.value.copy()
    source[0, 0] += 1.0
    np.testing.assert_array_equal(r.positions.value, before)
    assert not r.positions.value.flags.writeable
    assert source.flags.writeable


def test_an_equal_valued_unit_under_another_name_is_copied_from_a_batch() -> None:
    batch = oxyz.read_batch(MAD, slice(0, 2))
    source = batch.columns["pos"]
    assert isinstance(source, np.ndarray)
    r = oxyz.RecordBatch[OtherAngstrom].from_batch(batch)
    before = r["positions"].value.copy()
    source[0, 0] += 1.0
    np.testing.assert_array_equal(r["positions"].value, before)
    assert not r["positions"].value.flags.writeable


@pytest.mark.parametrize("units", [ASE, "atomic"])
def test_from_frame_checks_the_dtype_in_any_file_unit(units: Any) -> None:
    frame = oxyz.read(MAD, 0)
    columns = dict(frame.columns)
    columns["pos"] = np.asarray(columns["pos"]).astype(np.float32)
    narrow = oxyz.Frame(frame.n_atoms, columns, frame.metadata)
    with pytest.raises(
        SchemaError, match=r"^MadSample: column 'pos': expected dtype float64"
    ) as e:
        MadSample.from_frame(narrow, units=units)
    assert (e.value.name, e.value.frame_index) == ("pos", None)


@pytest.mark.parametrize("units", [ASE, "atomic"])
def test_from_batch_checks_the_dtype_in_any_file_unit(units: Any) -> None:
    batch = oxyz.read_batch(MAD, slice(0, 2), schema=Sample.spec())
    columns = dict(batch.columns)
    columns["pos"] = np.asarray(columns["pos"]).astype(np.float32)
    narrow = dataclasses.replace(batch, columns=columns)
    with pytest.raises(SchemaError, match=r"column 'pos': expected dtype float64") as e:
        oxyz.RecordBatch[MadSample].from_batch(narrow, units=units)
    assert (e.value.name, e.value.frame_index) == ("pos", None)


def test_from_frame_without_units_raises_for_a_quantity_field() -> None:
    with pytest.raises(SchemaError, match=r"Sample\.positions: no unit") as e:
        Sample.from_frame(oxyz.read(MAD, 0))
    assert (e.value.name, e.value.frame_index) == ("pos", None)


def test_from_frame_needs_no_units_when_every_field_declares_its_unit() -> None:
    class Declared(Record):
        forces: Column[Force[Array, ASE]] = Column(width=3, unit="eV/Å")
        energy: Meta[Energy[float]] = Meta(unit=u.electron_volt)

    frame = oxyz.read(MAD, 0)
    r = Declared.from_frame(frame)
    assert r.forces.system is ASE
    np.testing.assert_array_equal(r.forces.value, frame.columns["forces"])
    assert r.energy.unit is u.electron_volt
    assert r.energy.magnitude() == frame.metadata["energy"]


def test_from_frame_resolution_errors_name_the_key() -> None:
    with pytest.raises(SchemaError, match=r"Typo\.energy: .*'hartre'") as e:
        Typo.from_frame(oxyz.read(MAD, 0))
    assert e.value.name == "energy"


def test_from_frame_still_checks_frames() -> None:
    frame = oxyz.read(MAD, 0)
    columns = dict(frame.columns)
    columns["forces"] = np.asarray(columns["forces"])[:, :2].copy()
    narrow = oxyz.Frame(frame.n_atoms, columns, frame.metadata)
    with pytest.raises(SchemaError, match=r"^MadSample: column 'forces'") as e:
        MadSample.from_frame(narrow)
    assert (e.value.name, e.value.frame_index) == ("forces", None)


@pytest.mark.parametrize("units", ["ASE", "imperial", u.hartree, NoSystem])
def test_from_frame_rejects_what_is_not_a_system(units: Any) -> None:
    error = ValueError if isinstance(units, str) else TypeError
    with pytest.raises(error, match="units"):
        Sample.from_frame(oxyz.read(MAD, 0), units=units)


def test_from_batch_with_units_equals_read_batch(atomic_twin: Path) -> None:
    # A plain batch has no presence, so every frame here has the optional stress.
    stressed = slice(148, 174)
    batch = oxyz.read_batch(MAD, stressed, schema=Sample.spec())
    expected = oxyz.read_batch(
        MAD, stressed, record=oxyz.RecordBatch[Sample], units=ASE
    )
    assert oxyz.RecordBatch[Sample].from_batch(batch, units=ASE) == expected
    assert oxyz.RecordBatch[MadSample].from_batch(batch) == oxyz.read_batch(
        MAD, stressed, record=oxyz.RecordBatch[MadSample]
    )
    converted = oxyz.RecordBatch[MadSample].from_batch(
        oxyz.read_batch(atomic_twin, schema=Sample.spec()), units="atomic"
    )
    read = oxyz.read_batch(
        atomic_twin, record=oxyz.RecordBatch[MadSample], units="atomic"
    )
    for name in ("positions", "forces", "energy", "cell"):
        qt.assert_allclose(converted[name], read[name], rtol=0)
    assert not converted["forces"].value.flags.writeable
    with pytest.raises(SchemaError, match=r"positions: no unit") as e:
        oxyz.RecordBatch[Sample].from_batch(batch)
    assert e.value.name == "pos"


def test_from_batch_chooses_each_cast_once(monkeypatch: pytest.MonkeyPatch) -> None:
    class Fresh(Record):
        forces: Column[Force[Array]] = Column(width=3)

    probes: list[object] = []
    from_magnitude = Force.from_magnitude

    def counted(raw: Any, unit: Any) -> Any:
        if isinstance(raw, np.ndarray) and raw.ndim == 0:
            probes.append(unit)
        return from_magnitude(raw, unit)

    monkeypatch.setattr(Force, "from_magnitude", counted)
    batch = oxyz.read_batch(MAD, slice(0, 4), schema=Sample.spec())
    oxyz.RecordBatch[Fresh].from_batch(batch, units="ase")
    chosen = len(probes)
    assert chosen
    oxyz.RecordBatch[Fresh].from_batch(batch, units="ase")
    assert len(probes) == chosen


def test_spec_writes_quantity_declared_units_and_the_class_default() -> None:
    spec = Sample.spec()
    forces = spec.rule_for("forces", "column")
    assert forces is not None
    assert (forces.quantity, forces.unit) == ("Force", None)
    species = spec.rule_for("species", "column")
    assert species is not None
    assert species.quantity is None
    assert spec.units is None
    assert MadSample.spec().units == "ase"
    assert oxyz.RecordBatch[MadSample].spec() == MadSample.spec()

    class H(Record):
        e: Meta[Energy[float, ASE]] = Meta("energy", unit=u.hartree)
        f: Column[Force[Array]] = Column("forces", width=3, unit="Ha/a0")

    energy = H.spec().rule_for("energy", "metadata")
    assert energy is not None
    assert (energy.quantity, energy.unit) == ("Energy", "hartree")
    written = H.spec().rule_for("forces", "column")
    assert written is not None
    assert written.unit == "Ha/a0"


def test_spec_units_name_and_class_agree_and_read_the_file() -> None:
    assert Sample.spec(units=ASE) == Sample.spec(units="ase")
    assert MadSample.spec(units="atomic").units == "atomic"
    assert oxyz.RecordBatch[Sample].spec(units=ASE) == Sample.spec(units="ase")
    shipped = SchemaSpec.from_yaml(Sample.spec(units=ASE).to_yaml())
    assert shipped == Sample.spec(units="ase")
    assert oxyz.read(MAD, record=Sample, schema=shipped) == oxyz.read(
        MAD, record=Sample, units=ASE
    )


def test_spec_rejects_a_custom_system() -> None:
    with pytest.raises(ValueError, match="'MySystem' is not built in"):
        Sample.spec(units=MySystem)

    class Mine(Sample, units=MySystem): ...

    with pytest.raises(ValueError, match="'MySystem' is not built in"):
        Mine.spec()
    assert Mine.spec(units="ase").units == "ase"
    with pytest.raises(ValueError, match="units"):
        Sample.spec(units="ASE")
    with pytest.raises(TypeError, match="units"):
        Sample.spec(units=NoSystem)  # ty: ignore[invalid-argument-type]


def test_spec_rejects_a_unit_its_name_does_not_give_back() -> None:
    class Custom(Record):
        e: Meta[Energy[float]] = Meta("energy", unit=Unit("hartree", "Energy", 2.0))

    with pytest.raises(ValueError, match=r"^Custom\.e: unit 'hartree'"):
        Custom.spec()

    class Unnamed(Record):
        e: Meta[Energy[float]] = Meta("energy", unit=Unit("mine", "Energy", 2.0))

    with pytest.raises(ValueError, match=r"^Unnamed\.e: .*'mine'"):
        Unnamed.spec()


class Fake(UnitSystem, name="ase"):
    length = u.angstrom
    energy = u.electron_volt
    time = u.femtosecond


def test_built_in_systems_are_recognised_without_quantype() -> None:
    from oxyz._record import check_units

    assert [check_units(system) for system in BUILTIN_SYSTEMS] == list(UNIT_SYSTEMS)
    assert check_units("atomic") == "atomic"
    assert check_units(MySystem) is None
    assert check_units(Fake) is None


def test_a_plain_records_spec_names_a_built_in_system_class() -> None:
    class Plain(Record):
        energy: Meta[float] = Meta()

    class Defaulted(Plain, units=ASE): ...

    assert Plain.spec(units=ASE) == Plain.spec(units="ase")
    assert Plain.spec(units=ASE).units == "ase"
    assert Defaulted.spec().units == "ase"
    for custom in (MySystem, Fake):
        with pytest.raises(ValueError, match=f"'{custom.__name__}' is not built in"):
            Plain.spec(units=custom)


@pytest.mark.parametrize("plain", [True, False], ids=["plain", "quantity"])
def test_read_units_must_agree_with_the_schemas_and_a_custom_system_never_does(
    tmp_path: Path, plain: bool
) -> None:
    class Plain(Record):
        energy: Meta[float] = Meta()

    target: type[Record] = Plain if plain else Sample
    with pytest.raises(
        SchemaError, match="units='ase' on the read and units: 'atomic'"
    ):
        oxyz.read(
            unparseable(tmp_path),
            record=target,
            schema=SchemaSpec(units="atomic"),
            units=ASE,
        )
    schema = SchemaSpec(units="ase")
    for custom in (MySystem, Fake):
        message = (
            f"units='{custom.__name__}' on the read and units: 'ase' in the "
            "schema disagree"
        )
        with pytest.raises(SchemaError, match=re.escape(message)):
            oxyz.read(unparseable(tmp_path), record=target, schema=schema, units=custom)
    assert oxyz.read(MAD, 0, record=target, schema=schema, units=ASE) == oxyz.read(
        MAD, 0, record=target, units="ase"
    )


class AseCrystal(Record, units=ASE):
    energy: Meta[Energy[float]] = Meta()
    cell: Cell[Array] = Cell()


class FakeCrystal(Record, units=Fake):
    energy: Meta[Energy[float]] = Meta()
    cell: Cell[Array] = Cell()


def test_a_name_and_its_class_are_one_union_default() -> None:
    assert oxyz.RecordBatch[AseMolecule | AseCrystal].spec().units == "ase"
    assert oxyz.RecordBatch[AseMolecule | FakeCrystal].spec().units is None
    fields = {name: ft for name, ft, _ in bind(AseMolecule | AseCrystal).fields}
    energy = fields["energy"]
    assert isinstance(energy, QuantityField)
    assert energy.unit is u.electron_volt
    with pytest.raises(SchemaError, match=r"AseMolecule \(ase\), FakeCrystal \(Fake\)"):
        bind(AseMolecule | FakeCrystal)


class SampleBatch(oxyz.RecordBatch[MadSample]):
    species: list[str]
    positions: Length[Array, ASE]
    forces: Force[Array, ASE]
    energy: Energy[Array, ASE]
    cell: Length[Array, ASE]
    stress: Pressure[Array, ASE]


@pytest.fixture(scope="module")
def mad_batch() -> SampleBatch:
    return oxyz.read_batch(MAD, record=SampleBatch)


def test_generic_and_declared_forms_agree(mad_batch: SampleBatch) -> None:
    g = oxyz.read_batch(MAD, record=oxyz.RecordBatch[MadSample])
    d = mad_batch
    for key in (
        MadSample.positions,
        MadSample.forces,
        MadSample.energy,
        MadSample.cell,
        MadSample.stress,
    ):
        assert key.name is not None
        qt.assert_allclose(g[key], d[key.name], rtol=0)
    assert g["species"] == d.species
    assert g.present("stress").tolist() == d.present("stress").tolist()


def test_batch_rows_equal_the_frame_read(mad_batch: SampleBatch) -> None:
    recs = oxyz.read(MAD, record=MadSample)
    assert len(mad_batch) == len(recs) == 201
    assert all(mad_batch[i] == recs[i] for i in range(201))


def test_scalar_becomes_an_array_quantity_and_unboxes_to_a_float(
    mad_batch: SampleBatch,
) -> None:
    d = mad_batch
    assert isinstance(d.energy, Energy)
    assert d.energy.shape == (201,)
    assert d.energy.system is ASE
    row = d[0].energy
    assert isinstance(row, Energy)
    assert row.shape == ()
    assert isinstance(row.value, float)


def test_optional_quantity_is_nan_filled_and_none_per_row(
    mad_batch: SampleBatch,
) -> None:
    d = mad_batch
    has = d.present(MadSample.stress)
    assert has.any()
    assert not has.all()
    assert d.stress.shape == (201, 3, 3)
    assert np.isnan(d.stress.value[~has]).all()
    assert not np.isnan(d.stress.value[has]).any()
    assert [d[i].stress is None for i in range(201)] == (~has).tolist()


def test_slices_are_views_and_gathers_keep_quantities(mad_batch: SampleBatch) -> None:
    d = mad_batch
    window = d[10:20]
    assert isinstance(window.forces, Force)
    assert np.shares_memory(window.forces.value, d.forces.value)
    has = d.present("stress")
    for picked in (d[has], d[::2], d[[3, 1]]):
        assert isinstance(picked.forces, Force)
        assert picked.forces.system is ASE
        assert isinstance(picked.energy, Energy)
        assert picked.energy.shape == (len(picked),)
        assert picked.present("stress").tolist() == has[picked.frame_indices].tolist()
        assert list(picked) == [d[int(i)] for i in picked.frame_indices]


def test_quantity_records_and_batches_pickle(mad_batch: SampleBatch) -> None:
    d = mad_batch
    back = pickle.loads(pickle.dumps(d))
    assert back == d
    np.testing.assert_array_equal(
        back.energy.magnitude(u.hartree), d.energy.magnitude(u.hartree)
    )
    row = pickle.loads(pickle.dumps(d[0]))
    assert row == d[0]
    assert row.energy.magnitude(u.hartree) == d[0].energy.magnitude(u.hartree)


def test_converted_batch(atomic_twin: Path, mad_batch: SampleBatch) -> None:
    b = oxyz.read_batch(atomic_twin, record=SampleBatch, units="atomic")
    assert type(b) is SampleBatch
    assert b.forces.system is ASE
    assert not np.shares_memory(b.forces.value, mad_batch.forces.value)
    qt.assert_allclose(b.forces, mad_batch[0:20].forces, rtol=1e-9)
    qt.assert_allclose(b.energy, mad_batch[0:20].energy, rtol=1e-9)


def _frame(comment: str) -> str:
    return (
        "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-1.5 "
        f"{comment}\nH 0.0 0.0 0.0 0.1 0.2 0.3\n"
    )


def test_warn_drops_and_empty_batches_keep_quantities(tmp_path: Path) -> None:
    path = tmp_path / "some_dropped.xyz"
    stress = 'stress="1 2 3 4 5 6 7 8 9"'
    path.write_text(_frame(stress) + _frame("stress=abc") + _frame(""))
    with pytest.warns(oxyz.SchemaWarning, match="stress"):
        b = oxyz.read_batch(path, record=SampleBatch, conformance="warn")
    assert b.frame_indices.tolist() == [0, 2]
    assert isinstance(b.forces, Force)
    assert b.forces.system is ASE
    assert b.present("stress").tolist() == [True, False]
    with pytest.warns(oxyz.SchemaWarning, match="stress"):
        assert list(b) == oxyz.read(path, record=MadSample, conformance="warn")

    dropped = tmp_path / "all_dropped.xyz"
    dropped.write_text(_frame("stress=abc") * 2)
    with pytest.warns(oxyz.SchemaWarning, match="stress"):
        empty = oxyz.read_batch(dropped, record=SampleBatch, conformance="warn")
    assert len(empty) == 0
    for name, kind, shape in (
        ("positions", Length, (0, 3)),
        ("forces", Force, (0, 3)),
        ("energy", Energy, (0,)),
        ("cell", Length, (0, 3, 3)),
        ("stress", Pressure, (0, 3, 3)),
    ):
        value = empty[name]
        assert isinstance(value, kind), name
        assert (value.shape, value.system) == (shape, ASE), name
    assert list(empty) == []


def test_batch_form_mismatch_names_the_field() -> None:
    with pytest.raises(TypeError, match="energy"):

        class Bad(oxyz.RecordBatch[MadSample]):
            species: list[str]
            positions: Length[Array, ASE]
            forces: Force[Array, ASE]
            energy: Energy[Array]
            cell: Length[Array, ASE]
            stress: Pressure[Array, ASE]


class QBase(Record):
    species: Column[list[str]] = Column()
    positions: Column[Length[Array, ASE]] = Column("pos", width=3)
    forces: Column[Force[Array, ASE]] = Column(width=3)
    energy: Meta[Energy[float, ASE]] = Meta()


class QMolecule(QBase): ...


class QCrystal(QBase):
    cell: Cell[Length[Array, ASE]] = Cell()
    stress: Matrix3[Pressure[Array, ASE] | None] = Matrix3()


class QAseMolecule(QBase, units=ASE): ...


class QAtomicCrystal(QBase, units="atomic"):
    cell: Cell[Length[Array, ASE]] = Cell()
    stress: Matrix3[Pressure[Array, ASE] | None] = Matrix3()


def test_union_members_with_quantity_fields() -> None:
    union = QMolecule | QCrystal
    recs = oxyz.read(MAD, record=union, units=ASE)
    kinds = {type(r) for r in recs}
    assert kinds == {QMolecule, QCrystal}
    b = oxyz.read_batch(MAD, record=oxyz.RecordBatch[union], units=ASE)
    assert list(b) == recs
    assert isinstance(b["forces"], Force)
    assert b["cell"].system is ASE
    crystals = b[b.where(QCrystal)]
    assert all(type(r) is QCrystal for r in crystals)
    for name, kind in (("forces", Force), ("energy", Energy), ("cell", Length)):
        assert isinstance(crystals[name], kind), name
        assert crystals[name].system is ASE, name
    assert not np.isnan(crystals["cell"].value).any()
    assert np.isnan(b[b.where(QMolecule)]["cell"].value).all()


def test_union_members_with_different_class_defaults(tmp_path: Path) -> None:
    union = QAseMolecule | QAtomicCrystal
    for read in (oxyz.read, oxyz.read_batch):
        target: Any = union if read is oxyz.read else oxyz.RecordBatch[union]
        with pytest.raises(
            SchemaError, match=r"QAseMolecule \(ase\), QAtomicCrystal \(atomic\)"
        ) as e:
            read(unparseable(tmp_path), record=target)
        assert e.value.frame_index is None
    named = oxyz.read_batch(MAD, record=oxyz.RecordBatch[union], units=ASE)
    plain = oxyz.read_batch(
        MAD, record=oxyz.RecordBatch[QMolecule | QCrystal], units=ASE
    )
    assert named.tags.tolist() == plain.tags.tolist()
    for name in ("positions", "forces", "energy", "cell", "stress"):
        qt.assert_allclose(named[name], plain[name], rtol=0)


def test_union_members_disagreeing_on_a_declared_unit_are_rejected() -> None:
    class InHartree(Record):
        energy: Meta[Energy[float]] = Meta(unit="hartree")

    class InEv(Record):
        energy: Meta[Energy[float]] = Meta(unit=u.electron_volt)
        cell: Cell[Array] = Cell()

    with pytest.raises(TypeError, match=r"energy.*in hartree.*in eV"):
        oxyz.read(MAD, record=InHartree | InEv)


class Labelled(Record, units="ase"):
    energy: Meta[Energy[float]] = Meta()


class Unlabelled(Record):
    label: Meta[str] = Meta(fill="")


class SharedNoDefault(Record):
    energy: Meta[Energy[float]] = Meta()
    label: Meta[str] = Meta()


class SharedAtomic(Record, units="atomic"):
    energy: Meta[Energy[float]] = Meta()
    label: Meta[str] = Meta()


def _labelled_and_not(tmp_path: Path) -> Path:
    path = tmp_path / "mixed.xyz"
    path.write_text(
        "".join(
            f"1\n{info} Properties=species:S:1:pos:R:3\nH 0 0 0\n"
            for info in ("energy=-1.5", "label=x", "energy=2.0")
        )
    )
    return path


def test_only_members_declaring_a_quantity_field_give_its_class_default(
    tmp_path: Path,
) -> None:
    path = _labelled_and_not(tmp_path)
    union = Labelled | Unlabelled
    records = oxyz.read(path, record=union)
    assert records == [
        oxyz.read(path, 0, record=Labelled),
        oxyz.read(path, 1, record=Unlabelled),
        oxyz.read(path, 2, record=Labelled),
    ]
    assert list(oxyz.read_batch(path, record=oxyz.RecordBatch[union])) == records
    assert oxyz.RecordBatch[union].spec().units == "ase"


@pytest.mark.parametrize(
    ("other", "pattern"),
    [
        (SharedNoDefault, r"Labelled \(ase\), SharedNoDefault \(none\)"),
        (SharedAtomic, r"Labelled \(ase\), SharedAtomic \(atomic\)"),
    ],
)
def test_members_sharing_a_quantity_field_must_share_a_class_default(
    tmp_path: Path, other: Any, pattern: str
) -> None:
    path = _labelled_and_not(tmp_path)
    with pytest.raises(SchemaError, match=pattern) as e:
        oxyz.read(path, record=Labelled | other)
    assert (e.value.name, e.value.frame_index) == ("energy", None)
    assert oxyz.RecordBatch[Labelled | other].spec().units is None
    bind(Labelled | other, units="ase")


class AseNoEnergy(Record, units="ase"):
    label: Meta[str] = Meta(fill="")


class BareEnergy(Record):
    energy: Meta[Energy[float]] = Meta()


def test_a_class_default_is_not_lent_to_a_member_without_one(tmp_path: Path) -> None:
    union = AseNoEnergy | BareEnergy
    path = unparseable(tmp_path)
    pattern = r"^energy \(in AseNoEnergy \| BareEnergy\): no unit declared"
    with pytest.raises(SchemaError, match=pattern):
        oxyz.read(path, record=union)
    with pytest.raises(SchemaError, match=pattern):
        oxyz.read_batch(path, record=oxyz.RecordBatch[union])
    assert oxyz.RecordBatch[union].spec().units is None


def test_a_failing_conversion_still_renders_the_repr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(self: Any, unit: Any = None) -> Any:
        raise RuntimeError

    record = oxyz.read(MAD, 150, record=Sample, units=ASE)
    monkeypatch.setattr(Energy, "magnitude", refuse)
    text = repr(record)
    assert ", energy=Energy, " in text
    assert _part(text, "forces") == f"Force(float64[{record.n_atoms}, 3] eV/Å, ASE)"


@pytest.fixture(scope="module")
def app_units() -> Any:
    """quantype's catalogue and a dimensionless `Score`, generated as a package."""
    from quantype.catalogue import QuantitySpec, UnitSpec, builtin_catalogue
    from quantype.codegen import render

    catalogue = builtin_catalogue().extend(
        quantities={"Score": QuantitySpec((0, 0, 0, 0, 0, 0, 0, 0), "point")},
        units={"point": UnitSpec("Score", symbol="pt")},
    )
    with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryDirectory() as root:
        for name, source in render(catalogue, package="appunits").items():
            path = Path(root) / "appunits" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
        patch.syspath_prepend(root)
        yield importlib.import_module("appunits")
        for module in [m for m in sys.modules if m.partition(".")[0] == "appunits"]:
            del sys.modules[module]


def record(name: str, annotation: object, spec: Any, **kwargs: Any) -> type[Any]:
    return type(
        name,
        (Record,),
        {"__annotations__": {"energy": annotation}, "energy": spec},
        **kwargs,
    )


def test_an_application_catalogues_quantity_is_a_quantity_field(app_units: Any) -> None:
    by_system = record(
        "BySystem", Meta[app_units.Energy[float, ASE]], Meta(), units=ASE
    )
    by_unit = record(
        "ByUnit", Meta[app_units.Energy[float]], Meta(unit=app_units.u.hartree)
    )
    plain = oxyz.read(MAD, 150).metadata["energy"]
    energy = oxyz.read(MAD, 150, record=by_system).energy
    assert type(energy) is app_units.Energy
    assert energy.value == plain
    assert oxyz.read(MAD, 150, record=by_unit).energy.magnitude() == plain


@pytest.mark.parametrize("app_kind", [True, False], ids=["app-kind", "builtin-kind"])
def test_a_unit_from_another_catalogue_is_a_schema_error_before_reading(
    tmp_path: Path, app_units: Any, app_kind: bool
) -> None:
    kind: Any = app_units.Energy if app_kind else Energy
    unit = u.hartree if app_kind else app_units.u.hartree
    mixed = record("Mixed", Meta[kind[float]], Meta(unit=unit))
    with pytest.raises(SchemaError, match=r"Mixed\.energy: .*another catalogue") as e:
        oxyz.read(unparseable(tmp_path), record=mixed)
    assert (e.value.name, e.value.frame_index) == ("energy", None)


def batch_of(cls: Any) -> Any:
    return oxyz.RecordBatch[cls]


def scored(app_units: Any) -> type[Any]:
    return type(
        "Scored",
        (Record,),
        {
            "__annotations__": {"score": Meta[app_units.Score[float]]},
            "score": Meta(unit="nm/Å"),
        },
    )


def test_a_normalised_unit_of_an_application_kind_reads_as_a_batch(
    tmp_path: Path, app_units: Any
) -> None:
    path = tmp_path / "score.xyz"
    path.write_text("1\nProperties=species:S:1:pos:R:3 score=2.0\nH 0 0 0\n")
    cls = scored(app_units)
    batch = oxyz.read_batch(path, record=batch_of(cls))
    assert batch[0] == oxyz.read(path, 0, record=cls)
    point = app_units.Score.unit_named("point")
    assert batch["score"].magnitude(point).tolist() == [20.0]


def test_a_batch_cast_that_cannot_be_chosen_fails_before_reading(
    tmp_path: Path, app_units: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_record_quantype, "_canonical", lambda *_: None)
    cls = scored(app_units)
    with pytest.raises(SchemaError, match=r"Scored\.score: ") as e:
        oxyz.read_batch(unparseable(tmp_path), record=batch_of(cls))
    assert (e.value.name, e.value.frame_index) == ("score", None)


HUGE = Length.define_unit("huge", reference=u.angstrom, scale=1e308)


@pytest.mark.parametrize(
    ("annotation", "spec"),
    [
        (Column[Length[Array, Atomic]], Column("pos", width=3, unit=HUGE)),
        (Meta[Length[float, Atomic]], Meta("size", unit=HUGE)),
    ],
    ids=["column", "metadata"],
)
def test_a_conversion_factor_beyond_float64_fails_before_reading(
    tmp_path: Path, annotation: object, spec: Any
) -> None:
    huge = record("Huge", annotation, spec)
    with pytest.raises(SchemaError, match=r"^Huge\.energy: .*precision") as e:
        oxyz.iread(unparseable(tmp_path), record=huge)
    assert (e.value.name, e.value.frame_index) == (spec.key, None)

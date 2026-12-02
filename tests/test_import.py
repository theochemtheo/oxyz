from __future__ import annotations

import importlib.util
import inspect
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import oxyz


def test_public_api_imports() -> None:
    assert oxyz.Frame is not None
    assert oxyz.read is not None
    assert oxyz.iread is not None


def test_mode_and_writable_are_exported() -> None:
    assert oxyz.Mode is not None
    assert oxyz.Writable is not None
    assert "Mode" in oxyz.__all__
    assert "Writable" in oxyz.__all__


def test_absent_is_exported_as_the_rules_type() -> None:
    from oxyz._schema_spec import Absent

    assert oxyz.Absent is Absent
    assert "Absent" in oxyz.__all__


# Readers share one keyword tail for the threads, schema and IO options.
CANONICAL_TAIL = [
    "threads",
    "schema",
    "conformance",
    "mode",
    "compression",
    "member",
    "storage_options",
]


def _reader(name: str):
    import importlib

    module_name, _, attr = name.rpartition(".")
    module = importlib.import_module(f"oxyz{'.' + module_name if module_name else ''}")
    return getattr(module, attr)


@pytest.mark.parametrize(
    "name",
    [
        "read",
        "read_batch",
        "iread_batch",
        "ase.read",
        "metatomic.read",
        "torch_sim.read",
    ],
)
def test_reader_keyword_tail_is_canonical(name: str) -> None:
    pytest.importorskip("ase") if name.startswith("ase") else None
    pytest.importorskip("metatomic.torch") if name.startswith("metatomic") else None
    pytest.importorskip("torch_sim") if name.startswith("torch_sim") else None
    params = list(inspect.signature(_reader(name)).parameters)
    tail = params[params.index("threads") :]
    expected = list(CANONICAL_TAIL)
    if "." not in name:
        # Only the core readers take record=, which units= qualifies.
        expected.insert(expected.index("schema") + 1, "units")
    assert tail == expected, name


def test_schema_public_api_exported():
    import oxyz

    for name in (
        "Conformance",
        "SchemaSpec",
        "ColumnRule",
        "MetadataRule",
        "FrameRule",
        "SchemaError",
        "SchemaWarning",
        "Violation",
    ):
        assert hasattr(oxyz, name), name
    assert name in oxyz.__all__ if (name := "SchemaSpec") else True


def test_a_read_without_record_loads_no_record_machinery() -> None:
    path = Path(__file__).parent / "data" / "mace_ref_energy_forces_stress.xyz"
    code = f"""
import sys
import oxyz
spec = oxyz.SchemaSpec(
    metadata=(oxyz.MetadataRule("REF_energy", oxyz.Kind.REAL),), mode="project"
)
oxyz.read({str(path)!r}, schema=spec)
list(oxyz.iread({str(path)!r}, schema=spec))
oxyz.read({str(path)!r}, schema=spec, mode="validate")
oxyz.read_batch({str(path)!r}, schema=spec)
oxyz.read_batch({str(path)!r}, schema=spec, mode="validate")
for threads in (1, None):
    for mode in ("project", "validate"):
        list(oxyz.iread_batch(
            {str(path)!r}, schema=spec, mode=mode, frames_per_batch=1, threads=threads
        ))
print([m for m in ("oxyz._record_bind", "oxyz._record_fields") if m in sys.modules])
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_record_reads_do_not_import_typing_extensions() -> None:
    path = Path(__file__).parent / "data" / "mad_r2scan_sample.extxyz"
    code = f"""
import sys
sys.modules["typing_extensions"] = None
import numpy as np
import numpy.typing as npt
import oxyz
from oxyz import Cell, Column, Meta, Record, RecordBatch

class Molecule(Record):
    positions: Column[npt.NDArray[np.float64]] = Column("pos", width=3)
    energy: Meta[float] = Meta()

class Crystal(Record):
    positions: Column[npt.NDArray[np.float64]] = Column("pos", width=3)
    energy: Meta[float] = Meta()
    cell: Cell[npt.NDArray[np.float64]] = Cell()

records = oxyz.read({str(path)!r}, record=Molecule | Crystal)
print(sorted({{type(r).__name__ for r in records}}))
batch = oxyz.read_batch({str(path)!r}, record=RecordBatch[Molecule | Crystal])
print(sorted({{type(r).__name__ for r in batch}}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == ["['Crystal', 'Molecule']"] * 2


lazy_imports = pytest.mark.skipif(
    sys.version_info < (3, 15), reason="lazy imports arrived in Python 3.15"
)


def _loaded_after(code: str, candidates: tuple[str, ...]) -> list[str]:
    script = (
        f"{code}\nimport sys\nprint(*(m for m in {candidates!r} if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-X", "lazy_imports=normal", "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()


@lazy_imports
def test_importing_oxyz_loads_no_submodule_or_numpy() -> None:
    submodules = tuple(m.name for m in pkgutil.iter_modules(oxyz.__path__, "oxyz."))
    assert _loaded_after("import oxyz", ("numpy", *submodules)) == []


@lazy_imports
def test_read_and_write_load_no_schema_file_parser_or_html(tmp_path: Path) -> None:
    path = Path(__file__).parent / "data" / "mace_ref_energy_forces_stress.xyz"
    code = f"""
import oxyz
frames = oxyz.read({str(path)!r})
oxyz.read_batch({str(path)!r})
oxyz.write({str(tmp_path / "out.xyz")!r}, frames)
"""
    assert _loaded_after(code, ("yaml", "tomllib", "json", "html")) == []


@lazy_imports
def test_star_import_binds_the_same_objects_as_attribute_access() -> None:
    code = """
import oxyz
from oxyz import *
from oxyz._rust import ParseError
assert oxyz.ParseError is ParseError
assert all(getattr(oxyz, name) is globals()[name] for name in oxyz.__all__)
"""
    assert _loaded_after(code, ("oxyz._rust",)) == ["oxyz._rust"]


@lazy_imports
def test_cli_help_loads_no_numpy() -> None:
    code = """
import contextlib
from oxyz._cli import main
with contextlib.suppress(SystemExit), contextlib.redirect_stdout(None):
    main(["scan", "--help"])
"""
    assert _loaded_after(code, ("numpy", "oxyz._scan")) == []


@lazy_imports
@pytest.mark.parametrize(
    ("module", "dependencies"),
    [
        ("oxyz.ase", ("ase",)),
        ("oxyz.metatomic", ("torch", "metatomic.torch")),
        ("oxyz.torch_sim", ("torch", "torch_sim")),
    ],
)
def test_importing_a_target_defers_its_dependencies(
    module: str, dependencies: tuple[str, ...]
) -> None:
    try:
        missing = any(importlib.util.find_spec(name) is None for name in dependencies)
    except ModuleNotFoundError:
        missing = True
    if missing:
        pytest.skip(f"{module} needs {dependencies}")
    assert _loaded_after(f"import {module}", dependencies) == []

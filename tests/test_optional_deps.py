"""The optional targets' import guards, and the CI tier canary.

Imports are blocked in-process, so coverage sees the guards and the tests
pass whether or not the dependency is installed.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from oxyz._optional import require

if TYPE_CHECKING:
    from collections.abc import Generator
    from importlib.machinery import ModuleSpec
    from types import ModuleType

MAD = Path(__file__).parent / "data" / "mad_r2scan_sample.extxyz"

# (module, top-level names its guard imports, the extra its message must name)
TARGETS = [
    ("oxyz.ase", ("ase",), "oxyz[ase]"),
    ("oxyz.metatomic", ("torch", "metatomic"), "oxyz[metatomic]"),
    ("oxyz.torch_sim", ("torch", "torch_sim"), "oxyz[torch-sim]"),
]


class _Blocker:
    """A meta-path finder that makes the named roots unimportable.

    It raises: returning `None` would fall through to the real finder.
    """

    def __init__(self, roots: tuple[str, ...]) -> None:
        self._roots = set(roots)

    def find_spec(
        self, fullname: str, path: object = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if fullname.partition(".")[0] in self._roots:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


@contextlib.contextmanager
def _hidden(target: str, roots: tuple[str, ...]) -> Generator[None]:
    """Make `roots` unimportable and force `target` to re-run its guard."""

    def touched() -> list[str]:
        return [
            name
            for name in sys.modules
            if name == target or name.partition(".")[0] in roots
        ]

    saved_meta = list(sys.meta_path)
    # A cached module never re-executes its guard.
    saved_modules = {name: sys.modules[name] for name in touched()}
    for name in saved_modules:
        del sys.modules[name]
    sys.meta_path.insert(0, _Blocker(roots))
    try:
        yield
    finally:
        sys.meta_path[:] = saved_meta
        # Restore only these: un-importing `oxyz._rust` would break it, as a PyO3
        # abi3 extension cannot be initialised twice.
        for name in touched():
            del sys.modules[name]
        sys.modules.update(saved_modules)


@pytest.mark.parametrize(
    ("module", "roots", "extra"), TARGETS, ids=[target[0] for target in TARGETS]
)
def test_missing_dependency_raises_with_the_install_hint(
    module: str, roots: tuple[str, ...], extra: str
) -> None:
    with _hidden(module, roots), pytest.raises(ImportError) as excinfo:
        importlib.import_module(module)

    error = excinfo.value
    # A ModuleNotFoundError would mean the guard never ran.
    assert type(error) is ImportError
    assert module in str(error)
    assert extra in str(error)
    assert error.name is not None
    assert error.name.partition(".")[0] in roots


@pytest.mark.parametrize("missing", ["oxyz_absent", "oxyz_absent.sub"])
def test_require_names_a_module_that_is_not_installed(missing: str) -> None:
    with pytest.raises(ImportError, match="install it") as excinfo:
        require(("numpy", missing), "install it")
    assert excinfo.value.name == missing


def test_require_finds_without_importing() -> None:
    saved = sys.modules.pop("tomllib", None)
    try:
        require(("tomllib",), "unused")
        assert "tomllib" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["tomllib"] = saved


@pytest.mark.parametrize(
    ("module", "roots"),
    [(module, roots) for module, roots, _ in TARGETS],
    ids=[target[0] for target in TARGETS],
)
def test_hiding_a_dependency_leaves_no_trace(
    module: str, roots: tuple[str, ...]
) -> None:
    """The blocker must not leak: a later import behaves as it did before."""
    before = importlib.util.find_spec(roots[0]) is not None

    with _hidden(module, roots), contextlib.suppress(ImportError):
        importlib.import_module(module)

    assert (importlib.util.find_spec(roots[0]) is not None) is before
    assert not any(isinstance(finder, _Blocker) for finder in sys.meta_path)


# The optional packages each CI tier provides, keyed by `OXYZ_TEST_TIER`.
TIERS = {
    "base": set(),
    "ase": {"ase"},
    "s3": {"boto3", "moto", "obstore"},
    "quantype": {"quantype"},
    "full": {
        "ase",
        "boto3",
        "metatomic",
        "moto",
        "obstore",
        "quantype",
        "torch",
        "torch_sim",
    },
    "py315": {"ase", "boto3", "metatomic", "moto", "obstore", "quantype", "torch"},
    "py315t": {"ase", "metatomic", "quantype", "torch"},
}
_OPTIONAL = sorted(set().union(*TIERS.values()))


def test_tier_environment_is_the_one_ci_declared() -> None:
    tier = os.environ.get("OXYZ_TEST_TIER")
    if tier is None:
        pytest.skip("OXYZ_TEST_TIER unset; not a tiered run")

    assert tier in TIERS, f"unknown tier {tier!r}; expected one of {sorted(TIERS)}"
    present = {name for name in _OPTIONAL if importlib.util.find_spec(name) is not None}
    assert present == TIERS[tier], (
        f"tier {tier!r} resolved to an unexpected environment.\n"
        f"  missing: {sorted(TIERS[tier] - present)}\n"
        f"  unexpected: {sorted(present - TIERS[tier])}\n"
        "Either the install step drifted from the tier table in this file, or a "
        "dependency group changed what it pulls in."
    )


def test_a_schema_with_units_loads_and_reads_without_quantype() -> None:
    import oxyz
    from oxyz._schema_spec import SchemaSpec

    with _hidden("oxyz._record_quantype", ("quantype",)):
        spec = SchemaSpec.from_yaml(
            "units: ase\nmetadata:\n  energy: {kind: R, quantity: Energy}\n"
        )
        energy = oxyz.read(MAD, 0, schema=spec).metadata["energy"]
        assert isinstance(energy, float)
        assert energy < 0


def test_plain_records_do_not_import_quantype() -> None:
    code = (
        "import sys, oxyz\n"
        "from oxyz import Meta, Record, RecordBatch\n"
        "class R(Record, units='ase'):\n    energy: Meta[float] = Meta()\n"
        "s = oxyz.SchemaSpec(units='ase')\n"
        "oxyz.read(sys.argv[1], record=R, schema=s, units='ase')\n"
        "oxyz.read_batch(sys.argv[1], record=RecordBatch[R], schema=s)\n"
        "R.from_frame(oxyz.read(sys.argv[1], 0), units='ase'); R.spec(units='ase')\n"
        "try:\n    oxyz.read(sys.argv[1], record=R, schema=s, units='atomic')\n"
        "except oxyz.SchemaError:\n    pass\n"
        "else:\n    raise AssertionError('disagreeing units were accepted')\n"
        "assert 'quantype' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code, str(MAD)], check=True)

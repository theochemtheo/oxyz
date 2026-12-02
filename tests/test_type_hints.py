"""Public annotations resolve at run time, as `typing.get_type_hints` reads them."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import subprocess
import sys
import typing
from typing import TYPE_CHECKING, Any, TypeAliasType

import pytest

import oxyz

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# The dependencies each converter's import guard requires.
CONVERTERS = {
    "oxyz.ase": ("ase",),
    "oxyz.metatomic": ("torch", "metatomic.torch"),
    "oxyz.torch_sim": ("torch", "torch_sim"),
}


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _public(name: str) -> bool:
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def _function(member: object) -> object:
    if isinstance(member, (classmethod, staticmethod)):
        return member.__func__
    if isinstance(member, property):
        return member.fget
    return member


def _annotated(owner: str, obj: object) -> Iterator[tuple[str, object]]:
    """Yield `obj` and, for a class, each public method it has from oxyz."""
    if inspect.isfunction(obj):
        yield owner, obj
        return
    if not isinstance(obj, type):
        return
    yield owner, obj
    seen: set[str] = set()
    for base in obj.__mro__:
        if not base.__module__.startswith("oxyz"):
            continue
        for name, member in vars(base).items():
            found = _function(member)
            if name in seen or not _public(name) or not inspect.isfunction(found):
                continue
            seen.add(name)
            yield f"{owner}.{name}", found


def _surface(module: Any, names: object) -> list[tuple[str, object]]:
    return [
        entry
        for name in sorted(typing.cast("list[str]", names))
        for entry in _annotated(f"{module.__name__}.{name}", getattr(module, name))
    ]


def _expand(hint: object, seen: set[int]) -> None:
    """Evaluate every type alias inside `hint`, as a reader of the hint would."""
    if id(hint) in seen:
        return
    seen.add(id(hint))
    if isinstance(hint, TypeAliasType):
        try:
            value = hint.__value__
        except ModuleNotFoundError as error:
            if _installed(error.name or ""):
                raise
            return
        _expand(value, seen)
        return
    for arg in typing.get_args(hint):
        _expand(arg, seen)


def _resolves(obj: object) -> None:
    seen: set[int] = set()
    for hint in typing.get_type_hints(obj).values():
        _expand(hint, seen)


CORE = _surface(oxyz, oxyz.__all__)


@pytest.mark.parametrize(("name", "obj"), CORE, ids=[name for name, _ in CORE])
def test_public_annotations_resolve(name: str, obj: object) -> None:
    _resolves(obj)


def _alias_value(hint: object) -> object:
    while isinstance(hint, TypeAliasType):
        hint = hint.__value__
    return hint


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        (lambda: typing.get_type_hints(oxyz.Schema.to_spec)["return"], oxyz.SchemaSpec),
        (lambda: typing.get_type_hints(oxyz.Record.from_frame)["frame"], oxyz.Frame),
    ],
    ids=["Schema.to_spec", "Record.from_frame"],
)
def test_an_alias_names_the_class_it_stands_for(
    hint: Callable[[], object], expected: type
) -> None:
    assert _alias_value(hint()) is expected


@pytest.mark.parametrize("module_name", sorted(CONVERTERS))
def test_converter_annotations_resolve(module_name: str) -> None:
    missing = [d for d in CONVERTERS[module_name] if not _installed(d)]
    if missing:
        pytest.skip(f"requires {', '.join(missing)}")
    module = importlib.import_module(module_name)
    for _, obj in _surface(module, module.__all__):
        _resolves(obj)


def test_resolving_annotations_imports_no_optional_dependency() -> None:
    script = """
import importlib.util, sys, typing
spec = importlib.util.spec_from_file_location("hints", sys.argv[1])
hints = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hints)
for _, obj in hints.CORE:
    typing.get_type_hints(obj)
print(sorted(m for m in ("ase", "quantype", "torch") if m in sys.modules))
"""
    done = subprocess.run(
        [sys.executable, "-c", script, __file__],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"

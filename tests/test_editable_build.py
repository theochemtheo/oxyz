import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_root_conftest", Path(__file__).resolve().parents[1] / "conftest.py"
)
assert _spec is not None
assert _spec.loader is not None
_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_conftest)

GIL_315 = [".cpython-315-darwin.so", ".abi3-darwin.so", ".abi3.so", ".abi3t.so", ".so"]
GIL_312 = [".cpython-312-darwin.so", ".abi3.so", ".so"]


def _build(directory: Path, suffix: str, mtime: int) -> Path:
    path = directory / f"_rust{suffix}"
    path.touch()
    os.utime(path, (mtime, mtime))
    return path


def test_a_newer_build_this_interpreter_imports_later_is_reported(
    tmp_path: Path,
) -> None:
    loaded = _build(tmp_path, ".abi3.so", 100)
    newer = _build(tmp_path, ".abi3t.so", 200)

    assert _conftest.shadowed_build(tmp_path, GIL_315) == (loaded, newer)


def test_the_newest_build_loading_is_not_reported(tmp_path: Path) -> None:
    _build(tmp_path, ".abi3.so", 200)
    _build(tmp_path, ".abi3t.so", 100)

    assert _conftest.shadowed_build(tmp_path, GIL_315) is None


def test_a_build_this_interpreter_cannot_import_is_ignored(tmp_path: Path) -> None:
    _build(tmp_path, ".abi3.so", 100)
    _build(tmp_path, ".cpython-314t-darwin.so", 300)

    assert _conftest.shadowed_build(tmp_path, GIL_312) is None


def test_a_package_without_a_build_is_not_reported(tmp_path: Path) -> None:
    assert _conftest.shadowed_build(tmp_path, GIL_315) is None

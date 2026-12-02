"""Collect public documentation examples and refuse a stale editable build."""

from __future__ import annotations

import importlib.util
import os
import re
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE
from functools import cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from sybil.typing import Evaluator

_ROOT = Path(__file__).absolute().parent
_FLAGS = NORMALIZE_WHITESPACE | ELLIPSIS


@pytest.fixture(scope="module")
def _doc_workdir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    previous = Path.cwd()
    workdir = tmp_path_factory.mktemp("doc-example")
    try:
        os.chdir(workdir)
        yield workdir
    finally:
        os.chdir(previous)


def _source_setup(namespace: dict[str, object]) -> None:
    namespace["DATA"] = _ROOT / "examples" / "data"


@cache
def _document_collectors() -> tuple[
    Callable[[Path, pytest.Collector], pytest.File | None],
    Callable[[Path, pytest.Collector], pytest.File | None],
]:
    from sybil import Sybil
    from sybil.document import PythonDocStringDocument
    from sybil.parsers.abstract import AbstractCodeBlockParser
    from sybil.parsers.markdown import PythonCodeBlockParser, SkipParser
    from sybil.parsers.markdown.lexers import (
        DirectiveInHTMLCommentLexer,
        RawFencedCodeBlockLexer,
    )
    from sybil.parsers.rest import DocTestParser

    class _PresentationCodeBlockParser(AbstractCodeBlockParser):
        def __init__(self, language: str, evaluator: Evaluator) -> None:
            """Keep display metadata separate from the executable language token."""
            lexer = RawFencedCodeBlockLexer(
                info_pattern=re.compile(
                    rf"(?P<arguments>{re.escape(language)})(?=[ \t]|\n)[^\n]*$\n",
                    re.MULTILINE,
                )
            )
            super().__init__(
                [
                    lexer,
                    DirectiveInHTMLCommentLexer(
                        directive=r"(invisible-)?code(-block)?", arguments=".+"
                    ),
                ],
                language,
                evaluator,
            )

    class _PresentationPythonParser(PythonCodeBlockParser):
        codeblock_parser_class = _PresentationCodeBlockParser

    markdown = Sybil(
        parsers=[_PresentationPythonParser(doctest_optionflags=_FLAGS), SkipParser()],
        pattern="*.md",
        fixtures=["_doc_workdir"],
    )
    source = Sybil(
        parsers=[DocTestParser(optionflags=_FLAGS)],
        pattern="*.py",
        document_types={".py": PythonDocStringDocument},
        setup=_source_setup,
        fixtures=["_doc_workdir"],
    )
    return markdown.pytest(), source.pytest()


def pytest_collect_file(
    file_path: Path, parent: pytest.Collector
) -> pytest.File | None:
    """Route only public Markdown and package docstrings to Sybil."""
    relative = file_path.relative_to(_ROOT)
    if relative == Path("README.md") and not (
        parent.session.isinitpath(file_path) or parent.session.isinitpath(_ROOT)
    ):
        return None
    if relative.suffix == ".py" and relative.parts[:2] == ("src", "oxyz"):
        return _document_collectors()[1](file_path, parent)
    if relative == Path("README.md") or (
        relative.suffix == ".md"
        and relative.parts[0] == "docs"
        and relative.parts[:2] != ("docs", "superpowers")
    ):
        return _document_collectors()[0](file_path, parent)
    return None


def shadowed_build(package: Path, suffixes: Sequence[str]) -> tuple[Path, Path] | None:
    """Return the build an interpreter loads and a newer one it shadows, if any.

    `suffixes` are the interpreter's extension suffixes, in the order it tries them.
    """
    builds = [package / f"_rust{suffix}" for suffix in suffixes]
    builds = [path for path in builds if path.exists()]
    if not builds:
        return None
    loaded, *shadowed = builds
    newer = [path for path in shadowed if path.stat().st_mtime > loaded.stat().st_mtime]
    if not newer:
        return None
    return loaded, max(newer, key=lambda path: path.stat().st_mtime)


def pytest_sessionstart() -> None:
    """Stop before testing a Rust build that may predate the latest rebuild.

    Editable builds for each ABI share `src/oxyz`, and a rebuild replaces only
    its own file, so an older build with a preferred suffix can shadow it. The
    check finds the package without importing it.
    """
    spec = importlib.util.find_spec("oxyz")
    if spec is None or not spec.submodule_search_locations:
        return
    for location in spec.submodule_search_locations:
        found = shadowed_build(Path(location), EXTENSION_SUFFIXES)
        if found is not None:
            loaded, newer = found
            msg = (
                f"{loaded.name} in {loaded.parent} is older than {newer.name} but "
                "this interpreter loads it first, so the tests may not run the "
                "latest Rust build. Editable installs for several Pythons share "
                "this directory; give each Python its own checkout (git worktree) "
                "or a non-editable install (uv sync --no-editable)."
            )
            raise pytest.UsageError(msg)

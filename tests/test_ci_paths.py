import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"


def _code_filter() -> tuple[str | None, list[str]]:
    """Return the `code` filter's predicate quantifier and patterns."""
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (step,) = [s for s in jobs["changes"]["steps"] if s.get("id") == "filter"]
    patterns = yaml.safe_load(step["with"]["filters"])["code"]
    return step["with"].get("predicate-quantifier"), patterns


def _is_code(path: str, patterns: list[str]) -> bool:
    """Whether a path matches every pattern, as `predicate-quantifier: every` asks."""
    return all(
        not _glob(pattern[1:]).fullmatch(path)
        if pattern.startswith("!")
        else bool(_glob(pattern).fullmatch(path))
        for pattern in patterns
    )


def _glob(pattern: str) -> re.Pattern[str]:
    """Translate a paths-filter (picomatch) glob of `*` and whole-segment `**`.

    Other glob syntax raises, rather than match differently from the workflow.
    """
    if set(pattern) & set("?[]{}()!+@"):
        msg = f"{pattern!r} uses glob syntax this test does not translate"
        raise ValueError(msg)
    segments = pattern.split("/")
    regex = ""
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            regex += ".*" if last else "(?:.*/)?"
        else:
            regex += "[^/]*".join(map(re.escape, segment.split("*")))
            regex += "" if last else "/"
    return re.compile(regex)


def _collected_files() -> list[str]:
    pytest_config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    testpaths = pytest_config["tool"]["pytest"]["ini_options"]["testpaths"]
    roots = [ROOT / "conftest.py", ROOT / "pyproject.toml"]
    roots += [ROOT / path for path in testpaths]
    files = []
    for root in roots:
        candidates = root.rglob("*") if root.is_dir() else [root]
        files += [
            path.relative_to(ROOT).as_posix()
            for path in candidates
            if path.is_file() and "__pycache__" not in path.parts
        ]
    return files


@pytest.mark.skipif(not WORKFLOW.exists(), reason="needs a source checkout")
def test_ci_tests_every_file_pytest_collects() -> None:
    quantifier, patterns = _code_filter()
    assert quantifier == "every", "this test evaluates only the `every` quantifier"
    skipped = [path for path in _collected_files() if not _is_code(path, patterns)]
    assert not skipped, f"test.yml skips the tests for files pytest reads: {skipped}"


@pytest.mark.parametrize(
    ("patterns", "path", "code"),
    [
        (["**", "!docs/**"], "src/oxyz/ase.py", True),
        (["**", "!docs/**"], "docs/index.md", False),
        (["src/**", "!src/oxyz/ase.py"], "tests/test_read.py", False),
        (["src/**", "!src/oxyz/ase.py"], "src/oxyz/ase.py", False),
        (["src/**", "!src/oxyz/ase.py"], "src/oxyz/io.py", True),
    ],
)
def test_a_path_is_code_only_if_every_pattern_matches(
    patterns: list[str], path: str, *, code: bool
) -> None:
    assert _is_code(path, patterns) is code


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("src/oxyz/**/*.py", "src/oxyz/ase.py", True),
        ("src/oxyz/**/*.py", "src/oxyz/sub/ase.py", True),
        ("src/oxyz/*.py", "src/oxyz/sub/ase.py", False),
        ("**/Cargo.toml", "Cargo.toml", True),
        ("**/Cargo.toml", "crates/oxyz-py/Cargo.toml", True),
        (".agents/**", ".agents/skills/oxyz/SKILL.md", True),
        ("LICENSE-*", "LICENSE-MIT", True),
        ("LICENSE-*", "docs/LICENSE-MIT", False),
        ("AGENTS.md", "docs/AGENTS.md", False),
    ],
)
def test_glob_matches_as_the_path_filter_does(
    pattern: str, path: str, *, matches: bool
) -> None:
    assert bool(_glob(pattern).fullmatch(path)) is matches


@pytest.mark.parametrize("pattern", ["docs/{a,b}.md", "doc?.md", "docs/[ab].md"])
def test_glob_rejects_syntax_it_does_not_translate(pattern: str) -> None:
    with pytest.raises(ValueError, match="does not translate"):
        _glob(pattern)

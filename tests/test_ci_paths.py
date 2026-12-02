import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"


def _skipped_patterns() -> list[str]:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (step,) = [s for s in jobs["changes"]["steps"] if s.get("id") == "filter"]
    code = yaml.safe_load(step["with"]["filters"])["code"]
    return [pattern[1:] for pattern in code if pattern.startswith("!")]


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
    patterns = _skipped_patterns()
    assert patterns
    skipped = [
        (path, pattern)
        for path in _collected_files()
        for pattern in patterns
        if _glob(pattern).fullmatch(path)
    ]
    assert not skipped, f"test.yml skips the tests for files pytest reads: {skipped}"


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

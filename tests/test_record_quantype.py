from __future__ import annotations

import pytest

pytest.importorskip("quantype")

from quantype.systems import BUILTIN_SYSTEMS

from oxyz._schema_spec import UNIT_SYSTEMS


def test_unit_systems_match_quantypes_builtins() -> None:
    assert set(UNIT_SYSTEMS) == {s.name for s in BUILTIN_SYSTEMS}

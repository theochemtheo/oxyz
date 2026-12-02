from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from oxyz import Kind
from oxyz._schema_spec import (
    ColumnRule,
    FrameRule,
    MetadataRule,
    SchemaSpec,
    render_yaml,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_serialization_from_to_pairs_are_symmetric(tmp_path: Path) -> None:
    spec = SchemaSpec.from_dict(SPEC_DICT)
    # Every format has a from_/to_ pair: dict, json, yaml, file.
    assert SchemaSpec.from_dict(spec.to_dict()) == spec
    assert SchemaSpec.from_json(spec.to_json()) == spec
    assert SchemaSpec.from_yaml(spec.to_yaml()) == spec
    for ext in ("json", "yaml", "yml"):
        path = tmp_path / f"s.{ext}"
        spec.to_file(path)
        assert SchemaSpec.from_file(path) == spec
    # The old name is gone.
    assert not hasattr(SchemaSpec, "from_yaml_text")


@pytest.mark.parametrize("ext", ["json", "yaml"])
def test_schema_files_are_utf8_whatever_the_locale(ext: str, tmp_path: Path) -> None:
    data = tmp_path / "data.xyz"
    data.write_text(
        "1\nProperties=species:S:1:pos:R:3 énergie=1.5\nH 0 0 0\n", encoding="utf-8"
    )
    emitted, written = tmp_path / f"emitted.{ext}", tmp_path / f"written.{ext}"
    code = f"""
from oxyz._cli import main
from oxyz._schema_spec import SchemaSpec
assert main(["scan", {str(data)!r}, "--emit-schema", {str(emitted)!r}]) == 0
spec = SchemaSpec.from_file({str(emitted)!r})
spec.to_file({str(written)!r})
assert SchemaSpec.from_file({str(written)!r}) == spec
"""
    subprocess.run(
        [
            sys.executable,
            *("-X", "warn_default_encoding", "-W", "error::EncodingWarning"),
            *("-c", code),
        ],
        check=True,
    )
    assert "énergie" in SchemaSpec.from_file(written).to_dict()["metadata"]


def test_to_file_rejects_toml(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="TOML"):
        SchemaSpec().to_file(tmp_path / "s.toml")


def test_metadata_rule_identifier_is_key() -> None:
    rule = MetadataRule("energy", Kind.REAL)
    assert rule.key == "energy"
    assert not hasattr(rule, "name")


SPEC_DICT = {
    "columns": {
        "species": {"kind": "S"},
        "pos": {"kind": "R", "width": 3},
        "forces": {"kind": "R", "width": 3, "required": False},
        "descriptor_*": {"kind": "R", "count": 5},
    },
    "metadata": {
        "energy": {"kind": "R"},
        "stress": {"kind": "R", "shape": [9], "required": False},
        "re:^md_.*$": {"kind": "R"},
    },
    "frame": {"n_atoms": {"min": 1, "max": 512}, "lattice": "required"},
}


def test_from_dict_builds_typed_rules():
    spec = SchemaSpec.from_dict(SPEC_DICT)
    assert spec.columns[0] == ColumnRule(name="species", kind=Kind.STR)
    assert spec.columns[1] == ColumnRule(name="pos", kind=Kind.REAL, width=3)
    assert spec.columns[2] == ColumnRule(
        name="forces", kind=Kind.REAL, width=3, required=False
    )
    assert spec.columns[3] == ColumnRule(name="descriptor_*", kind=Kind.REAL, count=5)
    assert spec.metadata[0] == MetadataRule(key="energy", kind=Kind.REAL)
    assert spec.metadata[1] == MetadataRule(
        key="stress", kind=Kind.REAL, shape=(9,), required=False
    )
    assert spec.frame == FrameRule(
        n_atoms_min=1, n_atoms_max=512, lattice_required=True
    )


def test_unknown_kind_letter_is_rejected():
    with pytest.raises(ValueError, match="kind"):
        SchemaSpec.from_dict({"columns": {"x": {"kind": "Q"}}})


def test_json_round_trips_through_dict():
    spec = SchemaSpec.from_dict(SPEC_DICT)
    assert SchemaSpec.from_dict(json.loads(spec.to_json())) == spec


def test_from_file_reads_yaml_json_toml_identically(tmp_path: Path):
    yaml_text = (
        "columns:\n"
        "  species: {kind: S}\n"
        "  pos: {kind: R, width: 3}\n"
        "metadata:\n"
        "  energy: {kind: R}\n"
    )
    (tmp_path / "s.yaml").write_text(yaml_text)
    (tmp_path / "s.json").write_text(
        json.dumps(
            {
                "columns": {"species": {"kind": "S"}, "pos": {"kind": "R", "width": 3}},
                "metadata": {"energy": {"kind": "R"}},
            }
        )
    )
    (tmp_path / "s.toml").write_text(
        'columns.species.kind = "S"\n'
        'columns.pos.kind = "R"\n'
        "columns.pos.width = 3\n"
        'metadata.energy.kind = "R"\n'
    )
    specs = [
        SchemaSpec.from_file(tmp_path / f"s.{ext}") for ext in ("yaml", "json", "toml")
    ]
    assert specs[0] == specs[1] == specs[2]


def test_from_file_rejects_unknown_extension(tmp_path: Path):
    (tmp_path / "s.txt").write_text("nope")
    with pytest.raises(ValueError, match="extension"):
        SchemaSpec.from_file(tmp_path / "s.txt")


def test_render_yaml_omits_defaults_and_quotes_patterns():
    spec = SchemaSpec.from_dict(SPEC_DICT)
    text = render_yaml(spec)
    assert "species: {kind: S}" in text
    assert "pos: {kind: R, width: 3}" in text
    assert "required: false" in text  # forces
    assert '"descriptor_*": {kind: R, count: 5}' in text
    # rendered text is itself valid and reloads equal
    assert SchemaSpec.from_yaml(text) == spec


def test_render_yaml_notes_render_as_trailing_comments():
    spec = SchemaSpec(metadata=(MetadataRule(key="charge", kind=Kind.REAL),))
    text = render_yaml(
        spec, notes={"charge": "drift: R:1 in 3/5, I:1 in 2/5 — using R"}
    )
    assert "charge: {kind: R}  # drift:" in text


def test_to_yaml_method_matches_render_yaml():
    spec = SchemaSpec.from_dict(SPEC_DICT)
    assert spec.to_yaml() == render_yaml(spec)


def test_to_dict_omits_absent_sections():
    cols_only = SchemaSpec(columns=(ColumnRule("pos", Kind.REAL, width=3),))
    assert cols_only.to_dict() == {"columns": {"pos": {"kind": "R", "width": 3}}}

    meta_only = SchemaSpec(metadata=(MetadataRule("energy", Kind.REAL),))
    assert meta_only.to_dict() == {"metadata": {"energy": {"kind": "R"}}}

    assert SchemaSpec().to_dict() == {}


def test_metadata_count_is_serialised():
    spec = SchemaSpec(metadata=(MetadataRule("md_*", Kind.REAL, count=3),))
    assert spec.to_dict()["metadata"]["md_*"] == {"kind": "R", "count": 3}


def test_frame_attrs_partial_bounds_and_lattice():
    assert SchemaSpec(frame=FrameRule(n_atoms_min=1)).to_dict()["frame"] == {
        "n_atoms": {"min": 1}
    }
    assert SchemaSpec(frame=FrameRule(n_atoms_max=5)).to_dict()["frame"] == {
        "n_atoms": {"max": 5}
    }
    assert SchemaSpec(frame=FrameRule(lattice_required=True)).to_dict()["frame"] == {
        "lattice": "required"
    }


def test_empty_frame_rule_renders_no_frame_section():
    empty = SchemaSpec(frame=FrameRule())
    assert empty.to_dict()["frame"] == {}
    assert "frame:" not in render_yaml(empty)


def test_mode_defaults_to_validate_and_roundtrips():
    spec = SchemaSpec.from_dict({"columns": {"pos": {"kind": "R", "width": 3}}})
    assert spec.mode == "validate"
    assert "mode" not in spec.to_dict()  # validate is the default, not emitted


def test_project_mode_roundtrips_through_dict_and_yaml():
    spec = SchemaSpec.from_dict(
        {"mode": "project", "columns": {"pos": {"kind": "R", "width": 3}}}
    )
    assert spec.mode == "project"
    assert spec.to_dict()["mode"] == "project"
    assert "mode: project" in spec.to_yaml()
    assert SchemaSpec.from_yaml(spec.to_yaml()).mode == "project"


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="mode"):
        SchemaSpec.from_dict({"mode": "reshape"})


def test_fill_roundtrips_on_column_and_metadata():
    spec = SchemaSpec.from_dict(
        {
            "columns": {"id": {"kind": "I", "required": False, "fill": -1}},
            "metadata": {"tag": {"kind": "S", "required": False, "fill": "none"}},
        }
    )
    assert spec.columns[0].fill == -1
    assert spec.metadata[0].fill == "none"
    reloaded = SchemaSpec.from_yaml(spec.to_yaml())
    assert reloaded.columns[0].fill == -1
    assert reloaded.metadata[0].fill == "none"
    assert spec.to_dict()["columns"]["id"]["fill"] == -1


def test_freeze_expands_patterns_and_marks_optional(tmp_path):
    f = tmp_path / "mixed.xyz"
    # frame 1 has d_0,d_1; frame 2 has only d_0 -> d_1 present in some frames
    f.write_text(
        "1\nProperties=species:S:1:pos:R:3:d_0:R:1:d_1:R:1\nH 0 0 0 0.1 0.2\n"
        "1\nProperties=species:S:1:pos:R:3:d_0:R:1\nH 0 0 0 0.3\n"
    )
    spec = SchemaSpec(columns=(ColumnRule(name="d_*", kind=Kind.REAL),), mode="project")
    frozen = spec.freeze(f)
    assert frozen.mode == "project"
    names = {c.name: c for c in frozen.columns}
    assert names.keys() == {"d_0", "d_1"}
    assert names["d_0"].required is True  # in every frame
    assert names["d_1"].required is False  # only some frames


def test_freeze_expands_metadata_patterns(tmp_path):
    from oxyz._schema_spec import MetadataRule

    f = tmp_path / "meta.xyz"
    # frame 1 has e_a and e_b metadata; frame 2 only e_a -> e_b optional
    f.write_text(
        "1\ne_a=1.0 e_b=2.0 Properties=species:S:1:pos:R:3\nH 0 0 0\n"
        "1\ne_a=3.0 Properties=species:S:1:pos:R:3\nH 0 0 0\n"
    )
    spec = SchemaSpec(
        metadata=(MetadataRule(key="e_*", kind=Kind.REAL),), mode="project"
    )
    frozen = spec.freeze(f)
    keys = {m.key: m for m in frozen.metadata}
    assert keys.keys() == {"e_a", "e_b"}
    assert keys["e_a"].required is True
    assert keys["e_b"].required is False  # only in some frames, fills NaN


def test_freeze_raises_on_kind_conflict(tmp_path):
    from oxyz import SchemaError

    f = tmp_path / "conflict.xyz"
    f.write_text(
        "1\nProperties=species:S:1:pos:R:3:x:R:1\nH 0 0 0 0.1\n"
        "1\nProperties=species:S:1:pos:R:3:x:S:1\nH 0 0 0 tag\n"
    )
    spec = SchemaSpec(columns=(ColumnRule(name="x*", kind=Kind.REAL),), mode="project")
    with pytest.raises(SchemaError, match="x"):
        spec.freeze(f)


def test_string_fill_with_quotes_roundtrips_through_yaml():
    spec = SchemaSpec.from_dict(
        {"columns": {"tag": {"kind": "S", "required": False, "fill": 'a"b\\c'}}}
    )
    reloaded = SchemaSpec.from_yaml(spec.to_yaml())
    assert reloaded.columns[0].fill == 'a"b\\c'


def test_freeze_optional_non_real_without_fill_raises(tmp_path):
    import pytest

    from oxyz._schema_match import SchemaError

    f = tmp_path / "mixed.xyz"
    # label:S present only in frame 1 -> optional STR, no natural null, no fill
    f.write_text(
        "1\nProperties=species:S:1:pos:R:3:label:S:1\nH 0 0 0 a\n"
        "1\nProperties=species:S:1:pos:R:3\nH 0 0 0\n"
    )
    spec = SchemaSpec(columns=(ColumnRule("label*", Kind.STR),), mode="project")
    with pytest.raises(SchemaError, match="fill"):
        spec.freeze(f)


def test_absent_omit_round_trips_and_is_written_only_when_set():
    spec = SchemaSpec(
        columns=(
            ColumnRule("charge", Kind.REAL, required=False, absent="omit"),
            ColumnRule("pos", Kind.REAL, width=3),
        ),
        metadata=(MetadataRule("id", Kind.INT, required=False, absent="omit"),),
        mode="project",
    )
    assert SchemaSpec.from_dict(spec.to_dict()) == spec
    assert SchemaSpec.from_yaml(spec.to_yaml()) == spec
    assert SchemaSpec.from_json(spec.to_json()) == spec
    assert spec.to_dict()["columns"] == {
        "charge": {"kind": "R", "required": False, "absent": "omit"},
        "pos": {"kind": "R", "width": 3},
    }
    assert spec.to_dict()["metadata"]["id"]["absent"] == "omit"
    assert "charge: R:1?" in repr(spec).replace("'", "")


def test_absent_fill_is_the_default_and_is_not_written():
    rule = ColumnRule("charge", Kind.REAL, required=False)
    assert rule.absent == "fill"
    assert "absent" not in SchemaSpec(columns=(rule,)).to_dict()["columns"]["charge"]


@pytest.mark.parametrize("axis", ["columns", "metadata"])
def test_unknown_absent_value_is_rejected(axis):
    with pytest.raises(ValueError, match="absent"):
        SchemaSpec.from_dict({axis: {"q": {"kind": "R", "absent": "drop"}}})


def test_freeze_carries_absent_and_needs_no_fill_for_omit(tmp_path):
    f = tmp_path / "mixed.xyz"
    f.write_text(
        "1\nProperties=species:S:1:pos:R:3:n:I:1 tag=3\nH 0 0 0 1\n"
        "1\nProperties=species:S:1:pos:R:3\nH 0 0 0\n"
    )
    spec = SchemaSpec(
        columns=(ColumnRule("n*", Kind.INT, absent="omit"),),
        metadata=(MetadataRule("ta*", Kind.INT, absent="omit"),),
        mode="project",
    )
    frozen = spec.freeze(f)
    (column,) = [r for r in frozen.columns if r.name == "n"]
    (meta,) = [r for r in frozen.metadata if r.key == "tag"]
    assert (column.required, column.fill, column.absent) == (False, None, "omit")
    assert (meta.required, meta.fill, meta.absent) == (False, None, "omit")


def test_units_quantity_and_unit_round_trip() -> None:
    spec = SchemaSpec(
        units="ase",
        columns=(ColumnRule("forces", Kind.REAL, width=3, quantity="Force"),),
        metadata=(
            MetadataRule("energy", Kind.REAL, quantity="Energy", unit="hartree"),
        ),
    )
    for back in (
        SchemaSpec.from_yaml(spec.to_yaml()),
        SchemaSpec.from_json(spec.to_json()),
    ):
        assert back == spec
    assert spec.to_yaml().splitlines()[0] == "units: ase"
    assert spec.to_dict()["metadata"]["energy"] == {
        "kind": "R",
        "quantity": "Energy",
        "unit": "hartree",
    }
    assert spec.to_dict()["units"] == "ase"
    assert SchemaSpec().to_dict() == {}


@pytest.mark.parametrize("unit", ["𝑚", "\\𝑚", "\\ud835\\udc5a", "Å/𝑚"])
def test_a_unit_outside_the_bmp_round_trips_through_yaml(unit: str) -> None:
    spec = SchemaSpec(
        metadata=(MetadataRule("size", Kind.REAL, quantity="Length", unit=unit),)
    )
    assert SchemaSpec.from_yaml(spec.to_yaml()) == spec


def test_units_follow_mode_in_the_yaml() -> None:
    spec = SchemaSpec(units="si", mode="project")
    assert spec.to_yaml().splitlines()[:2] == ["mode: project", "units: si"]


def test_quantity_needs_a_real_kind() -> None:
    with pytest.raises(ValueError, match="charge"):
        ColumnRule("charge", Kind.INT, quantity="Charge")
    with pytest.raises(ValueError, match="count"):
        MetadataRule("count", Kind.INT, quantity="Energy")


def test_unit_needs_a_quantity() -> None:
    with pytest.raises(ValueError, match="energy"):
        MetadataRule("energy", Kind.REAL, unit="eV")
    with pytest.raises(ValueError, match="forces"):
        ColumnRule("forces", Kind.REAL, unit="eV/A")


def test_quantity_and_unit_must_be_names() -> None:
    with pytest.raises(
        ValueError, match=r"rule 'energy' declares quantity \['Energy'\]"
    ):
        SchemaSpec.from_yaml("metadata:\n  energy: {kind: R, quantity: [Energy]}\n")
    with pytest.raises(ValueError, match=r"rule 'forces' declares unit 1\.0"):
        ColumnRule("forces", Kind.REAL, quantity="Force", unit=1.0)  # ty: ignore[invalid-argument-type]


def test_unknown_unit_system_lists_the_names() -> None:
    with pytest.raises(ValueError, match="atomistic"):
        SchemaSpec(units="imperial")
    with pytest.raises(ValueError, match="imperial"):
        SchemaSpec.from_yaml("units: imperial\n")
    with pytest.raises(ValueError, match="ASE"):
        SchemaSpec(units="ASE")


def test_pattern_rules_carry_quantity_through_rule_for_and_freeze(
    tmp_path: Path,
) -> None:
    f = tmp_path / "q.xyz"
    f.write_text(
        "1\nProperties=species:S:1:pos:R:3:d_0:R:1:d_1:R:1 e_a=1.0 e_b=2.0\n"
        "H 0 0 0 0.1 0.2\n"
    )
    spec = SchemaSpec(
        units="ase",
        columns=(ColumnRule("d_*", Kind.REAL, quantity="Force", unit="eV/A"),),
        metadata=(MetadataRule("e_*", Kind.REAL, quantity="Energy"),),
    )
    column = spec.rule_for("d_1", "column")
    meta = spec.rule_for("e_b", "metadata")
    assert column is not None
    assert meta is not None
    assert (column.quantity, column.unit) == ("Force", "eV/A")
    assert (meta.quantity, meta.unit) == ("Energy", None)
    frozen = spec.freeze(f)
    assert frozen.units == "ase"
    assert {(r.name, r.quantity, r.unit) for r in frozen.columns} == {
        ("d_0", "Force", "eV/A"),
        ("d_1", "Force", "eV/A"),
    }
    assert {(r.key, r.quantity, r.unit) for r in frozen.metadata} == {
        ("e_a", "Energy", None),
        ("e_b", "Energy", None),
    }


def test_repr_and_html_show_units() -> None:
    spec = SchemaSpec(
        units="ase",
        columns=(ColumnRule("forces", Kind.REAL, width=3, quantity="Force"),),
        metadata=(
            MetadataRule("energy", Kind.REAL, quantity="Energy", unit="hartree"),
        ),
    )
    assert repr(spec).endswith(", units='ase')")
    assert "units" not in repr(SchemaSpec())
    html = spec._repr_html_()
    assert "ase" in html
    assert "<th>quantity</th>" in html
    assert "<th>unit</th>" in html
    assert "Force" in html
    assert "hartree" in html


@pytest.mark.parametrize("axis", ["column", "metadata"])
def test_freeze_of_a_quantity_pattern_onto_a_non_real_field_names_the_pattern(
    tmp_path: Path, axis: str
) -> None:
    from oxyz import SchemaError

    f = tmp_path / "q.xyz"
    f.write_text("1\nProperties=species:S:1:pos:R:3:d_0:I:1 e_0=1\nH 0 0 0 1\n")
    if axis == "column":
        spec = SchemaSpec(columns=(ColumnRule("d_*", Kind.REAL, quantity="Force"),))
        name, pattern = "d_0", "d_*"
    else:
        spec = SchemaSpec(metadata=(MetadataRule("e_*", Kind.REAL, quantity="Energy"),))
        name, pattern = "e_0", "e_*"
    with pytest.raises(
        SchemaError,
        match="^" + re.escape(f"{axis} '{name}' (matched by pattern '{pattern}')"),
    ) as e:
        spec.freeze(f)
    assert e.value.name == name

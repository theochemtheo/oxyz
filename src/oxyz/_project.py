"""Schema projection policy: compiling, freezing, and enforcing a `SchemaSpec`."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, cast

from oxyz._schema import KIND_TO_LETTER, Kind
from oxyz._schema_match import (
    SchemaError,
    SchemaWarning,
    Violation,
    _is_pattern,
    _matcher,
    message,
)
from oxyz._schema_spec import ColumnRule, MetadataRule, SchemaSpec

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from oxyz import _remote
    from oxyz._frames import Compression
    from oxyz._rust import DeviationData, ProjectionPlan
    from oxyz._schema import ColumnSchema, MetadataSchema
    from oxyz._schema_match import Axis, Conformance, Deviation
    from oxyz._schema_spec import Mode

# Kinds with no in-band null: an optional field of one needs an explicit fill.
_NO_NATURAL_NULL = (Kind.INT, Kind.BOOL, Kind.STR)


def freeze_spec(
    spec: SchemaSpec,
    path: str | Path,
    *,
    compression: Compression = "infer",
    member: str | None = None,
    storage_options: _remote.StorageOptions | None = None,
) -> SchemaSpec:
    """Expand pattern rules into a literal spec with `mode='project'`.

    Each pattern becomes one literal rule per matched field, required when
    every frame has it and optional otherwise. A field whose kind conflicts
    across frames raises `SchemaError`.
    """
    from oxyz import infer_schema

    schema = infer_schema(
        path, compression=compression, member=member, storage_options=storage_options
    )
    columns = _freeze_columns(spec.columns, schema.columns, schema.n_frames)
    metadata = _freeze_metadata(spec.metadata, schema.metadata, schema.n_frames)
    return SchemaSpec(
        columns=tuple(columns),
        metadata=tuple(metadata),
        frame=spec.frame,
        mode="project",
        units=spec.units,
    )


def _freeze_columns(
    rules: Iterable[ColumnRule],
    inferred: Iterable[ColumnSchema],
    n_frames: int,
) -> list[ColumnRule]:
    rules = tuple(rules)
    entries = {entry.name: entry for entry in inferred}
    claimed = {rule.name for rule in rules if not _is_pattern(rule.name)}
    out = [rule for rule in rules if not _is_pattern(rule.name)]
    for rule in rules:
        if not _is_pattern(rule.name):
            continue
        matcher = _matcher(rule.name)
        for name, entry in entries.items():
            if name in claimed or not matcher.match(name):
                continue
            claimed.add(name)
            if entry.unified is None:
                raise SchemaError(
                    f"column {name!r} matched by pattern {rule.name!r} has "
                    f"conflicting kinds or widths across frames and cannot be "
                    f"frozen; resolve it by hand"
                )
            kind, width = entry.unified
            required = entry.frames_present == n_frames
            if rule.absent != "omit":
                _check_freezable_optional(
                    name,
                    rule.name,
                    kind,
                    required=required,
                    fill=rule.fill,
                    axis="column",
                )
            _check_freezable_quantity(
                name, rule.name, kind, rule.quantity, axis="column"
            )
            out.append(
                ColumnRule(
                    name=name,
                    kind=kind,
                    width=width,
                    required=required,
                    fill=rule.fill,
                    absent=rule.absent,
                    quantity=rule.quantity,
                    unit=rule.unit,
                )
            )
    return out


def _check_freezable_optional(
    name: str, pattern: str, kind: Kind, *, required: bool, fill: object, axis: str
) -> None:
    """Refuse to freeze an optional INT/BOOL/STR field with no fill.

    Projection could never fill it, so the spec would fail at read time.
    """
    if not required and kind in _NO_NATURAL_NULL and fill is None:
        raise SchemaError(
            f"{axis} {name!r} (matched by pattern {pattern!r}) is present in only "
            f"some frames and is a {KIND_TO_LETTER[kind]} field with no natural "
            f"null; give the pattern rule a 'fill' so the frozen schema can "
            f"project it"
        )


def _check_freezable_quantity(
    name: str, pattern: str, kind: Kind, quantity: str | None, *, axis: str
) -> None:
    """Refuse to freeze a pattern's quantity onto a field that is not REAL."""
    if quantity is not None and kind is not Kind.REAL:
        raise SchemaError(
            f"{axis} {name!r} (matched by pattern {pattern!r}) is a "
            f"{KIND_TO_LETTER[kind]} field, but the pattern declares quantity "
            f"{quantity!r}, which only a REAL field can hold",
            name=name,
        )


def _freeze_metadata(
    rules: Iterable[MetadataRule],
    inferred: Iterable[MetadataSchema],
    n_frames: int,
) -> list[MetadataRule]:
    rules = tuple(rules)
    entries = {entry.key: entry for entry in inferred}
    claimed = {rule.key for rule in rules if not _is_pattern(rule.key)}
    out = [rule for rule in rules if not _is_pattern(rule.key)]
    for rule in rules:
        if not _is_pattern(rule.key):
            continue
        matcher = _matcher(rule.key)
        for key, entry in entries.items():
            if key in claimed or not matcher.match(key):
                continue
            claimed.add(key)
            if entry.unified is None:
                raise SchemaError(
                    f"metadata {key!r} matched by pattern {rule.key!r} has "
                    f"conflicting kinds or shapes across frames and cannot be "
                    f"frozen; resolve it by hand"
                )
            kind, shape = entry.unified
            required = entry.frames_present == n_frames
            if rule.absent != "omit":
                _check_freezable_optional(
                    key,
                    rule.key,
                    kind,
                    required=required,
                    fill=rule.fill,
                    axis="metadata",
                )
            _check_freezable_quantity(
                key, rule.key, kind, rule.quantity, axis="metadata"
            )
            out.append(
                MetadataRule(
                    key=key,
                    kind=kind,
                    shape=shape,
                    required=required,
                    fill=rule.fill,
                    absent=rule.absent,
                    quantity=rule.quantity,
                    unit=rule.unit,
                )
            )
    return out


def effective_mode(spec: SchemaSpec, override: Mode | None) -> Mode:
    """Return the mode a read runs under: `override`, else the spec's own."""
    return override if override is not None else spec.mode


def _fill_for(rule: ColumnRule | MetadataRule) -> float | int | bool | str | None:
    if rule.fill is not None:
        return rule.fill
    # Only REAL has a natural null; the core drops an absent field of another kind.
    return math.nan if rule.kind == Kind.REAL else None


def _fill_matches_kind(fill: object, kind: Kind) -> bool:
    if kind == Kind.BOOL:
        return isinstance(fill, bool)
    if kind == Kind.INT:
        return isinstance(fill, int) and not isinstance(fill, bool)
    if kind == Kind.REAL:
        return isinstance(fill, (int, float)) and not isinstance(fill, bool)
    return isinstance(fill, str)


def _plan_entry(rule: ColumnRule | MetadataRule, *, is_metadata: bool) -> tuple:
    letter = KIND_TO_LETTER[rule.kind]
    axis = "metadata" if is_metadata else "column"
    name = rule.key if isinstance(rule, MetadataRule) else rule.name
    omit = not rule.required and rule.absent == "omit"
    fill = None if omit else _fill_for(rule)
    if (
        fill is None
        and not omit
        and not rule.required
        and rule.kind in _NO_NATURAL_NULL
    ):
        raise SchemaError(
            f"{axis} {name!r} is an optional {letter} field with no natural "
            f"null; give it a 'fill' value so projection can materialise it"
        )
    if rule.fill is not None and not _fill_matches_kind(rule.fill, rule.kind):
        # A clear error now, rather than a TypeError from the binding at read time.
        raise SchemaError(
            f"{axis} {name!r}: fill {rule.fill!r} is not a valid {letter} value"
        )
    if is_metadata:
        assert isinstance(rule, MetadataRule)  # noqa: S101 — type-narrowing only
        return (name, letter, tuple(rule.shape), rule.required, fill, False)
    assert isinstance(rule, ColumnRule)  # noqa: S101 — type-narrowing only
    return (name, letter, rule.width, rule.required, fill)


def compile_projection(spec: SchemaSpec, mode: Mode) -> ProjectionPlan | None:
    """Compile `spec` into a crossing plan, or `None` under validate mode.

    Raises `SchemaError` before any read for a pattern rule (use `freeze`) or
    an optional INT/BOOL/STR field with no fill.
    """
    if mode == "validate":
        return None
    patterned = [r.name for r in spec.columns if _is_pattern(r.name)]
    patterned += [r.key for r in spec.metadata if _is_pattern(r.key)]
    if patterned:
        raise SchemaError(
            f"schema rule {patterned[0]!r} is a pattern; project mode needs a "
            f"fixed shape. Run SchemaSpec.freeze(sample) to expand it first"
        )
    columns = [_plan_entry(rule, is_metadata=False) for rule in spec.columns]
    metadata = [_plan_entry(rule, is_metadata=True) for rule in spec.metadata]
    return (columns, metadata, True)


def _to_violation(deviation: DeviationData) -> Violation:
    # The core emits only missing/mismatch here; narrow from str.
    return Violation(
        axis=cast("Axis", deviation["axis"]),
        name=deviation["name"],
        deviation=cast("Deviation", deviation["deviation"]),
        expected=deviation["expected"],
        found=deviation["found"],
    )


def mismatched(deviations: list[DeviationData]) -> bool:
    """Report whether any deviation is a field of the wrong kind or shape."""
    return any(deviation["deviation"] == "mismatch" for deviation in deviations)


def enforce_projection(
    deviations: list[DeviationData],
    level: Conformance,
    frame_index: int,
    *,
    dropped: bool,
) -> bool:
    """Apply conformance policy to one projected frame; return whether to keep it.

    Under `strict`/`required`, raise on the first deviation; under `warn`,
    warn once per deviation and keep the frame unless it dropped.
    """
    if not deviations and not dropped:
        return True
    if level in ("strict", "required"):
        if deviations:
            first = _to_violation(deviations[0])
            raise SchemaError(
                message(first, frame_index), frame_index=frame_index, name=first.name
            )
        if dropped:
            # Raise rather than silently lose a frame dropped without a deviation.
            raise SchemaError(
                f"frame {frame_index}: dropped by projection", frame_index=frame_index
            )
        return True
    for deviation in deviations:
        warnings.warn(
            message(_to_violation(deviation), frame_index), SchemaWarning, stacklevel=3
        )
    return not dropped

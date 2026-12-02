# Typed records

Use a `Record` when a workflow knows the names and types of the fields it
consumes. A record read projects onto those fields rather than retaining every
file key. See [schemas and projection](schemas-and-projection.md) for untyped
projection, [schema concepts](../concepts/schemas.md) for missingness, and the
[data model](../concepts/data-model.md) for ownership and mutability.

## Declare fields and bind file keys

The annotation contains the field specifier, not just its value type:
`Column[NDArray[np.float64]]`, not a bare array annotation. A specifier is either
the default or metadata in `Annotated`, never both. Aliases used by postponed
annotations must be resolvable at module scope, not local to a function.

```python title="Read mapped fields and optional values" linenums="1"
from pathlib import Path
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
import oxyz
from oxyz import Column, Meta, Record, RecordBatch

type Array = NDArray[np.float64]
type Positions = Annotated[Column[Array], Column("pos", width=3)]


class Sample(Record):
    species: Column[list[str]] = Column()
    positions: Positions
    energy: Meta[float] = Meta("REF_energy")
    charge: Meta[int | None] = Meta(fill=0)
    forces: Column[Array | None] = Column(width=3)


source = Path("records.extxyz")
source.write_text(
    "1\nProperties=species:S:1:pos:R:3 REF_energy=-1.5\nH 0.25 0 0\n"
    "1\nProperties=species:S:1:pos:R:3:forces:R:3 REF_energy=0 charge=0\n"
    "He 0.5 0 0 0 0 0\n"
)
samples = oxyz.read(source, record=Sample)
assert [s.energy for s in samples] == [-1.5, 0.0]
assert samples[0].species == ["H"]
assert samples[0].positions.shape == (1, 3)
assert samples[0].positions[0, 0] == 0.25
assert samples[0].charge is None and samples[0].forces is None
assert samples[1].charge == 0
assert samples[1].forces is not None
assert samples[1].forces.tolist() == [[0.0, 0.0, 0.0]]
assert oxyz.read(source, 1, record=Sample) == samples[1]
assert list(oxyz.iread(source, record=Sample)) == samples
assert Sample.from_frame(oxyz.read(source, 0)) == samples[0]
assert Sample.energy.key == "REF_energy"
assert Sample.positions.key == "pos"
assert Sample.species.key == "species"
assert Sample.energy.name == "energy" and Sample.energy.owner is Sample
```

On the class, `Sample.energy` is a bound field key; on an instance it is the
float value. Binding copies the declaration's specifier and supplies its field
name, owner and default file key. Inherited keys retain their identity. Keys are
literal names, not schema glob/regular-expression patterns. Two fields cannot
read the same key on the same axis.

| Declaration | Value in one record |
| --- | --- |
| `Column[NDArray[np.float64]]` | Float array: `(n_atoms,)`, or `(n_atoms, width)` for `width > 1` |
| `Column[NDArray[np.int64]]`, `Column[NDArray[np.bool_]]` | Corresponding integer or boolean arrays |
| `Column[list[str]]` | Width-one string column |
| `Column[list[list[str]]]` | String rows, requiring `width > 1` |
| `Meta[float]`, `Meta[int]`, `Meta[bool]`, `Meta[str]` | Scalar comment-line value |
| `Meta[NDArray[np.float64]]` (also int64/bool), `Meta[list[str]]` | Fixed vector declared with `shape=(k,)` |
| `Cell[NDArray[np.float64]]` | `(3, 3)` cell from `Lattice`, lattice vectors in rows |
| `Matrix3[NDArray[np.float64]]` | `(3, 3)` matrix from a named nine-value metadata entry |
| `Meta[Energy[float, S]]`, `Column[Force[NDArray[np.float64]]]`, … | A quantype quantity wrapping the float form above; see [physical units](#physical-units) |

Append `| None` **inside** any specifier's value type to make it nullable.
Only the listed array dtypes are supported; this is not an arbitrary NumPy dtype
or shape-typing interface. `Cell` reads flat values in C order; `Matrix3` reads
flat values in Fortran order (for stress/virial). A nested 3×3 matrix is read as
written. Generic `Meta` vectors have one declared dimension, not arbitrary ranks.

## Choose missing-value behaviour

A field without `| None` or `fill=` is required. For an absent nullable field,
an individual record contains `None`, even when a fill was declared. For an
absent non-nullable field with `fill=`, the record contains the fill, repeated
to its declared shape. A wrong-kind value is not an absent value.

By default, reads and `from_frame` promote integer input for a float field.
Declare `class StrictSample(Sample, strict=True)` to reject that promotion;
this setting is inherited. It is distinct from `conformance="strict"`.

A direct constructor requires `n_atoms` and **every** field as keyword arguments,
including nullable and filled fields. It checks types, dtypes, widths, shapes
and atom counts, but keeps supplied values without conversion or copying.
Records are frozen, slotted and unhashable; freezing does not freeze their arrays.
Read-owned arrays are writable. `from_frame` instead returns read-only array
views where possible (changes through the original frame can show through), and
copies string lists. Copy an array explicitly when independence is needed.

## Gather records into batches

`read_batch` takes `RecordBatch[Sample]`, not `Sample`. Nullable fields become
dense batch values plus a per-frame mask; indexing a row restores `None`.

```python title="Check batch filling, presence and source indices"
batch = oxyz.read_batch(source, record=RecordBatch[Sample])
assert batch.offsets.tolist() == [0, 1, 2]
assert batch.frame_indices.tolist() == [0, 1]
assert batch[Sample.energy].tolist() == [-1.5, 0.0]
assert batch[Sample.charge].tolist() == [0, 0]
assert batch.present(Sample.charge).tolist() == [False, True]
assert batch[Sample.forces].shape == (2, 3)
assert np.isnan(batch[Sample.forces][0]).all()
assert batch[Sample.forces][1].tolist() == [0.0, 0.0, 0.0]
assert batch.present(Sample.forces).tolist() == [False, True]
assert list(batch) == samples

picked = batch[[1, 0, 1]]
assert picked.frame_indices.tolist() == [1, 0, 1]
assert picked.present("charge").tolist() == [True, False, True]
assert [s.energy for s in picked] == [0.0, -1.5, 0.0]
windows = list(oxyz.iread_batch(source, record=RecordBatch[Sample], frames_per_batch=1))
assert [w.frame_indices.tolist() for w in windows] == [[0], [1]]
assert [w[0] for w in windows] == samples
```

Columns concatenate over atoms; metadata gains a frame axis. Float fields use
NaN as the default batch fill. Nullable integer, boolean and string fields need
an explicit kind-compatible `fill=` to bind a batch read, even if a particular
file happens to contain the key everywhere. Presence is per **frame**, including
for atom columns; a zero, NaN or empty atom array alone cannot establish absence.

In a single-record batch, `present(...)` tracks nullable fields only. A
non-nullable filled field reports all-true even where its value was synthesised.
For [union batches](mixed-datasets.md), member-specific fields also carry masks.
Required fields report all-true. Masks are read-only and survive selection.

For typed attribute access, declare every batch field in its batch form, with no
defaults:

```python title="Declare typed batch attributes"
class SampleBatch(RecordBatch[Sample]):
    species: list[str]
    positions: Array
    energy: Array
    charge: NDArray[np.int64]
    forces: Array


declared = oxyz.read_batch(source, record=SampleBatch)
assert declared.energy.tolist() == [-1.5, 0.0]
assert declared.charge.tolist() == [0, 0]
assert declared[0] == samples[0]
assert declared.forces is declared[Sample.forces]
```

Unit-step slices are views; stepped slices, position sequences and boolean masks
gather copies. `frame_indices` preserves file indices through reordering,
repetition and dropped frames, whereas integer batch indexing uses batch positions.
See [batching and streaming](batching-and-streaming.md) for layout and budgets.

## Physical units

An extxyz file carries no units: `energy=-1.0` could be in electronvolts or in
hartree. A field whose value type is a [quantype](https://pypi.org/project/quantype/)
quantity, such as `Meta[Energy[float, ASE]]`, is read as that quantity, and the
read must be told which units the file holds. There is no default convention; a
quantity field with no declared unit raises `SchemaError` before the file is
read. The `quantype` extra pins a supported quantype version; oxyz imports
quantype only for a record that annotates a field with it.

```sh
pip install "oxyz[quantype]"
```

```python title="Read one record class from files in different units"
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import oxyz
from oxyz import Column, Meta, Record
from quantype import Energy, Force, Length, u
from quantype.systems import ASE

type Array = NDArray[np.float64]


class Labelled(Record, units="ase"):
    species: Column[list[str]] = Column()
    positions: Column[Length[Array, ASE]] = Column("pos", width=3)
    forces: Column[Force[Array, ASE]] = Column(width=3)
    energy: Meta[Energy[float, ASE]] = Meta()


in_ev = Path("labelled-ev.extxyz")
in_ev.write_text(
    "2\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-27.211386245981\n"
    "H 0 0 0 0 0 0.5\nH 0 0 0.74 0 0 -0.5\n"
)
in_hartree = Path("labelled-ha.extxyz")
in_hartree.write_text(
    "2\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-1.0\n"
    "H 0 0 0 0 0 0.01\nH 0 0 1.4 0 0 -0.01\n"
)
ev = oxyz.read(in_ev, 0, record=Labelled)  # the class default, "ase"
ha = oxyz.read(in_hartree, 0, record=Labelled, units="atomic")
assert oxyz.read(in_ev, 0, record=Labelled, units=ASE) == ev
assert ev.energy.system is ASE and ha.energy.system is ASE
assert np.isclose(ha.energy.value, ev.energy.value)  # both in eV
assert ha.energy.magnitude(u.Ha) == -1.0
assert np.isclose(ha.positions.value[1, 2], 0.7408, atol=1e-4)  # Å
assert repr(ev.energy) == "Energy(-27.211386245981 eV, ASE)"
```

### Declare the file's units

Units describe the file, so they are declared where the file is described. A
unit system covers the whole file, and a field-level unit covers one key that
differs from it.

| Declaration | Covers | Precedence |
| --- | --- | --- |
| `unit=` on `Column`, `Meta`, `Cell` or `Matrix3`, or a quantype `Unit` in `Annotated`; `unit:` on a schema rule | One field | Beats any system; a schema rule must agree with the field |
| `units=` on the read; `units:` at the top of a schema | The file | Must agree with each other; replace the class default |
| `class R(Record, units=...)` | The dataset the record was written for | Used when nothing else names a system; inherited |

A field-level unit is a quantype `Unit` or a name or symbol quantype resolves
for the field's kind (`"hartree"`, `"Ha/a0"`). A field declares it once, with
`unit=` or in `Annotated`; giving both raises `TypeError` at class definition,
even when they agree. The `Annotated` holding it wraps the specifier,
`Annotated[Meta[Energy[float]], u.hartree]`; a unit anywhere inside the
specifier's brackets, `Meta[Annotated[Energy[float], u.hartree]]` or
`Meta[Energy[Annotated[float, u.hartree]]]`, raises `TypeError` rather than being
ignored. So does a subclass of a quantity class, such as
`class TaggedEnergy(Energy)`, since quantype builds `Energy` in its place. A
schema rule's `unit:` may repeat the field's unit; a different one raises
`SchemaError`. A system is a quantype `UnitSystem` class or a built-in system's
name: `"atomistic"`, `"ase"`, `"metal"`, `"real"`, `"si"`, `"cgs"` or
`"atomic"`. Names are lowercase and case-sensitive; a schema can name only a
built-in system. `units=` is accepted wherever `record=` is, and on
`R.from_frame` and `RecordBatch[R].from_batch`, which take no schema: a unit
given only in a schema rule cannot reach them. `units=` without `record=` raises
`ValueError`.

A unit name quantype cannot resolve, a unit of the wrong kind (another quantype
catalogue's `Energy` included), a field with no
unit, disagreeing field-level units, or union members declaring one field whose
class defaults differ when neither the read nor the schema names a system, raise
`SchemaError` naming the field. A member's default, or its lack of one, applies
only to the fields it declares. A read's `units=` that disagrees with the
schema's `units:` raises `SchemaError` naming both. An unknown system name
raises `ValueError` listing the built-in names, at class definition, when the
schema is built, or on the call. All of these are raised before the file is
opened; once a read has bound its record, it does not fail on units.

```python title="Override one field, or keep the file's unit"
class HartreeEnergy(Record, units="ase"):
    energy: Meta[Energy[float, ASE]] = Meta(unit="hartree")


class AsWritten(Record):
    energy: Meta[Energy[float]] = Meta()


assert oxyz.read(in_hartree, 0, record=HartreeEnergy).energy == ha.energy
kept = oxyz.read(in_hartree, 0, record=AsWritten, units="atomic")
assert repr(kept.energy) == "Energy(-1.0 Ha)"
assert kept.energy.magnitude() == -1.0
try:
    oxyz.read(in_hartree, 0, record=AsWritten)
except oxyz.SchemaError as error:
    assert error.name == "energy"
    assert str(error).startswith("AsWritten.energy: no unit declared")
else:
    raise AssertionError("a quantity field was read with no unit declared")
```

Quantities in a schema describe the file. A rule may carry `quantity` (the kind's
name, `Energy`) and `unit`; the top level may carry `units`. A record field
declared as a plain `float` ignores them and reads the number as written, and a
read without a record treats them as documentation. `R.spec()` writes each
quantity field's `quantity`, its `unit` where the field declares one, and `units`
from its argument or the class default, so a record can emit the schema its
dataset ships with:

```python title="Write the dataset's schema from the record"
written = Labelled.spec()
assert written.units == "ase"
assert written["energy"].quantity == "Energy"
assert written["energy"].unit is None
assert HartreeEnergy.spec()["energy"].unit == "hartree"
assert Labelled.spec(units="atomic").units == "atomic"
```

### What the annotation's system means

The annotation says what the code receives; the declarations say what the file
holds.

- `Energy[float]` has no system. The quantity keeps the file's unit and wraps
  the parsed number as it is. Read it with `.magnitude()`, or with
  `.magnitude(unit)` in another unit.
- `Energy[float, ASE]` holds its number in that system's unit for the kind,
  here electronvolts, and `.value` returns it. Where the file's unit is that
  unit, the parsed value is wrapped as it is; otherwise it is converted. A
  converted field displays in the system's unit, as an unconverted one does,
  so two records of one class print alike whatever their files held.

A field wraps the array the reader parsed where it can. A copy is made for a
conversion between units that differ, including an equal-valued unit under
another name; for an integer in the file promoted to a float field; and for a
unit quantype cannot store as given, such as an offset unit (`°C`) or a
dimensionless composed unit, which it stores in another unit. Ownership
otherwise follows the rest of the record: read-owned arrays are writable, and
`from_frame` and `from_batch` give read-only arrays.

In a batch, a quantity takes its batch form as other fields do:
`Energy[float, ASE]` becomes `Energy[NDArray[np.float64], ASE]`. Where a frame
lacked an optional quantity, its row is `None` and the batch holds the field's
fill, NaN by default. The stored value does not record absence: with `fill=0.0`,
an absent observation and a measured zero store the same number, so test
`batch.present(R.field)` rather than the values.

```python title="Read quantities as a batch"
labelled = oxyz.read_batch(in_hartree, record=RecordBatch[Labelled], units="atomic")
energies = labelled[Labelled.energy]
assert energies.system is ASE and energies.value.shape == (1,)
assert labelled[0] == ha


class LabelledBatch(RecordBatch[Labelled]):
    species: list[str]
    positions: Length[Array, ASE]
    forces: Force[Array, ASE]
    energy: Energy[Array, ASE]


assert oxyz.read_batch(in_ev, record=LabelledBatch).energy.value.tolist() == [
    ev.energy.value
]
```

Building a quantity takes a small, fixed time. A batch builds each quantity
field once; a frame-by-frame read builds it once per frame. Read bulk quantity
data with `read_batch` or `iread_batch`, and take individual records from the
batch where they are needed.

## Read restrictions and typing boundaries

- `read`/`iread` accept a record class or sibling-record union; batch readers
  accept its `RecordBatch[...]` form or a declared batch subclass.
- Do not pass `mode=` with `record=`: record reads always project.
- An accompanying `schema=` describes the dataset, not a second projection.
  Rules matching record keys must agree in kind and width/shape; integer rules
  may satisfy float fields unless the record is strict. Its frame rule applies;
  requiring `Lattice` needs a field that reads it. Rules for other keys are not
  applied, and schema fills/required flags do not replace record declarations.
- Under `conformance="warn"`, missing required fields and wrong-kind fields
  cause warnings and dropped records, not invalid typed values. A frame-rule
  violation warns but retains the frame. Selection still counts file frames;
  requesting a dropped frame by integer raises `IndexError`.
- `Sample.spec()` is useful for inspection but a plain read with that spec is
  not a record read: filling, warning/drop behaviour and batch missingness differ.
  A plain `Batch` has no per-frame presence history. `RecordBatch[Sample].from_batch`
  treats an existing key as present everywhere, an absent nullable key as absent
  everywhere; it cannot recover information already lost through filling.

## Typing limits

!!! warning "Static checking is narrower than runtime validation"

    Existing `ty` regression cases cover supported field values and class keys,
    `read`/`iread` return types, typed-key batch lookup, declared batch attributes
    and union rows. Generic `RecordBatch[R]` does not expose typed field
    attributes; use `batch[R.field]`. String-name lookup returns `Any`.
    Typed-key lookup of a quantity field keeps its kind and system:
    `batch[Labelled.energy]`, for `energy: Meta[Energy[float, ASE]]`, is
    `Energy[NDArray[np.float64], ASE]`. mypy accepts assigning a no-system
    field's batch value to a name declared with a system: for a record `R`
    with `free: Meta[Energy[float]]`, `n: Energy[Array, ASE] = batch[R.free]`,
    which ty, pyright and pyrefly reject.
    NumPy shape checks remain runtime checks. `ty` may accept an omitted
    default-form constructor field which runtime still requires. Runtime batch
    constructor keywords `present=` and `tags=` are not visible to the checker;
    `dataclasses.replace(batch, present=...)` is accepted. These are not promises
    of equivalent support across type checkers or of static validation of union
    compatibility.

## Implementation and regression ownership

The [API reference](../reference/api.md) routes the public surface. Implementation
owners are [`_record.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record.py)
(declarations, construction and frame conversion),
[`_record_fields.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record_fields.py)
(supported types and casts),
[`_record_bind.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record_bind.py)
(binding and read plans),
[`_record_batch.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record_batch.py)
(batch layout, indexing and masks),
[`_record_quantype.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record_quantype.py)
(quantity fields and unit resolution), and
[`_frames.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_frames.py)/
[`_batch.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_batch.py)
(reader integration).

Regression owners are
[`test_record.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record.py),
[`test_record_fields.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record_fields.py),
[`test_record_batch.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record_batch.py),
[`test_record_quantype.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record_quantype.py)
and [`test_record_typing.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record_typing.py).
Runtime examples do not establish static typing claims; retain the typing tests
when changing these contracts.

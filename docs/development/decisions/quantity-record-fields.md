# Quantity record fields

Status: Accepted.

## Contract

A record field whose value type is a quantype quantity, such as
`Meta[Energy[float, ASE]]` or `Column[Force[NDArray[np.float64]]]`, is read as
that quantity. Quantity fields are a family of record fields over the REAL field
they wrap, not a converter module: they share the record's binding, projection,
presence and batch machinery, and `Frame`, `Batch`, the plain readers and the
Rust core are unchanged.

Units are a property of the file. `units=` on a read and `units:` in a schema
name the file's unit system and must agree. A record class may carry a default
system, `class R(Record, units=...)`, for the dataset it was written for; it is
inherited, and either of the other two replaces it. A field-level unit, given as
`unit=` on the specifier, as a quantype `Unit` in `Annotated` or as `unit:` on a
schema rule, beats any system; where several are given they must agree. Kinds
are nominal, as in quantype: a quantity from an application catalogue that
quantype generated is a quantity field, and a unit from another catalogue is the
wrong kind even where the names match. There is
no default convention: a quantity field with no declared unit raises
`SchemaError`. Every unit error is raised at class definition, when a schema is
built, or when the record binds; always before the file is opened, so a read
never fails on units once it has started.

The annotation's system decides conversion. `Kind[V]` keeps the file's unit and
wraps the parsed value. `Kind[V, S]` holds its numbers in `S`'s unit for the
kind, converting only where the file's unit differs. A converted field carries
no display unit of its own: it shows in the system's unit, as an unconverted
field of the same annotation does. A copy is made for a conversion between units
that differ, including an equal-valued unit under another name; for an integer
promoted to float; and for a unit quantype cannot store as given, such as an
offset unit (`°C`) or a dimensionless composed unit, which it stores in another
unit. Which cast a field uses is chosen at binding.

Equality compares a system field's numbers in the system's unit. Without a
system, two quantities in one unit compare the numbers quantype stores, with no
conversion: two distinct lengths in nanometres can round to one value in
ångströms. Those numbers are in the kind's canonical unit for an offset or a
normalised unit, so a scalar built in `°C`, which keeps the magnitude it was
given, equals the batch row stored in kelvin that reads it back rounded. In
different units each side is read in the other's, as a conversion one way can
round where the other does not.
A quantity built in Python with a display unit prints in that unit, with its
magnitude, as quantype's own `repr` does.

`R.from_frame` and `RecordBatch[R].from_batch` take `units=` but no schema, so a
unit given only in a schema rule cannot reach them. In a union, a field takes
the class default of the members that declare it, and they must have the same
one, a member with none included, unless the read or the schema names a system.
A member's default is never lent to a field it does not declare. Members sharing
a quantity key must agree on its declared unit. A union's `spec()` writes the
default shared by the members declaring a quantity field. Typed-key lookup of a
quantity field, `batch[R.field]`, is typed through quantype's per-kind
`to_numpy()`, matched by a private protocol in oxyz, so oxyz holds no per-kind
overloads.

The `quantype` extra only pins a supported version. The core never imports
quantype: `import oxyz`, plain reads, plain records, `units=` on a plain record
and loading a schema that carries `quantity`, `unit` or `units` all leave it
unimported. It is imported when a record annotates a field with it, at which
point the user has already imported it.

Where the design was otherwise open, these choices hold:

- Schema validation of `quantity`, `unit` and `units` runs when a rule or spec
  is built, so a spec loaded from a file and one constructed in Python are
  checked in one place.
- `R.spec()` writes a declared unit by its name. A custom `Unit` whose name
  quantype resolves to another unit, or to none, cannot round-trip through a
  schema file, and `spec()` raises `ValueError` naming the field.
- A schema rule's `quantity` or `unit` on a key the record declares as a plain
  field is ignored. The schema describes the file; the record did not ask for a
  quantity.
- Unit system names are lowercase and case-sensitive in oxyz, although quantype's
  own lookup ignores case. The list of built-in names lives in the core, so a
  schema validates without quantype; a test on the quantype tier pins it to
  quantype's built-in systems.
- `units=` on a record without quantity fields is checked without importing
  quantype: a name against the built-in list, a class by its module and its
  bases' names. It then has no effect.
- Unit resolution is one function, used by binding and by `from_frame` and
  `from_batch`, and cached per record or union, `units` and schema, as binding
  is.

## Rationale and trade-offs

An extxyz file states numbers, not units, and datasets differ: one stores
electronvolts and ångström, another hartree and bohr. Declaring the units beside
the file, rather than in the record, lets one record class read both, and the
class default covers the common case of a record written for one dataset.
Refusing to guess a convention costs a declaration per dataset but prevents a
silent factor of 27 in an energy.

Keeping quantities inside records, rather than as a converter over frames, means
the record's static types carry the kind and system through reads, rows and
batches, and that presence, fills, unions and selections need no second
implementation. The cost is a wider field interface: the quantity field
overrides the REAL field's casts, checks, equality and display, and must keep
pace with any change to them.

Showing a converted field in the system's unit, with no display unit of its own,
means two records of one class print alike whatever their files held. Keeping
the file's numbers where no conversion is asked for keeps the common read free
of copies; offset units are the exception, as quantype cannot store their
numbers as given.

Wrapping each value costs time per field. The `real_data/mad_records` group of
`benchmarks/test_read.py` measures it on the MAD-1.5 dataset, selected with
`-k "records_mad or record_batch_mad"`; add `read_all_mad_full` for a plain
`oxyz.read` of the same file. In a local run, not among the published results, a
frame-by-frame read into quantity records took roughly 1.4 times as long as one
into plain records, and roughly twice as long as the plain read. A batch read
into quantity records was within noise of one into plain records, as a batch
wraps each field once. The documentation therefore recommends batches for bulk
quantity data.

quantype is optional, and the extra only pins its version: a user who annotates
a field with quantype has installed and imported it already.

## Evidence

- [`_record_quantype.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record_quantype.py)
  owns quantity fields, unit and system resolution and the version check.
- [`_record.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record.py),
  [`_record_bind.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_record_bind.py)
  and [`_schema_spec.py`](https://github.com/theochemtheo/oxyz/blob/main/src/oxyz/_schema_spec.py)
  own declarations, binding and the schema's `quantity`, `unit` and `units`.
- [`test_record_quantype.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record_quantype.py)
  checks fields against quantities built by quantype, copies, resolution order
  and errors, batches and unions.
- [`test_optional_deps.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_optional_deps.py)
  and [`test_record_typing.py`](https://github.com/theochemtheo/oxyz/blob/main/tests/test_record_typing.py)
  guard the lazy import and the static types.
- [`benchmarks/test_read.py`](https://github.com/theochemtheo/oxyz/blob/main/benchmarks/test_read.py)
  holds the record and quantity-record reads.

See [typed records and unions](typed-records-and-unions.md) for the record
contract these fields extend, and
[optional output targets](optional-output-targets.md) for the extras convention.

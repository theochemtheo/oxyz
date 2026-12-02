# Changelog

All notable changes to oxyz are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Record fields annotated with a [quantype](https://pypi.org/project/quantype/)
  quantity, such as `Meta[Energy[float, ASE]]` or
  `Column[Force[NDArray[np.float64]]]`, are read as that quantity, in records
  and in record batches. Install with `pip install "oxyz[quantype]"`. As extxyz
  files carry no units, the file's units are declared: `units=` on `read`,
  `iread`, `read_batch`, `iread_batch`, `Record.from_frame` and
  `RecordBatch.from_batch`, or as a record class keyword
  (`class Sample(Record, units="ase")`), and `unit=` on `Column`, `Meta`, `Cell`
  and `Matrix3` for a single field. A field whose annotation names a unit system
  is converted to it where the file's units differ; one that names none keeps
  the file's unit. There is no default convention: a quantity field with no
  declared unit raises `SchemaError` before the file is read. See
  [physical units](https://github.com/theochemtheo/oxyz/blob/main/docs/guides/typed-records.md#physical-units).
  ([#78](https://github.com/theochemtheo/oxyz/pull/78))
- Schemas carry `units`, a built-in unit system's name, and REAL rules carry
  `quantity` and `unit`. Loading such a schema does not need quantype; a plain
  read leaves its values as written. `Record.spec()` and `RecordBatch.spec()`
  write them, and take `units=`.
  ([#78](https://github.com/theochemtheo/oxyz/pull/78))
- Typed-key lookup of a quantity field in a record batch is statically typed as
  the field's batch form: `batch[Sample.energy]` for `Meta[Energy[float, ASE]]`
  is `Energy[NDArray[np.float64], ASE]`.
  ([#78](https://github.com/theochemtheo/oxyz/pull/78))
- `oxyz.write` and `oxyz.Writer` accept a writable stream in place of a path,
  such as `io.StringIO`, `io.BytesIO` or an open file. A text stream receives
  `str`, including a duck-typed one with a text `mode` or, lacking a `mode`,
  an `encoding`, and any other stream `bytes`; `compression="gzip"` works on a binary
  stream. oxyz flushes the stream but never closes it. Archives need a path,
  and `append=True` is rejected.
  ([#76](https://github.com/theochemtheo/oxyz/pull/76), [#77](https://github.com/theochemtheo/oxyz/pull/77))
- Free-threaded CPython 3.15 (`3.15t`) support. From 3.15, each platform has
  one wheel built on the stable ABI for free-threaded builds (`abi3t`,
  [PEP 803](https://peps.python.org/pep-0803/)), which serves 3.15, `3.15t`
  and later versions alike. CI tests 3.15 and `3.15t` without the `torch-sim`
  extra, whose dependencies publish no 3.15 wheels yet.
  ([#82](https://github.com/theochemtheo/oxyz/pull/82))
- When union members disagree on a shared key, the error shows a quantity
  field's kind, system and declared unit beside its extxyz type.
  ([#78](https://github.com/theochemtheo/oxyz/pull/78))

### Performance

- On Python 3.15, `import oxyz` defers its submodules and NumPy until the
  first use of a name, via `__lazy_modules__`: about 50 ms less on an M-series
  Mac. `oxyz --help` no longer loads NumPy, and reads and writes no longer
  load PyYAML, `tomllib`, `json` or `html`. `oxyz.ase`, `oxyz.metatomic` and
  `oxyz.torch_sim` check their dependencies are installed but load them on
  first use: `import oxyz.ase` is about 190 ms faster. If the extension module
  or an installed dependency fails to load, the error now appears at that
  first use; a missing dependency still raises at import with the install
  hint. Earlier Pythons import eagerly as before.
  ([#72](https://github.com/theochemtheo/oxyz/pull/72))

### Fixed

- Passing `oxyz.write` or `oxyz.Writer` an argument that is neither a path nor
  a stream raises `TypeError`. It used to create a file named after the
  argument's `str()`, so `42` wrote a file named `42`.
  ([#76](https://github.com/theochemtheo/oxyz/pull/76))
- Schema files are read and written as UTF-8 on every platform. `SchemaSpec`
  `from_file`/`to_file` and `oxyz scan --emit-schema`/`oxyz freeze` used the
  locale encoding, so on Windows a YAML schema naming a non-ASCII field could
  fail to write, or be misread on another platform.
  ([#75](https://github.com/theochemtheo/oxyz/pull/75))
- `typing.get_type_hints` resolves the annotations of oxyz's public functions,
  classes and methods, inherited ones included, and of the `oxyz.ase`,
  `oxyz.metatomic` and `oxyz.torch_sim` readers. It raised `NameError` for
  most of them, `read` included. Resolving them imports no optional package.
  A type alias in a hint, such as the `SchemaSpec` that `Schema.to_spec`
  returns, imports its module when its `__value__` is read, so an alias for
  an optional package's type expands once that package is installed.
  ([#79](https://github.com/theochemtheo/oxyz/pull/79), [#78](https://github.com/theochemtheo/oxyz/pull/78))

## [1.5.0] - 2026-11-27

### Added

- Free-threaded CPython 3.14 (`3.14t`) support: wheels for every platform, and
  importing oxyz leaves the GIL disabled. Separate threads may read and write
  concurrently; each iterator and `Writer` belongs to one thread at a time.
  ([#64](https://github.com/theochemtheo/oxyz/pull/64))

### Performance

- Gzip reads are ~13–27% faster and gzip writes 1.7× faster in parallel and
  3.5× faster serial, on the `read_gzip` and `write_gzip` benchmarks. Deflate
  now uses zlib-rs instead of miniz_oxide, and the serial writer no longer
  feeds the compressor one token at a time. Compressed bytes differ from
  earlier releases: within 1% in size at the default level, while level 1 is
  faster but larger (about 40% on the benchmark trajectories), as in zlib.
  Serial, parallel and batched writes still produce identical bytes.
  ([#68](https://github.com/theochemtheo/oxyz/pull/68))

### Fixed

- Comparing two `Schema` or `FrameIndex` objects with `==` no longer raises
  `ValueError` for a file of more than one frame, and `FrameIndex` volumes
  that are NaN now compare equal. Both are unhashable, as `Frame` is.
  ([#65](https://github.com/theochemtheo/oxyz/pull/65))

### Internal

- PyO3 0.30 and rust-numpy 0.30.
  ([#66](https://github.com/theochemtheo/oxyz/pull/66))
- zip 9, ruzstd 0.9, compact_str 0.10 and criterion 0.8, with the rest of
  the lockfile refreshed. `oxyz-core` now needs Rust 1.89.
  ([#67](https://github.com/theochemtheo/oxyz/pull/67))

## [1.4.0] - 2026-11-18

### Added

- Typed records: declare a `Record` and read frames with `record=` on `read`
  and `iread`, or batches as `RecordBatch[R]` on `read_batch` and
  `iread_batch`. Fields are statically typed, optional fields batch as filled
  arrays with `batch.present(...)`.
  ([#55](https://github.com/theochemtheo/oxyz/pull/55))
- Unions of records: `record=A | B` reads each frame as the member whose fields
  it carries; `RecordBatch[A | B]` holds every member's fields densely, with
  `members`, `tags` and `where()`.
  ([#58](https://github.com/theochemtheo/oxyz/pull/58))
- Schema rules take `absent: omit`: under project mode an absent optional
  field is left out of the frame instead of filled. Its type is exported as
  `oxyz.Absent`. ([#55](https://github.com/theochemtheo/oxyz/pull/55))
- Executable README, guide and source-docstring examples checked by default with
  pytest, covering schemas, typed records, compressed/remote sources, converters
  and command-line workflows, with a local preview and guarded GitHub Pages
  deployment. ([#60](https://github.com/theochemtheo/oxyz/pull/60))
- Portable repository skills for API selection, development and execution, with
  a local smoke tour covering typed records, union batches and optional converters.
  ([#60](https://github.com/theochemtheo/oxyz/pull/60))
- Performance documentation with real-dataset and scaling figures, corresponding
  benchmark tables and an archived measurement snapshot for regeneration.
  ([#60](https://github.com/theochemtheo/oxyz/pull/60))

### Changed

- Projection promotes an integer value to float for a REAL rule, so an
  integer-valued `Lattice` no longer fails a project-mode schema; an integer
  above 2^53 loses precision in the conversion. Validate mode is unchanged.
  ([#55](https://github.com/theochemtheo/oxyz/pull/55))

### Fixed

- Constructed union batches default presence masks from each frame's tagged
  member. ([#59](https://github.com/theochemtheo/oxyz/pull/59))
- Union batch reads report projection errors and unmatched frames in requested
  frame order, independent of batch size.
  ([#59](https://github.com/theochemtheo/oxyz/pull/59))
- Documentation examples collect correctly when the checkout path contains a
  symbolic link. ([#60](https://github.com/theochemtheo/oxyz/pull/60))
- Record fields named `cls` or `self` work in conversions, batch construction
  and indexing. ([#55](https://github.com/theochemtheo/oxyz/pull/55))
- Batches with unsigned offsets support per-atom frame ids and reordered gathers.
  ([#55](https://github.com/theochemtheo/oxyz/pull/55))
- Batch assembly errors report the source file's frame index, including selected
  frames and later streaming batches.
  ([#55](https://github.com/theochemtheo/oxyz/pull/55))

### Internal

- ty floor raised to 0.0.100.
  ([#55](https://github.com/theochemtheo/oxyz/pull/55))
- Benchmark plots use website fonts, call-expression labels and output-matched
  comparisons, with compact measurement provenance. The published snapshot
  covers MAD full reads and dataset-size scaling.
  ([#60](https://github.com/theochemtheo/oxyz/pull/60))
- Benchmark comparisons pin extxyz 0.4.6 and ase-extxyz 0.1.2.
  ([#60](https://github.com/theochemtheo/oxyz/pull/60))

## [1.3.1] - 2026-11-13

### Security

- Releases upload per-file SLSA provenance and publish attestations to PyPI.
  Signing is isolated from read-only builds, and publishing credentials are
  isolated from project scripts and GitHub Release permissions.
  ([#56](https://github.com/theochemtheo/oxyz/pull/56))
- The PyPI environment accepts only `v*` tags; release-tag creation, updates,
  and deletion are restricted to the repository owner.
  ([#56](https://github.com/theochemtheo/oxyz/pull/56))

## [1.3.0] - 2026-11-06

### Added

- `member="*"` reads every extxyz entry of a `.zip`/`.tar`/`.tar.gz`/`.tar.zst`
  as one stream, on every reader. The CLI spells it `--all-members`.
  ([#52](https://github.com/theochemtheo/oxyz/pull/52))

### Fixed

- macOS resource forks (`__MACOSX/`, `._*`) no longer count as extxyz members, so
  a Finder-zipped archive holding one `.xyz` reads without `member=`.
  ([#52](https://github.com/theochemtheo/oxyz/pull/52))
- Errors listing archive members show the first ten and a count, instead of
  every name. ([#52](https://github.com/theochemtheo/oxyz/pull/52))

### Internal

- `rust-toolchain` re-pinned to the current tip of `stable`.
  ([#52](https://github.com/theochemtheo/oxyz/pull/52))

## [1.2.1] - 2026-10-13

### Added

- Python 3.15 support. `oxyz.torch_sim` is untested on 3.15, as h5py and
  numexpr publish no cp315 wheels yet.
  ([#49](https://github.com/theochemtheo/oxyz/pull/49))

### Internal

- uv pinned to 0.13.0. ([#49](https://github.com/theochemtheo/oxyz/pull/49))
- torch comes from PyTorch's CPU index on macOS too, the only source of cp315
  wheels. ([#49](https://github.com/theochemtheo/oxyz/pull/49))
- Lockfile: torch 2.14.1 and its dependants, scipy 1.18.1.
  ([#49](https://github.com/theochemtheo/oxyz/pull/49))
- `rust-toolchain` re-pinned to the current tip of `stable`.
  ([#49](https://github.com/theochemtheo/oxyz/pull/49))
- The CI zizmor job runs `scripts/zizmor.sh`, so it and the pre-push hook
  share one zizmor version, now 1.30.1.
  ([#50](https://github.com/theochemtheo/oxyz/pull/50))
- Comments and docstrings cut back to what the code cannot say, following a
  rule now in `AGENTS.md`. ([#50](https://github.com/theochemtheo/oxyz/pull/50))

## [1.2.0] - 2026-10-03

### Added

- `Frame` derived accessors: `frame.positions`, `frame.numbers`,
  `frame.symbols`, `frame.cell`, and `frame.pbc` resolve the well-known fields
  from the untouched `columns`/`metadata` dicts on each access — `cell` is the
  3x3 ASE-convention cell from the flat Fortran-order `Lattice`, `pbc` defaults
  to `Lattice` presence. Nothing is cached and nothing stored is rewritten.
  ([#42](https://github.com/theochemtheo/oxyz/pull/42))
- Lookup by name across columns and metadata: `frame["pos"]` and
  `frame["energy"]` both work, as do `name in frame`, `frame.get(name,
  default)`, `frame.keys()`, and so `dict(frame)`. The value returned is the
  stored one, not a copy. `Batch`, `Schema` (returning the `ColumnSchema` or
  `MetadataSchema`) and `SchemaSpec` (returning the rule declared under that
  exact name) behave the same. A name that is both a column and a metadata key
  raises the new `oxyz.AmbiguousNameError` (an `OxyzError`, deliberately not a
  `KeyError`) rather than picking one. None of these is a `Mapping`: `Frame`,
  `Schema` and `SchemaSpec` have no `len()` and cannot be iterated (a `Batch`
  iterates its frames, below), so numpy keeps a list of frames as frames —
  `rng.choice(frames, k)` and `np.array(frames, dtype=object)` still work.
  ([#45](https://github.com/theochemtheo/oxyz/pull/45))
- `Batch` is a sequence of its frames. `len(batch)` is `n_frames` and
  iterating yields each `Frame`. Indexing follows numpy: `batch[i]` is a
  `Frame` whose numeric arrays are views onto the batch, `batch[a:b]` is a
  `Batch` of views with `offsets` rebased, and a step slice, a list or array
  of positions, or a boolean mask over frames (`batch[batch["energy"] < 0]`)
  gathers a new `Batch`, a copy, keeping `frame_indices` as file provenance.
  String columns are lists and so are copied; scalar metadata comes out as the
  Python value `oxyz.read` gives, so `batch[i]` equals the frame read from the
  file, dtype for dtype. Being iterable, a batch can be passed straight to
  `oxyz.write` and `Writer.write`.
  ([#46](https://github.com/theochemtheo/oxyz/pull/46))
- Notebook rendering: `Frame`, `Batch`, `Schema`, `SchemaSpec` and `FrameIndex`
  have a `_repr_html_`, so Jupyter shows them as tables — one row per column
  or metadata key with its dtype, shape and a preview of values; the schema
  report, a spec's rules, and a scan's atom-count and volume statistics as
  tables of their own. Previews are bounded: the first 3 rows of an array,
  arrays in full up to 12 elements, every cell cut at 80 characters, floats to
  4 decimal places formatted independently of numpy's global print options.
  The markup carries no styles or scripts, so the notebook's theme applies, and
  every name and value is escaped.
  ([#47](https://github.com/theochemtheo/oxyz/pull/47))
- `SchemaSpec.rule_for(name, axis=None)`: the rule validation would apply to a
  field of that name — its literal rule, else the first matching glob or regex
  in declaration order — or `None`.
  ([#45](https://github.com/theochemtheo/oxyz/pull/45))
- `oxyz.FieldError` (an `OxyzError`, so still a `ValueError`): a well-known
  field is absent, or present in a shape or type it cannot hold. Raised by the
  new accessors — including when the field is present but will not coerce, so
  a `Z:S:1` string column reports a `FieldError` rather than numpy's `invalid
  literal for int()` — and by `oxyz.write` (see Fixed).
  ([#42](https://github.com/theochemtheo/oxyz/pull/42))

### Fixed

- `oxyz.write` and `Writer.write` check every column's row count against the
  frame's `n_atoms`, raising `oxyz.FieldError` on a mismatch. A hand-built
  short column used to panic inside the Rust encoder, and a long one silently
  dropped atoms. A 0-D column counts as the one row the encoder writes from it,
  so the scalar-width-1 form stays legal for a single-atom frame.
  ([#42](https://github.com/theochemtheo/oxyz/pull/42))

### Changed

- Every public object has a one-line `repr` that prints no data, so its length
  depends on how many names an object carries rather than how many atoms or
  frames. Objects that hold data — `Frame`, `Batch`, `SimStateSource`,
  `SystemSource` — describe values by numpy dtype and shape
  (`'pos': float64[96, 3]`); `Schema` and `SchemaSpec` describe a file in the
  extxyz letters of `Properties=` (`'pos': R:3`, `'stress': R[3, 3]`), joining
  drifting variants with `|` and marking an entry some frames lack, or an
  optional rule, with `?`. Multi-frame objects show their atom-count range,
  `n_atoms=lo..hi`. `FrameIndex` no longer prints its offset arrays; `Writer`
  shows its path, non-default options, `frames_written`, and whether it is
  closed; the schema rules and `Violation` omit fields left at their defaults;
  `Kind` is `Kind.REAL`. `str(schema)` is still the multi-line report.
  ([#42](https://github.com/theochemtheo/oxyz/pull/42), [#44](https://github.com/theochemtheo/oxyz/pull/44))
- A schema violation on a 2-D metadata rule now states the expected shape in
  full (`R[3, 3]`, formerly `R[3]`).
  ([#44](https://github.com/theochemtheo/oxyz/pull/44))

### Internal

- The well-known-field resolution the converters each carried is now one layer:
  `oxyz._convert` owns `positions`/`numbers`/`symbols`/`cell`/`pbc` over the
  plain dicts, and `oxyz.metatomic` consumes it instead of its own
  `_cell_and_pbc` body. `numbers` and `MissingSpeciesError` move out of
  `oxyz._torch`, which imports torch eagerly and so could not back
  `Frame.numbers`. `oxyz.ase` keeps its own routing loop (ASE-table parity),
  and `oxyz.torch_sim` keeps its batched, column-vector cell.
  ([#42](https://github.com/theochemtheo/oxyz/pull/42))
- New `oxyz._summary`: the shape-only repr and the NaN-equal, order-insensitive
  value comparison `Frame` and `Batch` share.
  ([#42](https://github.com/theochemtheo/oxyz/pull/42))
- `pytest`/`pytest-cov` and `boto3`/`moto` move out of the `dev` group into new
  `test` and `s3-test` groups, which `dev` includes. A plain `uv sync` resolves
  to exactly what it did before; the split exists so CI can build a partial
  environment. The optional dependencies themselves need no group — the tiers
  install the published `ase`/`s3` extras, the way a user would.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))
- The tier jobs install a single wheel built once by a new `build-wheel` job
  rather than building their own, so they need no Rust toolchain and exercise the
  same abi3 artifact a user installs.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))
- A `test-gate` fan-in job, mirroring `wheels-gate`, is now the one status check
  the branch ruleset needs from this workflow. With matrix contexts named
  directly, every reshape had to be mirrored by hand in the ruleset — and got it
  wrong in both directions, stranding required checks that would never report
  again and adding new ones unprotected.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))
- Coverage is unchanged and still measured only on the full dependency set; the
  tiers never pass `--cov`, since a partial run is not a coverage figure.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))
- uv pinned to 0.12.17, in `pyproject.toml` and every `setup-uv` step. The
  lockfile is unchanged under it.
  ([#43](https://github.com/theochemtheo/oxyz/pull/43))
- Every workflow action re-pinned to its latest release, `rust-toolchain` to the
  current tip of `stable`, and zizmor to 1.30.1. The two `download-artifact`
  pins, which had drifted to different majors, now agree.
  ([#43](https://github.com/theochemtheo/oxyz/pull/43))
- Three skip guards did not guard. `tests/test_errors.py` tested
  `find_spec("metatomic.torch")`, which imports the parent package and so raises
  `ModuleNotFoundError` when `metatomic` is absent instead of returning `None` —
  aborting collection of the module rather than skipping one test.
  `tests/test_compressed.py` used `importorskip("oxyz.ase")`, which stopped
  skipping when pytest 9.1 narrowed the default `exc_type` to
  `ModuleNotFoundError`: `oxyz.ase` imports fine and raises a plain
  `ImportError` carrying its install hint, so pytest now propagates it as a
  failure. Both are within the project's declared `pytest>=9.0.3` range. The ty
  canary asserted `ty` was on `PATH` rather than skipping without it. None of
  these were visible in CI, because every job installed every dependency.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))
- Tests for the optional targets' import guards: that a missing dependency
  raises `ImportError` naming both the module and the extra to install, and
  chains the original cause. The imports are blocked in-process, so these run —
  and are measured by coverage — whether or not the optional dependency is
  installed, and the guard branches are no longer dead lines in the report.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))
- CI runs the test suite on **deliberately incomplete dependency
  environments**: `base` (no optional dependencies), `ase`, and `s3`, pinned to
  3.12, the abi3 floor, plus `base` on the newest supported interpreter as a
  forward-compatibility check on the single `cp312-abi3` wheel. A tier canary
  keyed on `OXYZ_TEST_TIER` asserts the environment is the one CI declared, so a
  tier that installs too much, or a guard that skips for the wrong reason, fails
  instead of passing over nothing. The `python` and `coverage` jobs declare
  `full` and are asserted the same way.
  ([#41](https://github.com/theochemtheo/oxyz/pull/41))

## [1.1.0] - 2026-07-29

### Added

- Read straight from the HuggingFace Hub with `hf://` URLs, on every entry point
  that already took a remote URL — `read`, `iread`, `scan`, `infer_schema`, the
  batch readers, and the `oxyz.ase`/`oxyz.metatomic`/`oxyz.torch_sim` targets:
  `oxyz.read("hf://datasets/owner/repo/data/train.extxyz")`. The path grammar is
  `hf://[datasets|spaces|models/]owner/repo[@revision]/path`, defaulting to a
  model repo on the default branch. A URL copied from the browser is accepted as
  well: the `blob` page it names is rewritten to the raw-bytes endpoint, so it
  yields the file rather than markup. Only `huggingface.co` and `hf.co` URLs are
  claimed — `http(s)` in general is still not a supported scheme. Gated and
  private repos authenticate with `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`), or
  an explicit `storage_options` header, which takes precedence. Needs the
  existing `oxyz[s3]` extra; no new dependency.
  ([#38](https://github.com/theochemtheo/oxyz/pull/38))
- Read zstd-compressed tars (`.tar.zst`, `.tzst`), locally and from object
  storage. Datasets shipped this way — the ELEMENTA release among them — were
  previously unreadable: the extension matched the plain `.zst` rule, so the
  tar headers reached the parser and surfaced as an atom-count error.
  ([#37](https://github.com/theochemtheo/oxyz/pull/37))
- All three tar codecs are now selectable through `compression=` for reading
  (`"tar"`, `"tar.gz"`, `"tar.zst"`), and through `--compression` on `oxyz scan`,
  `check`, and `freeze`; writing still accepts only `tar` and `tar.gz`. A tar
  carries no magic bytes, so one under an unrecognised name previously could not
  be read at all. ([#37](https://github.com/theochemtheo/oxyz/pull/37))

### Internal

- Bumped the developer toolchain: uv 0.12.0, ruff 0.16, ty 0.0.64, rumdl 0.2.45,
  prek 0.4.11. uv is now pinned exactly, in both `pyproject.toml` and every
  `setup-uv` step, so CI cannot float off the version the lockfile was written
  by. ([#36](https://github.com/theochemtheo/oxyz/pull/36))
- The `ruff` selection is `select = ["ALL"]` with documented opt-outs, in place
  of a hand-picked list: each exclusion now carries its reason, and a new
  release's rules arrive evaluated rather than unnoticed. No change to the
  shipped behaviour. ([#36](https://github.com/theochemtheo/oxyz/pull/36))

## [1.0.0] - 2026-07-20

### Added

- Schema **projection**: set `mode="project"` on a `SchemaSpec` (or per call)
  to reshape every frame to a declared fixed schema — undeclared fields dropped,
  absent optionals filled — making a mixed-schema file batchable. Available on
  the frame readers (`read`, `iread`), the batch readers, and the
  `oxyz.ase`/`oxyz.metatomic`/`oxyz.torch_sim` output targets, all via
  `schema=`/`mode=`/`conformance=`.
  REAL columns fill `NaN` by default; other kinds take an explicit per-field
  `fill`. `SchemaSpec.freeze(path)` expands pattern rules into a project-ready
  schema, exposed on the CLI as `oxyz freeze` and `scan --emit-schema
  --project`. The batch readers (`read_batch`, `iread_batch`) now also accept
  `schema=`/`conformance=`. Validate-mode behaviour is unchanged.
  ([#24](https://github.com/theochemtheo/oxyz/pull/24))
- `oxyz.metatomic` and `oxyz.torch_sim` `read`/`iread` and their
  `SystemSource`/`SimStateSource` gain `storage_options=`, so reading from an
  S3-compatible URL works from every output target, as it already did for
  `oxyz.ase` and the native readers.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `oxyz.ase.read` gains `threads=` to tune the parallel parse of an eager read
  (as the native and `oxyz.metatomic` readers already had); `None` uses all
  cores, `1` is serial. `oxyz.ase.iread` streams and takes no `threads`.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `oxyz.OxyzError`, a common base (itself a `ValueError`) for every error the
  package raises: `ParseError`, `SchemaError`, and the converters' `ToAseError`,
  `FromAtomsError`, `ToSystemError`, `ToSimStateError` all subclass it, so
  `except oxyz.OxyzError` catches oxyz's errors as a group while
  `except ValueError` keeps working.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- Export the `Mode` (`"validate"`/`"project"`) and `Writable`
  (`Frame | ase.Atoms`, the `write` input) type aliases from `oxyz`, for parity
  with the already-exported `Conformance`, `Compression`, and `MemoryScaling`.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `SchemaSpec` gains `from_json` and `to_file`, so every serialisation format
  now has a matching `from_`/`to_` pair (`dict`, `json`, `yaml`, `file`).
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `oxyz check --conformance` accepts `warn`, matching the Python API's
  conformance levels; like `strict` it reports extra columns/keys.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- Comment-line metadata now types **2-D arrays** (`key=[[1,2],[3,4]]`) as
  shaped arrays, surfaced in Python as 2-D numpy arrays.
  ([#29](https://github.com/theochemtheo/oxyz/pull/29))
- A committed **MAD-1.5** r²SCAN sample (`tests/data/mad_r2scan_sample.extxyz`)
  in the test corpus, guarding that real, chemically diverse data — 98 elements
  across molecules, clusters, bulk, surfaces and low-dimensional structures,
  drawn from a 102-element dataset — parses.
  ([#31](https://github.com/theochemtheo/oxyz/pull/31))
- An [`examples/`](https://github.com/theochemtheo/oxyz/tree/main/examples)
  directory of runnable, self-contained snippets —
  scanning and schema inference, reading to numpy, atom-budgeted batching,
  schema projection, the ASE drop-in, the PyTorch targets, and a write
  round-trip — each executed in CI against a committed sample.
  ([#34](https://github.com/theochemtheo/oxyz/pull/34))
- `AGENTS.md`: a tool-agnostic onboarding guide for coding agents — repo map,
  the `uv` build/test commands, the TDD loop, and the pre-PR gates.
  ([#34](https://github.com/theochemtheo/oxyz/pull/34))

### Performance

- Faster whole-file reads, most of all on many-small-frame corpora. Profiling
  found the parse allocation-bound — a heap allocation for every species symbol,
  metadata key, and short value — which the system allocator serialised, capping
  parallel scaling. Storing those short strings inline (they are almost always
  ≤24 bytes) and no longer allocating a string for metadata values that are only
  read cuts allocations by roughly a third. The internal parser and binding
  changed; the API and output are unchanged. On the reference corpus fixture the
  core read is ~28% faster serial and ~42% faster on 12 threads (thread scaling
  2.7×→3.3×); end-to-end `oxyz.read` is ~17–19% faster. See
  [benchmarks/RESULTS.md](https://github.com/theochemtheo/oxyz/blob/main/benchmarks/RESULTS.md).
  ([#26](https://github.com/theochemtheo/oxyz/pull/26))

### Dependencies

- Added `compact_str` (pure Rust, no C toolchain) for the inline short-string
  storage above. ([#26](https://github.com/theochemtheo/oxyz/pull/26))

### Changed

- The native frame readers are unified under `read` and `iread`. Both take an
  `index` selection — an int (one `Frame`), a slice or slice-string like
  `"1:10:2"`, or a sequence of non-negative ints (a list, in order); the default
  `":"` reads every frame. `read_frames` becomes `read`, `iter_frames` becomes
  `iread`, and the selection that previously needed separate helpers is now a
  parameter. Selecting a single frame with a schema (`read(path, 0, schema=...)`)
  validates the whole file before indexing, consistent with `oxyz.ase.read`.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- The streaming batch reader `iter_batches` becomes `iread_batch`, so
  `read`/`iread` and `read_batch`/`iread_batch` share one rule: `read`
  materialises, `iread` streams.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `MetadataRule`'s identifier field is renamed from `name` to `key`, matching
  `MetadataSchema.key` and the metadata `key=` used elsewhere; `ColumnRule`
  keeps `name`. The YAML/JSON schema format is unchanged (the identifier is the
  mapping key either way). ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `ParseError` now locates every parse error structurally. `line_number` is
  renamed to `line` (matching `Violation.line`), and `column` is the 1-based
  character column of the offending token within its line — previously it held
  the offending data column's *name*. `frame_index`, `line`, and `column` are
  populated wherever the parser can pin each down, so a malformed file can be
  located without parsing the message string; the messages themselves now name
  the expected input, not only the fault.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25), [#28](https://github.com/theochemtheo/oxyz/pull/28))
- Comment-line value parsing now conforms to the libAtoms/extxyz key-value
  grammar: brace-wrapped scalars and arrays (`{3}`, `{1 2 3}`), quoted arrays
  with embedded separators (`[ "a, b", "c]" ]`), lowercase `t`/`f` booleans,
  and Fortran `d`/`D` float exponents (`-12.0d0`) are accepted; malformed
  values — trailing/leading commas in arrays (`[1,2,]`), ragged 2-D arrays,
  unbalanced brackets — are now rejected with a located error rather than
  silently kept as strings. A bare (unquoted) value containing `=`, `"`, `,`,
  `[`, `]`, `{`, `}`, or `\` is likewise rejected; quoting the value still
  permits any of them. ([#29](https://github.com/theochemtheo/oxyz/pull/29))
- `Frame.to_ase()` is renamed to `Frame.to_atoms()`, matching the
  `oxyz.ase.to_atoms` function it delegates to.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `SchemaSpec.from_yaml_text` is renamed to `SchemaSpec.from_yaml`, pairing with
  `to_yaml` (see also the new `from_json`/`to_file` under Added).
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- `read_batch`'s `indices=` parameter becomes `index=`, taking `read`'s full
  selection grammar (`":"`, an int, a slice or slice string, or a sequence);
  the default `":"` reads the whole file, as `indices=None` did.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))
- Restructured the README into an onboarding arc — a quickstart front door
  (install → first read → schema check), the beyond-ASE differences promoted
  ahead of the compatibility detail, and the PyTorch targets grouped. Content
  is reorganised rather than removed, bar the out-of-date Roadmap section, which
  is dropped. ([#34](https://github.com/theochemtheo/oxyz/pull/34))
- Docstrings across the public surface completed to the numpy convention and
  enforced going forward: `ruff` (pydocstyle `D`) checks formatting on every
  docstring in `src/oxyz` and presence on the public-path modules; a new
  `tests/test_public_docstrings.py` checks presence on the rest of the
  re-exported `oxyz.__all__` surface and the `oxyz.ase`/`oxyz.metatomic`/
  `oxyz.torch_sim` entry points, which ruff cannot see (their definitions
  live in underscore-prefixed modules).
  ([#34](https://github.com/theochemtheo/oxyz/pull/34))

### Removed

- `read_first` — use `read(path, 0)`. The never-public `read_frames_sliced`
  helper is absorbed into `read`'s slice handling.
  ([#25](https://github.com/theochemtheo/oxyz/pull/25))

### Fixed

- A parse error on an atom value now reports the column of the exact
  offending cell, not the first cell of its column. A bad value in the 2nd or
  3rd cell of a multi-width column (e.g. `pos:R:3`) previously pointed at the
  column's first cell instead of the cell that actually failed to parse.
  ([#30](https://github.com/theochemtheo/oxyz/pull/30))

### Internal

- Hardened the CI and release workflows: every GitHub Action is pinned to a
  commit SHA, jobs run with minimal per-job permissions, checkouts set
  `persist-credentials: false`, a `zizmor` gate audits the workflows, and the
  PyPI publish environment now requires approval.
  ([#22](https://github.com/theochemtheo/oxyz/pull/22))
- Widened the `ruff` lint selection.
  ([#21](https://github.com/theochemtheo/oxyz/pull/21))
- Refreshed the locked Python dependencies (numpy 2.5, ASE 3.29, and the dev
  and CI toolchain); a `tolist` call was reordered to satisfy numpy 2.5's
  stricter array stubs, with no change in behaviour.
  ([#23](https://github.com/theochemtheo/oxyz/pull/23))
- Refreshed the locked Rust dependencies; the `ndarray` pin moves to 0.17 to
  stay unified with the version the `numpy` crate builds against.
  ([#23](https://github.com/theochemtheo/oxyz/pull/23))
- Benchmarks now cover the full MAD-1.5 r²SCAN training set (303.5 MiB,
  180,184 frames) alongside the generated fixtures; see
  [benchmarks/RESULTS.md](https://github.com/theochemtheo/oxyz/blob/main/benchmarks/RESULTS.md).
  ([#33](https://github.com/theochemtheo/oxyz/pull/33))

## [0.5.0] - 2026-07-03

### Added

- Schema-aware reading: pass `schema=` (a `SchemaSpec` or a path to a
  `.json`/`.yaml`/`.toml` file) and `conformance=` (`"strict"`, `"required"`,
  or `"warn"`) to `read_frames`, `read_first`, `read_frames_sliced`, and
  `iter_frames`. Validates each frame's columns, metadata, and structural facts,
  with frame-indexed `SchemaError`s and silenceable `SchemaWarning`s. Names may
  be literals, globs (`descriptor_*`), or regexes (`re:...`), with `count`/`min`/
  `max` on patterns. ([#19](https://github.com/theochemtheo/oxyz/pull/19))
- `oxyz check FILE --schema S`: report every schema violation in a file (with
  frame index and source line), exit non-zero when any is found; `--json` for CI.
  ([#19](https://github.com/theochemtheo/oxyz/pull/19))
- `oxyz scan` now prints a copy-pasteable schema, and `oxyz scan --emit-schema
  PATH` writes it to a `.yaml`/`.json` file. `Schema.to_spec()` exposes the same
  in Python. ([#19](https://github.com/theochemtheo/oxyz/pull/19))

### Changed

- `oxyz scan`'s text summary now shows the inferred schema as pasteable schema
  syntax rather than a free-form report.
  ([#19](https://github.com/theochemtheo/oxyz/pull/19))

### Dependencies

- Added PyYAML (`pyyaml>=6`) as a runtime dependency, for reading and writing
  YAML schemas. ([#19](https://github.com/theochemtheo/oxyz/pull/19))

## [0.4.0] - 2026-06-30

### Added

- Reading from compressed files. Every reader (`read_frames`, `iter_frames`,
  `read_batch`, `iter_batches`, `read_first`, `scan`, `infer_schema`, the
  `oxyz.ase` / `oxyz.metatomic` / `oxyz.torch_sim` converters, and the `oxyz`
  CLI) now accepts `.gz`, `.tar.gz`, `.zip`, `.zst` and `.tar` paths and decodes
  them on the fly — `read_frames("run.xyz.gz")` just works, with no separate
  decompression step. Decoding streams, so reads stay parallel without
  decompressing to a temporary file or holding the whole file in memory; a bare
  `.gz` with several concatenated members is fully read. `compression=` forces a
  codec (`"infer"` default, or `"none"`/`"gzip"`/`"zstd"`/`"zip"`) and `member=`
  selects one entry from a multi-member archive (which otherwise errors, listing
  its members). A compressed source cannot be seeked, so random-access
  strategies — `iter_batches` with `shuffle`, `atoms_per_batch`, or
  `memory_scales_with`, and reverse/negative ASE indices — either fall back to a
  full in-memory read (the ASE index path) or raise a clear error pointing at
  the limitation. Decoders are pure Rust (`flate2`, `ruzstd`, `zip`, `tar`), so
  the wheel gains no system dependencies.
  ([#14](https://github.com/theochemtheo/oxyz/pull/14))
- Writing extxyz. `oxyz.write(path, obj, ...)` takes a `Frame`, an `ase.Atoms`,
  or an iterable mixing them and writes (ext)xyz, removing the most common reason
  to keep ASE in a read → filter → write workflow. Reals are written
  shortest-round-trippable, so `read` then `write` reproduces every `f64` bit for
  bit; columns come out `species`, `pos`, then the rest, and the comment line
  `Lattice`, `pbc`, `Properties`, then the rest (a frame lacking `species` or
  `pos` is rejected). The codec follows the path extension — plain, `.gz`,
  `.zip`, `.tar`, `.tar.gz` — or is forced with `compression=`; `level=` tunes
  the deflate codecs, `"-"` writes to stdout, and `append=True` concatenates
  onto an existing plain or gzip file (archives and stdout reject it).
  `oxyz.Writer` is the incremental, constant-memory form (a context manager),
  and `oxyz.ase.from_atoms` is the inverse of `to_atoms`. Writing `.zst` is not
  yet supported. Serialisation runs across cores by default — `threads=` tunes
  it (`None` for every core, `1` for serial), with output bytes identical at any
  count; only serialisation parallelises, the output stream stays serial.
  `oxyz.Writer(path, batch=n)` keeps the incremental form but serialises `n`
  frames at a time in parallel, trading one batch of memory for throughput.
  ([#15](https://github.com/theochemtheo/oxyz/pull/15), [#16](https://github.com/theochemtheo/oxyz/pull/16))
- Read extxyz directly from S3-compatible object stores: `read_frames`,
  `iter_frames`, `scan`, `infer_schema`, the batch readers, and
  `oxyz.ase.read`/`iread` accept `s3://`/`gs://`/`az://` URLs with the new
  `oxyz[s3]` extra. Endpoint and credentials via `storage_options=` or `AWS_*`
  env vars; all codecs and archive `member=` selection supported. `oxyz scan`
  gains `--storage-option`.
  ([#17](https://github.com/theochemtheo/oxyz/pull/17))

## [0.3.0] - 2026-06-27

### Removed

- Python 3.11 support. oxyz now requires Python 3.12+, following
  [SPEC 0](https://scientific-python.org/specs/spec-0000/) (a Python version is
  dropped three years after release; 3.11's window closed Q4 2025). Wheels are
  now abi3 for CPython 3.12+. Users on 3.11 can pin `oxyz<0.3`.
  ([#12](https://github.com/theochemtheo/oxyz/pull/12))

### Added

- `oxyz.metatomic` reads extxyz into `metatomic.torch.System`s without an ASE
  round-trip. `read`/`iread` mirror `oxyz.ase` (the same index grammar, plus
  `dtype`/`device`/`*_requires_grad` matching `systems_to_torch`); a
  `SystemSource` handle parses a file once and serves `systems()` alongside
  array-native `per_config` / `per_atom` tensor extraction for targets. New
  optional extra `oxyz[metatomic]` (torch >=2, metatomic-torch). Parity tests
  hold the result equal to `systems_to_torch(ase.io.read(...))`.
  ([#9](https://github.com/theochemtheo/oxyz/pull/9))
- `oxyz.torch_sim` reads extxyz into `torch_sim.SimState`, reproducing
  `torch_sim.io.atoms_to_state(ase.io.read(...))` without the ASE round-trip.
  Because `SimState` is natively batched, `read` returns a single batched state
  (the whole selection) and `iread` streams the file as batched states (with
  `oxyz.iter_batches`'s binning knobs); a `SimStateSource` serves the state plus
  array-native `per_config` / `per_atom` extraction. Cells use torch_sim's
  column convention, all systems share one pbc (frames that disagree raise), and
  masses come from a `masses` column or an ASE-parity atomic-weight table. New
  optional extra `oxyz[torch-sim]` (torch >=2, torch-sim-atomistic); parity
  tests hold the result equal to `atoms_to_state(ase.io.read(...))`.
  ([#11](https://github.com/theochemtheo/oxyz/pull/11))
- `oxyz.read_batch(path, indices=None)` reads the whole file into one `Batch` in
  a single pass; an empty file yields the empty batch.
  ([#9](https://github.com/theochemtheo/oxyz/pull/9))
- `oxyz.iter_batches(memory_scales_with=..., max_scaler=...)` packs frames into
  balanced bins (best-fit-decreasing) for roughly equal per-batch memory,
  weighting each frame by `"n_atoms"` or by `"n_atoms_x_density"`
  (`n_atoms**2 / volume`, a proxy for the neighbour-graph size that drives MLIP
  memory). A frame over the budget gets its own bin; provenance is kept in
  `frame_indices`. ([#10](https://github.com/theochemtheo/oxyz/pull/10))
- `oxyz.scan(path, with_volume=True)` additionally records each frame's cell
  volume `|det(Lattice)|` in `FrameIndex.volumes` (`NaN` where a frame has no
  `Lattice`), reading one extra line per frame; it backs the density weight.
  ([#10](https://github.com/theochemtheo/oxyz/pull/10))

## [0.2.0] - 2026-06-25

A performance release: faster reads across the board, no API changes. Numbers
are means on an Apple M3 Pro under CPython 3.13; full tables are in
[benchmarks/RESULTS.md](https://github.com/theochemtheo/oxyz/blob/main/benchmarks/RESULTS.md).

### Performance

- ASE conversion (`oxyz.ase.read`) is 18–57% faster: the eager list read now
  parses on every core, and species map to atomic numbers through a cached
  lookup so ASE skips its own per-atom symbol parsing. Reading the 4 × 100 000
  atom file to `ase.Atoms` drops 167 → 71 ms — now faster than the libAtoms C
  parser's ASE plugin, which 0.1.0 was slower than on that workload.
  ([#4](https://github.com/theochemtheo/oxyz/pull/4))
- Files with a few very large frames now scale past four threads: a frame's
  atom rows are split across workers (4 × 100 000 atom read, all cores,
  36 → 27 ms). ([#7](https://github.com/theochemtheo/oxyz/pull/7))
- Batched reads (`read_batch`, `iter_batches`) reuse one worker pool across
  batches instead of rebuilding it per batch, restoring thread scaling
  (2 000-frame batched read, all cores, 15.8 → 12.4 ms).
  ([#3](https://github.com/theochemtheo/oxyz/pull/3))
- The atom-row parser tokenises raw bytes, validating UTF-8 only for string
  cells, lifting single-thread parse throughput ~15%.
  ([#6](https://github.com/theochemtheo/oxyz/pull/6))

### Changed

- A non-UTF-8 byte in a numeric atom cell now raises `ParseError` (an invalid
  value) rather than an `OSError`; a non-UTF-8 byte in a string cell still
  raises the I/O error, as before. Atom rows are now tokenised as bytes, so
  only string cells are validated as UTF-8.
  ([#6](https://github.com/theochemtheo/oxyz/pull/6))

## [0.1.0] - 2026-06-16

First public release: a Rust extxyz parser behind a small, typed Python API,
for reading atomistic-simulation datasets into numpy or ASE.

### Added

- `read_frames` (parallel) and `iter_frames` (streaming, constant memory) for
  whole-file reads, and `read_first` for the first frame alone. Column names
  and metadata are preserved as written, without aliasing or normalisation.
- `read_batch` and `iter_batches` for atom-major concatenated batches, the
  latter packing by a fixed frame count or an atom budget, with an optional
  seeded shuffle. Batch composition does not depend on the thread count.
- `scan` for a file's structure — byte offsets and atom counts, without
  parsing frame contents — and `infer_schema` for a one-pass `Schema` of the
  columns and metadata keys, their types and shapes, and how consistently they
  appear across frames.
- `Frame` and `Batch` as frozen dataclasses; `Batch` carries the CSR layout
  PyTorch Geometric expects (`offsets`/`ptr`, `batch`, `frame_indices`).
- `oxyz.ase`: `read` and `iread` as drop-ins for `ase.io.read`/`iread` over
  extxyz, with ASE's full index grammar, plus `to_atoms` and `Frame.to_ase`.
  Requires the optional `ase` extra.
- `oxyz.ParseError`, a `ValueError` carrying the `frame_index`, `line_number`,
  and `column` of the offending input.
- An `oxyz` command-line tool; `oxyz scan` summarises a file and its inferred
  schema (`--no-schema`, `--json`).
- Type stubs and `py.typed`; numpy is the only required runtime dependency.
- abi3 wheels for CPython 3.11 and newer on Linux (x86_64, aarch64), macOS
  (arm64, x86_64), and Windows (x64).

[1.5.0]: https://github.com/theochemtheo/oxyz/releases/tag/v1.5.0
[1.4.0]: https://github.com/theochemtheo/oxyz/releases/tag/v1.4.0
[1.3.1]: https://github.com/theochemtheo/oxyz/releases/tag/v1.3.1
[1.3.0]: https://github.com/theochemtheo/oxyz/releases/tag/v1.3.0
[1.2.1]: https://github.com/theochemtheo/oxyz/releases/tag/v1.2.1
[1.2.0]: https://github.com/theochemtheo/oxyz/releases/tag/v1.2.0
[1.1.0]: https://github.com/theochemtheo/oxyz/releases/tag/v1.1.0
[1.0.0]: https://github.com/theochemtheo/oxyz/releases/tag/v1.0.0
[0.5.0]: https://github.com/theochemtheo/oxyz/releases/tag/v0.5.0
[0.4.0]: https://github.com/theochemtheo/oxyz/releases/tag/v0.4.0
[0.3.0]: https://github.com/theochemtheo/oxyz/releases/tag/v0.3.0
[0.2.0]: https://github.com/theochemtheo/oxyz/releases/tag/v0.2.0
[0.1.0]: https://github.com/theochemtheo/oxyz/releases/tag/v0.1.0

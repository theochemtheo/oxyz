"""Fast extxyz reading for atomistic machine learning.

`read`/`iread` return frames of numpy arrays, `read_batch`/`iread_batch`
concatenate them, and `scan` and `infer_schema` report a file's structure.
A `SchemaSpec` validates or reshapes frames as they are read. Columns and
metadata are kept as written. `oxyz.ase`, `oxyz.metatomic` and
`oxyz.torch_sim` convert to other libraries.
"""

from __future__ import annotations

__lazy_modules__ = [
    "oxyz._batch",
    "oxyz._convert",
    "oxyz._frames",
    "oxyz._lookup",
    "oxyz._record",
    "oxyz._record_batch",
    "oxyz._remote",
    "oxyz._rust",
    "oxyz._scan",
    "oxyz._schema",
    "oxyz._schema_match",
    "oxyz._schema_spec",
    "oxyz._write",
]

from oxyz._batch import Batch, MemoryScaling, iread_batch, read_batch
from oxyz._convert import FieldError
from oxyz._frames import (
    ColumnValues,
    Compression,
    Frame,
    MetadataValue,
    iread,
    read,
)
from oxyz._lookup import AmbiguousNameError
from oxyz._record import Cell, Column, FieldSpec, Matrix3, Meta, Record
from oxyz._record_batch import RecordBatch
from oxyz._remote import StorageOptions
from oxyz._rust import OxyzError, ParseError
from oxyz._scan import FrameIndex, scan
from oxyz._schema import (
    ColumnSchema,
    ColumnVariant,
    Kind,
    MetadataSchema,
    MetadataVariant,
    Schema,
    infer_schema,
)
from oxyz._schema_match import (
    Conformance,
    SchemaError,
    SchemaWarning,
    Violation,
)
from oxyz._schema_spec import (
    Absent,
    ColumnRule,
    FrameRule,
    MetadataRule,
    Mode,
    SchemaSpec,
)
from oxyz._write import Writable, Writer, write

__all__ = [
    "Absent",
    "AmbiguousNameError",
    "Batch",
    "Cell",
    "Column",
    "ColumnRule",
    "ColumnSchema",
    "ColumnValues",
    "ColumnVariant",
    "Compression",
    "Conformance",
    "FieldError",
    "FieldSpec",
    "Frame",
    "FrameIndex",
    "FrameRule",
    "Kind",
    "Matrix3",
    "MemoryScaling",
    "Meta",
    "MetadataRule",
    "MetadataSchema",
    "MetadataValue",
    "MetadataVariant",
    "Mode",
    "OxyzError",
    "ParseError",
    "Record",
    "RecordBatch",
    "Schema",
    "SchemaError",
    "SchemaSpec",
    "SchemaWarning",
    "StorageOptions",
    "Violation",
    "Writable",
    "Writer",
    "infer_schema",
    "iread",
    "iread_batch",
    "read",
    "read_batch",
    "scan",
    "write",
]

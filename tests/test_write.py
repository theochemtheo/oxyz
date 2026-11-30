"""Writing frames: lossless round-trips, order, append, stdout, streams, codecs,
and ASE equivalence through `oxyz.ase.from_atoms`.
"""

from __future__ import annotations

import gc
import gzip
import importlib.util
import io
import sys
import tempfile
import traceback
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

import oxyz
from oxyz import ColumnValues, Compression, Frame

if TYPE_CHECKING:
    from collections.abc import Buffer

DATA_DIR = Path(__file__).parent / "data"
WATER = Path(__file__).parents[1] / "examples" / "data" / "water.extxyz"

FIXTURES = sorted(
    path.name for path in [*DATA_DIR.glob("*.xyz"), *DATA_DIR.glob("*.extxyz")]
)

has_ase = importlib.util.find_spec("ase") is not None


def assert_frames_equivalent(originals: list[Frame], rewritten: list[Frame]) -> None:
    """Every rewritten frame equals the one it came from, ignoring key order."""
    assert len(originals) == len(rewritten)
    for index, (original, frame) in enumerate(zip(originals, rewritten, strict=True)):
        assert original == frame, f"frame {index}"


def has_species_and_pos(frames: list[Frame]) -> bool:
    return all("species" in f.columns and "pos" in f.columns for f in frames)


@pytest.mark.parametrize("name", FIXTURES)
def test_corpus_round_trips_losslessly(name: str, tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / name)
    out = tmp_path / "out.extxyz"

    if not has_species_and_pos(frames):
        with pytest.raises(ValueError, match=r"species|pos"):
            oxyz.write(out, frames)
        return

    oxyz.write(out, frames)
    assert_frames_equivalent(frames, oxyz.read(out))


def test_reals_round_trip_bit_exact(tmp_path: Path) -> None:
    awkward = [0.1, 1.0 / 3.0, 1e-300, 1e300, -2.5e-8, np.nextafter(1.0, 2.0)]
    frame = Frame(
        n_atoms=len(awkward),
        columns={
            "species": ["H"] * len(awkward),
            "pos": np.array([[x, x, x] for x in awkward]),
        },
        metadata={"energy": awkward[1]},
    )
    out = tmp_path / "reals.extxyz"
    oxyz.write(out, frame)
    back = oxyz.read(out)[0]
    assert np.array_equal(back.columns["pos"], frame.columns["pos"])
    assert back.metadata["energy"] == frame.metadata["energy"]


def test_imposed_order_is_species_pos_then_lattice_pbc_properties(
    tmp_path: Path,
) -> None:
    frame = Frame(
        n_atoms=1,
        columns={
            "forces": np.array([[1.0, 2.0, 3.0]]),
            "pos": np.array([[0.0, 0.0, 0.0]]),
            "species": ["Fe"],
        },
        metadata={
            "config_type": "bulk",
            "pbc": np.array([True, True, True]),
            "Lattice": np.arange(9.0),
        },
    )
    out = tmp_path / "order.extxyz"
    oxyz.write(out, frame)
    lines = out.read_text().splitlines()
    assert lines[1] == (
        'Lattice="0.0 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0" pbc="T T T" '
        "Properties=species:S:1:pos:R:3:forces:R:3 config_type=bulk"
    )
    assert lines[2] == "Fe 0.0 0.0 0.0 1.0 2.0 3.0"


@pytest.mark.parametrize("missing", ["species", "pos"])
def test_missing_required_column_is_rejected(missing: str, tmp_path: Path) -> None:
    columns: dict[str, ColumnValues] = {
        "species": ["H"],
        "pos": np.array([[0.0, 0.0, 0.0]]),
    }
    del columns[missing]
    frame = Frame(n_atoms=1, columns=columns, metadata={})
    with pytest.raises(ValueError, match=missing):
        oxyz.write(tmp_path / "x.extxyz", frame)


def test_unsupported_object_is_rejected(tmp_path: Path) -> None:
    # cast past the type checker: the point is the runtime TypeError.
    with pytest.raises(TypeError, match="cannot write"):
        oxyz.write(tmp_path / "x.extxyz", cast("Frame", 42))


def test_string_array_column_is_written(tmp_path: Path) -> None:
    frame = Frame(
        n_atoms=2,
        columns={"species": np.array(["O", "H"]), "pos": np.zeros((2, 3))},
        metadata={},
    )
    out = tmp_path / "strcol.extxyz"
    oxyz.write(out, frame)
    assert list(oxyz.read(out)[0].columns["species"]) == ["O", "H"]


@pytest.mark.parametrize(
    "suffix", ["xyz", "extxyz", "xyz.gz", "xyz.zip", "tar", "tar.gz"]
)
def test_every_codec_round_trips(suffix: str, tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    out = tmp_path / f"frames.{suffix}"
    oxyz.write(out, frames)
    assert_frames_equivalent(frames, oxyz.read(out))


def test_zstd_write_is_rejected(tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    with pytest.raises(ValueError, match="zstd"):
        oxyz.write(tmp_path / "x.xyz.zst", frames)
    with pytest.raises(ValueError, match="zstd"):
        oxyz.write(tmp_path / "x.xyz", frames, compression="zstd")


def test_level_out_of_range_is_rejected(tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    with pytest.raises(ValueError, match="level"):
        oxyz.write(tmp_path / "x.xyz.gz", frames, level=12)


@pytest.mark.parametrize("suffix", ["xyz", "xyz.gz"])
def test_append_concatenates(suffix: str, tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    out = tmp_path / f"a.{suffix}"
    oxyz.write(out, frames)
    oxyz.write(out, frames, append=True)
    assert len(oxyz.read(out)) == 2 * len(frames)


@pytest.mark.parametrize("suffix", ["zip", "tar", "tar.gz"])
def test_append_rejected_for_archives(suffix: str, tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    with pytest.raises(ValueError, match="append"):
        oxyz.write(tmp_path / f"a.{suffix}", frames, append=True)


def test_stdout_target(capfd: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    oxyz.write("-", frames)
    captured = capfd.readouterr().out
    # Round-trip the captured text through a file to confirm it is valid extxyz.
    echo = tmp_path / "echo.extxyz"
    echo.write_text(captured)
    assert_frames_equivalent(frames, oxyz.read(echo))


def test_writer_matches_one_shot(tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    one_shot = tmp_path / "one.extxyz"
    incremental = tmp_path / "inc.extxyz"

    oxyz.write(one_shot, frames)
    with oxyz.Writer(incremental) as writer:
        for frame in frames:
            writer.write(frame)
    assert incremental.read_text() == one_shot.read_text()


@pytest.mark.parametrize("suffix", ["xyz", "xyz.gz", "xyz.zip", "tar.gz"])
def test_threads_produce_identical_bytes(suffix: str, tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz") * 60
    # Archive headers embed the file name, so the path is reused.
    out = tmp_path / f"frames.{suffix}"
    oxyz.write(out, frames, threads=1)
    reference = out.read_bytes()
    for threads in (None, 2, 8):
        oxyz.write(out, frames, threads=threads)
        assert out.read_bytes() == reference, f"threads={threads}"
    assert_frames_equivalent(frames, oxyz.read(out))


@pytest.mark.parametrize("batch", [1, 7, 1000])
def test_writer_batch_matches_streaming(batch: int, tmp_path: Path) -> None:
    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz") * 40
    streamed = tmp_path / "stream.extxyz"
    batched = tmp_path / "batch.extxyz"

    with oxyz.Writer(streamed) as writer:
        for frame in frames:
            writer.write(frame)
    with oxyz.Writer(batched, batch=batch) as writer:
        for frame in frames:
            writer.write(frame)
    assert batched.read_bytes() == streamed.read_bytes()


def test_writer_rejects_zero_batch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch"):
        oxyz.Writer(tmp_path / "x.extxyz", batch=0)


def written_text(frames: list[Frame], tmp_path: Path) -> str:
    """The text `oxyz.write` puts in a plain file for `frames`."""
    out = tmp_path / "out.extxyz"
    oxyz.write(out, frames)
    return out.read_text(encoding="utf-8")


def test_write_to_string_io(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    buf = io.StringIO()
    oxyz.write(buf, frames)
    assert buf.getvalue() == written_text(frames, tmp_path)


def test_write_to_bytes_io(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    buf = io.BytesIO()
    oxyz.write(buf, frames)
    assert buf.getvalue() == written_text(frames, tmp_path).encode()


def test_gzip_to_bytes_io_round_trips(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    buf = io.BytesIO()
    oxyz.write(buf, frames, compression="gzip")
    assert gzip.decompress(buf.getvalue()).decode() == written_text(frames, tmp_path)


@pytest.mark.parametrize("threads", [1, 2])
def test_rejected_write_preserves_gzip_stream(threads: int) -> None:
    missing_pos = Frame(n_atoms=1, columns={"species": ["H"]}, metadata={})
    frames = [missing_pos] if threads == 1 else [oxyz.read(WATER, 0), missing_pos]
    buf = io.BytesIO()
    buf.write(b"prefix")
    with pytest.raises(ValueError, match="pos"):
        oxyz.write(buf, frames, compression="gzip", threads=threads)
    assert buf.getvalue() == b"prefix"


@pytest.mark.parametrize("threads", [1, 2, None])
def test_stream_output_is_identical_across_threads(
    threads: int | None, tmp_path: Path
) -> None:
    frames = oxyz.read(WATER)
    buf = io.StringIO()
    oxyz.write(buf, frames, threads=threads)
    assert buf.getvalue() == written_text(frames, tmp_path)


@pytest.mark.parametrize("mode", ["w", "wb"])
def test_open_file_keeps_prior_content_first(mode: str, tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    expected = written_text(frames, tmp_path)
    out = tmp_path / "framed.extxyz"
    with out.open(mode) as f:
        f.write("# header\n" if mode == "w" else b"# header\n")
        oxyz.write(f, frames)
        f.write("# footer\n" if mode == "w" else b"# footer\n")
    assert out.read_text(encoding="utf-8") == "# header\n" + expected + "# footer\n"


def test_write_to_replaced_sys_stdout(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    frames = oxyz.read(WATER)
    expected = written_text(frames, tmp_path)
    oxyz.write(sys.stdout, frames)
    assert capsys.readouterr().out == expected


class BoundedTextStream(io.StringIO):
    def write(self, s: str, /) -> int:
        assert len(s.encode()) <= 64 * 1024
        return super().write(s)


class BoundedBinaryStream(io.BytesIO):
    def write(self, b: Buffer, /) -> int:
        assert memoryview(b).nbytes <= 64 * 1024
        return super().write(b)


@pytest.mark.parametrize("stream_type", [BoundedTextStream, BoundedBinaryStream])
@pytest.mark.parametrize("prefix", ["", "x"])
def test_large_stream_writes_are_bounded(
    stream_type: type[BoundedTextStream | BoundedBinaryStream],
    prefix: str,
    tmp_path: Path,
) -> None:
    frame = Frame(
        n_atoms=1,
        columns={"species": np.array(["H"]), "pos": np.zeros((1, 3))},
        metadata={"label": prefix + "😀" * 40_000},
    )
    expected = written_text([frame], tmp_path)
    stream = stream_type()
    oxyz.write(stream, frame, threads=2)
    assert stream.getvalue() == (
        expected if isinstance(stream, io.TextIOBase) else expected.encode()
    )


class RaisesOnWrite(io.BytesIO):
    """A binary stream whose every `write` raises the same exception."""

    def __init__(self) -> None:
        super().__init__()
        self.error = ValueError("stream refused")

    def write(self, b: object) -> int:
        raise self.error


def test_stream_exception_propagates_unchanged() -> None:
    stream = RaisesOnWrite()
    with pytest.raises(ValueError, match="stream refused") as excinfo:
        oxyz.write(stream, oxyz.read(WATER))
    assert excinfo.value is stream.error


def test_stream_exception_propagates_on_the_serial_path() -> None:
    stream = RaisesOnWrite()
    with pytest.raises(ValueError, match="stream refused") as excinfo:
        oxyz.write(stream, oxyz.read(WATER), threads=1)
    assert excinfo.value is stream.error


@pytest.mark.parametrize("threads", [1, 2, None])
def test_binary_stream_output_is_identical_across_threads(
    threads: int | None, tmp_path: Path
) -> None:
    frames = oxyz.read(WATER)
    buf = io.BytesIO()
    oxyz.write(buf, frames, threads=threads)
    assert buf.getvalue() == written_text(frames, tmp_path).encode()


@pytest.mark.parametrize("threads", [1, None])
def test_gzip_stream_bytes_match_gzip_path_bytes(
    threads: int | None, tmp_path: Path
) -> None:
    frames = oxyz.read(WATER)
    out = tmp_path / "out.extxyz.gz"
    oxyz.write(out, frames, compression="gzip", threads=threads)
    buf = io.BytesIO()
    oxyz.write(buf, frames, compression="gzip", threads=threads)
    assert buf.getvalue() == out.read_bytes()


class OverclaimingBytes(io.BytesIO):
    def write(self, b: Buffer, /) -> int:
        return super().write(b) + 1


class OverclaimingRaw(io.RawIOBase):
    def writable(self) -> bool:
        return True

    def write(self, b: Buffer, /) -> int:
        return memoryview(b).nbytes + 1


@pytest.mark.parametrize("stream_type", [OverclaimingBytes, OverclaimingRaw])
def test_stream_overclaiming_count_raises(
    stream_type: type[OverclaimingBytes | OverclaimingRaw],
) -> None:
    with pytest.raises(ValueError, match="invalid count"):
        oxyz.write(stream_type(), oxyz.read(WATER))


@pytest.mark.parametrize("batch", [None, 2])
def test_writer_context_keeps_the_stream_exception(batch: int | None) -> None:
    frames = oxyz.read(WATER) * 200
    stream = RaisesOnWrite()
    with (
        pytest.raises(ValueError, match="stream refused") as excinfo,
        oxyz.Writer(stream, batch=batch) as writer,
    ):
        writer.write(frames)
    assert excinfo.value is stream.error


def write_then_close_in_finally(writer: oxyz.Writer, frames: list[Frame]) -> None:
    try:
        writer.write(frames)
    finally:
        writer.close()


def test_close_in_finally_keeps_the_failing_write_in_the_traceback() -> None:
    writer = oxyz.Writer(RaisesOnWrite())
    with pytest.raises(ValueError, match="stream refused") as excinfo:
        write_then_close_in_finally(writer, oxyz.read(WATER) * 200)
    names = [f.name for f in traceback.extract_tb(excinfo.value.__traceback__)]
    assert names[-2:] == ["write", "write"]
    assert "close" in names


@pytest.mark.parametrize("batch", [None, 2])
def test_writer_context_traceback_points_at_the_failing_write(
    batch: int | None,
) -> None:
    stream = RaisesOnWrite()
    with (
        pytest.raises(ValueError, match="stream refused") as excinfo,
        oxyz.Writer(stream, batch=batch) as writer,
    ):
        writer.write(oxyz.read(WATER) * 200)
    names = [f.name for f in traceback.extract_tb(excinfo.value.__traceback__)]
    assert names == [
        "test_writer_context_traceback_points_at_the_failing_write",
        "write",
        "write",
    ]


def test_gzip_finish_keeps_the_stream_exception() -> None:
    stream = RaisesOnWrite()
    writer = oxyz.Writer(stream, compression="gzip")
    writer.write(oxyz.read(WATER))
    with pytest.raises(ValueError, match="stream refused") as excinfo:
        writer.close()
    assert excinfo.value is stream.error


@pytest.mark.parametrize("batch", [None, 2])
def test_writer_write_after_a_caught_error_raises_it_again(batch: int | None) -> None:
    frames = oxyz.read(WATER) * 200
    stream = RaisesOnWrite()
    writer = oxyz.Writer(stream, batch=batch)
    with pytest.raises(ValueError, match="stream refused"):
        writer.write(frames)
    with pytest.raises(ValueError, match="stream refused") as excinfo:
        writer.write(frames[0])
    assert excinfo.value is stream.error


@pytest.mark.parametrize("batch", [None, 2])
def test_reraised_stream_exception_keeps_its_traceback(batch: int | None) -> None:
    stream = RaisesOnWrite()
    writer = oxyz.Writer(stream, batch=batch)
    with pytest.raises(ValueError, match="stream refused"):
        writer.write(oxyz.read(WATER) * 200)
    for _ in range(2):
        with pytest.raises(ValueError, match="stream refused") as excinfo:
            writer.write(oxyz.read(WATER, 0))
    own = [
        frame.name
        for frame in traceback.extract_tb(excinfo.value.__traceback__)
        if frame.filename == __file__
    ]
    assert own == ["test_reraised_stream_exception_keeps_its_traceback", "write"]


def test_writer_and_stream_are_collected_after_failed_write() -> None:
    stream = RaisesOnWrite()
    writer = oxyz.Writer(stream)
    with pytest.raises(ValueError, match="stream refused"):
        writer.write(oxyz.read(WATER) * 200)
    writer_ref, stream_ref = weakref.ref(writer), weakref.ref(stream)
    del writer, stream
    gc.collect()
    assert writer_ref() is None
    assert stream_ref() is None


def test_writer_and_stream_back_reference_are_collected() -> None:
    class Stream(io.BytesIO):
        writer: oxyz.Writer

    stream = Stream()
    writer = oxyz.Writer(stream)
    stream.writer = writer
    writer_ref, stream_ref = weakref.ref(writer), weakref.ref(stream)
    del writer, stream
    gc.collect()
    assert writer_ref() is None
    assert stream_ref() is None


class RaisesOnFlush(io.BytesIO):
    """A binary stream whose `flush` raises the same exception; it counts calls."""

    def __init__(self) -> None:
        super().__init__()
        self.error = ValueError("flush refused")
        self.flushes = 0

    def flush(self) -> None:
        self.flushes += 1
        raise self.error


def test_flush_exception_propagates_unchanged() -> None:
    stream = RaisesOnFlush()
    with pytest.raises(ValueError, match="flush refused") as excinfo:
        oxyz.write(stream, oxyz.read(WATER))
    assert excinfo.value is stream.error
    assert stream.flushes == 1


def test_writer_is_not_flushed_again_after_flush_raised() -> None:
    stream = RaisesOnFlush()
    writer = oxyz.Writer(stream)
    writer.write(oxyz.read(WATER))
    with pytest.raises(ValueError, match="flush refused") as excinfo:
        writer.close()
    assert excinfo.value is stream.error
    writer.close()
    assert stream.flushes == 1


def test_writer_close_is_terminal_when_the_final_batch_fails() -> None:
    frame = Frame(
        n_atoms=1,
        columns={"species": ["H"], "pos": np.zeros((1, 3))},
        metadata={"label": "x" * (64 * 1024)},
    )
    stream = RaisesOnWrite()
    writer = oxyz.Writer(stream, batch=2)
    writer.write(frame)
    with pytest.raises(ValueError, match="stream refused") as excinfo:
        writer.close()
    assert excinfo.value is stream.error
    writer.close()
    with pytest.raises(ValueError, match="closed Writer"):
        writer.write(frame)
    assert not stream.closed


class AsyncWriteStream:
    async def write(self, b: bytes, /) -> int:
        return len(b)


class AsyncFlushStream:
    def __init__(self) -> None:
        self.buffer = io.BytesIO()

    def write(self, b: bytes, /) -> int:
        return self.buffer.write(b)

    async def flush(self) -> None:
        self.buffer.flush()


@pytest.mark.parametrize(
    ("stream_type", "method"),
    [(AsyncWriteStream, "write"), (AsyncFlushStream, "flush")],
)
@pytest.mark.parametrize("incremental", [False, True])
def test_awaitable_stream_callbacks_are_rejected(
    stream_type: type[AsyncWriteStream | AsyncFlushStream],
    method: str,
    incremental: bool,
    recwarn: pytest.WarningsRecorder,
) -> None:
    stream = stream_type()
    frames = oxyz.read(WATER)
    message = rf"{method}\(\) must be synchronous"
    if incremental:
        with pytest.raises(TypeError, match=message), oxyz.Writer(stream) as writer:
            writer.write(frames)
    else:
        with pytest.raises(TypeError, match=message):
            oxyz.write(stream, frames)
    assert all("was never awaited" not in str(warning.message) for warning in recwarn)


class ReturnsTrue(io.BytesIO):
    """A binary stream whose `write` returns `True` rather than a byte count."""

    def write(self, b: Buffer, /) -> int:
        super().write(b)
        return True


class RawReturnsTrue(io.RawIOBase):
    """A raw stream whose `write` keeps everything but returns `True`."""

    def __init__(self) -> None:
        super().__init__()
        self.data = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b: Buffer, /) -> int:
        self.data += bytes(b)
        return True


class ShortWrites:
    def __init__(self) -> None:
        super().__init__()
        self.data = bytearray()
        self.offered = 0

    def write(self, b: Buffer, /) -> int:
        payload = bytes(b)
        self.offered += len(payload)
        chunk = payload[:7]
        self.data += chunk
        return len(chunk)


class RawShortWrites(ShortWrites, io.RawIOBase):
    def writable(self) -> bool:
        return True


class WouldBlock(io.RawIOBase):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def writable(self) -> bool:
        return True

    def write(self, b: Buffer, /) -> None:
        self.calls += 1


@pytest.mark.parametrize("compression", ["none", "gzip"])
@pytest.mark.parametrize("incremental", [False, True])
def test_raw_stream_would_block_is_not_retried(
    compression: Compression, incremental: bool
) -> None:
    frames = oxyz.read(WATER)
    stream = WouldBlock()
    if incremental:
        with (
            pytest.raises(BlockingIOError, match="would block"),
            oxyz.Writer(stream, compression=compression) as writer,
        ):
            writer.write(frames)
    else:
        with pytest.raises(BlockingIOError, match="would block"):
            oxyz.write(stream, frames, compression=compression)
    assert stream.calls == 1


def multibyte_frames() -> list[Frame]:
    frame = Frame(
        n_atoms=1,
        columns={"species": np.array(["H"]), "pos": np.zeros((1, 3))},
        metadata={"label": "é…"},
    )
    return [frame] * 3


@pytest.mark.parametrize("threads", [1, 2, None])
def test_text_stream_multibyte_matches_path_across_threads(
    threads: int | None, tmp_path: Path
) -> None:
    frames = multibyte_frames()
    buf = io.StringIO()
    oxyz.write(buf, frames, threads=threads)
    assert buf.getvalue() == written_text(frames, tmp_path)


def test_binary_stream_returning_true_gets_every_byte(tmp_path: Path) -> None:
    frames = multibyte_frames()
    stream = ReturnsTrue()
    oxyz.write(stream, frames)
    assert stream.getvalue() == written_text(frames, tmp_path).encode()


def test_raw_stream_returning_true_gets_every_byte(tmp_path: Path) -> None:
    frames = multibyte_frames()
    stream = RawReturnsTrue()
    oxyz.write(stream, frames)
    assert bytes(stream.data) == written_text(frames, tmp_path).encode()


class ShortTextWrites(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.offered = 0

    def write(self, s: str, /) -> int:
        self.offered += len(s)
        return super().write(s[:5])


@pytest.mark.parametrize("incremental", [False, True])
def test_text_stream_short_writes_are_resent(incremental: bool, tmp_path: Path) -> None:
    frames = multibyte_frames()
    stream = ShortTextWrites()
    if incremental:
        with oxyz.Writer(stream) as writer:
            writer.write(frames)
    else:
        oxyz.write(stream, frames)
    assert stream.getvalue() == written_text(frames, tmp_path)


@pytest.mark.parametrize("stream_type", [ShortTextWrites, ShortWrites])
def test_short_write_retries_keep_payload_volume_linear(
    stream_type: type[ShortTextWrites | ShortWrites], tmp_path: Path
) -> None:
    frame = Frame(
        n_atoms=1,
        columns={"species": ["H"], "pos": np.zeros((1, 3))},
        metadata={"label": "é😀" * 2_000},
    )
    expected = written_text([frame], tmp_path)
    stream = stream_type()
    oxyz.write(stream, frame)
    if isinstance(stream, ShortTextWrites):
        assert stream.getvalue() == expected
        output_units = len(expected)
    else:
        encoded = expected.encode()
        assert bytes(stream.data) == encoded
        output_units = len(encoded)
    assert stream.offered <= 4 * output_units


@pytest.mark.parametrize("stream_type", [ShortWrites, RawShortWrites])
@pytest.mark.parametrize("compression", ["none", "gzip"])
@pytest.mark.parametrize("incremental", [False, True])
def test_binary_stream_short_writes_are_resent(
    stream_type: type[ShortWrites],
    compression: Compression,
    incremental: bool,
    tmp_path: Path,
) -> None:
    frames = multibyte_frames()
    stream = stream_type()
    if incremental:
        with oxyz.Writer(stream, compression=compression) as writer:
            writer.write(frames)
    else:
        oxyz.write(stream, frames, compression=compression)
    data = bytes(stream.data)
    if compression == "gzip":
        data = gzip.decompress(data)
    assert data == written_text(frames, tmp_path).encode()


def test_unbuffered_file_gets_every_byte(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    out = tmp_path / "raw.extxyz"
    with out.open("wb", buffering=0) as f:
        oxyz.write(f, frames)
    assert out.read_text(encoding="utf-8") == written_text(frames, tmp_path)


class CountsFlushes(io.BytesIO):
    """A binary stream that counts `flush` calls."""

    def __init__(self) -> None:
        super().__init__()
        self.flushes = 0

    def flush(self) -> None:
        self.flushes += 1
        super().flush()


def test_write_flushes_the_stream() -> None:
    stream = CountsFlushes()
    oxyz.write(stream, oxyz.read(WATER))
    assert stream.flushes == 1


def test_writer_close_flushes_the_stream() -> None:
    stream = CountsFlushes()
    writer = oxyz.Writer(stream)
    writer.write(oxyz.read(WATER))
    assert stream.flushes == 0
    writer.close()
    assert stream.flushes == 1


def test_spooled_text_file_gets_str(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    with tempfile.SpooledTemporaryFile(mode="w+", encoding="utf-8") as stream:
        oxyz.write(stream, frames)
        stream.seek(0)
        assert stream.read() == written_text(frames, tmp_path)


def test_named_text_temp_file_gets_str(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    with tempfile.NamedTemporaryFile("w+", encoding="utf-8") as stream:
        oxyz.write(stream, frames)
        stream.seek(0)
        assert stream.read() == written_text(frames, tmp_path)


class TextSink:
    """A duck-typed stream that accepts only `str`."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        assert isinstance(s, str)
        self.chunks.append(s)
        return len(s)


class TextSinkWithEncoding(TextSink):
    encoding = "utf-8"


class TextSinkWithMode(TextSink):
    mode = "w"


@pytest.mark.parametrize("sink_type", [TextSinkWithEncoding, TextSinkWithMode])
def test_duck_typed_stream_with_text_hint_gets_str(
    sink_type: type[TextSink], tmp_path: Path
) -> None:
    frames = oxyz.read(WATER)
    sink = sink_type()
    oxyz.write(sink, frames)
    assert "".join(sink.chunks) == written_text(frames, tmp_path)


class UntypedSink:
    def __init__(self) -> None:
        self.chunks: list[object] = []

    def write(self, b: object) -> None:
        self.chunks.append(b)


def test_duck_typed_stream_without_hints_gets_bytes(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    sink = UntypedSink()
    oxyz.write(sink, frames)
    assert all(type(chunk) is bytes for chunk in sink.chunks)
    assert b"".join(cast("list[bytes]", sink.chunks)) == (
        written_text(frames, tmp_path).encode()
    )


class BinaryModeSinkWithNoneEncoding(UntypedSink):
    encoding = None
    mode = "wb"


def test_binary_mode_wins_over_encoding_attr(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    sink = BinaryModeSinkWithNoneEncoding()
    oxyz.write(sink, frames)
    assert all(type(chunk) is bytes for chunk in sink.chunks)
    assert b"".join(cast("list[bytes]", sink.chunks)) == (
        written_text(frames, tmp_path).encode()
    )


class UntypedSinkWithNoneEncoding(UntypedSink):
    encoding = None


def test_none_encoding_without_mode_gets_bytes() -> None:
    sink = UntypedSinkWithNoneEncoding()
    oxyz.write(sink, oxyz.read(WATER))
    assert all(type(chunk) is bytes for chunk in sink.chunks)


class BytesIOWithEncoding(io.BytesIO):
    encoding = "utf-8"


def test_binary_file_with_encoding_attr_gets_bytes(tmp_path: Path) -> None:
    frames = oxyz.read(WATER)
    stream = BytesIOWithEncoding()
    oxyz.write(stream, frames)
    assert stream.getvalue() == written_text(frames, tmp_path).encode()


def test_gzip_to_duck_typed_text_stream_is_rejected() -> None:
    with pytest.raises(ValueError, match="binary stream"):
        oxyz.write(TextSinkWithEncoding(), oxyz.read(WATER), compression="gzip")


def test_append_with_stream_is_rejected() -> None:
    with pytest.raises(ValueError, match="append"):
        oxyz.write(io.StringIO(), oxyz.read(WATER), append=True)


def test_compressed_text_stream_is_rejected() -> None:
    with pytest.raises(ValueError, match="binary stream"):
        oxyz.write(io.StringIO(), oxyz.read(WATER), compression="gzip")


@pytest.mark.parametrize("compression", ["zip", "tar", "tar.gz"])
def test_archive_to_stream_is_rejected(compression: Compression) -> None:
    with pytest.raises(ValueError, match="needs a file path"):
        oxyz.write(io.BytesIO(), oxyz.read(WATER), compression=compression)


@pytest.mark.parametrize("compression", ["zip", "tar", "tar.gz"])
def test_archive_to_text_stream_says_it_needs_a_path(compression: Compression) -> None:
    with pytest.raises(ValueError, match="needs a file path"):
        oxyz.write(io.StringIO(), oxyz.read(WATER), compression=compression)


class FailsOnce(io.StringIO):
    """A text stream whose first `write` raises; it counts every call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def write(self, s: str) -> int:
        self.calls += 1
        if self.calls == 1:
            raise OSError("disk full")
        return len(s)


def test_stream_is_not_written_after_it_raised_in_write() -> None:
    stream = FailsOnce()
    with pytest.raises(OSError, match="disk full"):
        oxyz.write(stream, oxyz.read(WATER))
    assert stream.calls == 1


def test_stream_is_not_written_after_it_raised_in_writer() -> None:
    stream = FailsOnce()
    writer = oxyz.Writer(stream)
    writer.write(oxyz.read(WATER))
    with pytest.raises(OSError, match="disk full"):
        writer.close()
    del writer
    assert stream.calls == 1


@pytest.mark.parametrize("batch", [None, 2])
def test_writer_to_stream_matches_one_shot(batch: int | None) -> None:
    frames = oxyz.read(WATER)
    expected = io.StringIO()
    oxyz.write(expected, frames)
    buf = io.StringIO()
    with oxyz.Writer(buf, batch=batch) as writer:
        writer.write(frames)
    assert buf.getvalue() == expected.getvalue()


def test_writer_leaves_stream_open() -> None:
    frames = oxyz.read(WATER)
    buf = io.StringIO()
    with oxyz.Writer(buf) as writer:
        writer.write(frames)
    assert buf.closed is False
    assert buf.getvalue()
    raw = io.BytesIO()
    writer = oxyz.Writer(raw, compression="gzip")
    writer.write(frames)
    writer.close()
    assert raw.closed is False
    assert gzip.decompress(raw.getvalue()).decode() == buf.getvalue()


def test_writer_rejects_non_path_non_stream() -> None:
    with pytest.raises(TypeError, match="path or a writable stream"):
        oxyz.Writer(cast("str", 42))


def test_writer_repr_names_the_stream() -> None:
    buf = io.StringIO()
    assert repr(oxyz.Writer(buf)).startswith(f"Writer({buf!r}")


@pytest.mark.parametrize("target", [42, object(), b"out.xyz"])
def test_non_path_non_stream_is_rejected(
    target: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(TypeError, match="path or a writable stream"):
        oxyz.write(cast("str", target), oxyz.read(WATER))
    assert list(tmp_path.iterdir()) == []


ase_only = pytest.mark.skipif(not has_ase, reason="ase not installed")


@ase_only
def test_mixed_frame_and_atoms_iterable(tmp_path: Path) -> None:
    import oxyz.ase

    frames = oxyz.read(DATA_DIR / "two_frame_same_schema.xyz")
    atoms = oxyz.ase.read(DATA_DIR / "two_frame_same_schema.xyz", index=0)
    out = tmp_path / "mixed.extxyz"
    oxyz.write(out, [frames[0], atoms])
    assert len(oxyz.read(out)) == 2


@ase_only
def test_atoms_round_trip_matches_ase(tmp_path: Path) -> None:
    import ase.io
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    # ase.io.read types as Atoms | list[Atoms]; a single-frame file yields one.

    atoms = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [0.0, 0.95, 0.0]],
        cell=[5.0, 6.0, 7.0],
        pbc=True,
    )
    atoms.info["config_type"] = "water"
    atoms.info["weight"] = 0.5
    atoms.calc = SinglePointCalculator(
        atoms, energy=-12.3, forces=np.arange(9.0).reshape(3, 3)
    )

    out = tmp_path / "atoms.extxyz"
    oxyz.write(out, atoms)
    back = ase.io.read(out, format="extxyz")
    assert isinstance(back, Atoms)

    assert np.array_equal(back.numbers, atoms.numbers)
    assert np.allclose(back.positions, atoms.positions)
    assert np.allclose(back.cell[:], atoms.cell[:])
    assert (back.pbc == atoms.pbc).all()
    assert back.info["config_type"] == "water"
    assert np.allclose(back.info["weight"], 0.5)
    assert np.allclose(back.get_potential_energy(), -12.3)
    assert np.allclose(back.get_forces(), atoms.get_forces())


@ase_only
@pytest.mark.parametrize(
    "name", ["minimal_periodic.extxyz", "two_frame_same_schema.xyz"]
)
def test_atoms_corpus_round_trips_through_ase(name: str, tmp_path: Path) -> None:
    """Read with ASE, write through oxyz, read with ASE again: the two ASE reads
    must agree, so `from_atoms` mirrors ASE's own write mapping."""
    import ase.io

    originals = ase.io.read(DATA_DIR / name, index=":", format="extxyz")
    out = tmp_path / "viaoxyz.extxyz"
    oxyz.write(out, originals)
    rewritten = ase.io.read(out, index=":", format="extxyz")

    assert len(originals) == len(rewritten)
    for original, frame in zip(originals, rewritten, strict=True):
        assert np.array_equal(original.numbers, frame.numbers)
        assert np.allclose(original.positions, frame.positions)
        assert np.allclose(original.cell[:], frame.cell[:])
        assert (original.pbc == frame.pbc).all()


@ase_only
def test_from_atoms_isolated_molecule_has_no_lattice() -> None:
    from ase import Atoms

    import oxyz.ase

    molecule = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    frame = oxyz.ase.from_atoms(molecule)
    assert "Lattice" not in frame.metadata
    assert "pbc" not in frame.metadata
    assert frame.columns["species"] == ["H", "H"]


@ase_only
def test_from_atoms_flattens_3x3_info_key() -> None:
    from ase import Atoms

    import oxyz.ase

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[3.0, 3.0, 3.0], pbc=True)
    atoms.info["virial"] = np.arange(9.0).reshape(3, 3)
    frame = oxyz.ase.from_atoms(atoms)
    # Stored flat (9,), and to_atoms restores the 3x3 — a round trip of the key.
    assert np.asarray(frame.metadata["virial"]).shape == (9,)
    assert oxyz.ase.to_atoms(frame).info["virial"].shape == (3, 3)


@ase_only
def test_from_atoms_fixatoms_becomes_move_mask() -> None:
    from ase import Atoms
    from ase.constraints import FixAtoms

    import oxyz.ase

    atoms = Atoms("H3", positions=[[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    atoms.set_constraint(FixAtoms(indices=[0, 2]))
    mask = np.asarray(oxyz.ase.from_atoms(atoms).columns["move_mask"])
    assert mask.tolist() == [False, True, False]


@ase_only
def test_from_atoms_rejects_unsupported_constraint() -> None:
    from ase import Atoms
    from ase.constraints import FixBondLength

    import oxyz.ase

    atoms = Atoms("H2", positions=[[0.0, 0, 0], [1.0, 0, 0]])
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="constraint"):
        oxyz.ase.from_atoms(atoms)

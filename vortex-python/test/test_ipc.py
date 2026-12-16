# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import io

import pyarrow as pa
import pytest

import vortex as vx
from vortex.serde import (
    decode_ipc_array_buffers,
    decode_ipc_array_buffers_with_metadata,
    encode_ipc_array_buffers,
)


def test_ipc_buffer_metadata() -> None:
    array = vx.array([1, 2, 3])
    stream = {b"method": b"trades"}
    batch = {b"\xff": b"\x00\xfe", b"empty": b""}
    buffers = encode_ipc_array_buffers(array, stream_metadata=stream, array_metadata=pa.KeyValueMetadata(batch))
    restored, array_metadata, stream_metadata = decode_ipc_array_buffers_with_metadata(*buffers)
    assert restored.to_arrow_array() == array.to_arrow_array()
    assert array_metadata == batch
    assert stream_metadata == stream
    assert decode_ipc_array_buffers(*buffers).to_arrow_array() == array.to_arrow_array()

    plain = encode_ipc_array_buffers(array)
    assert decode_ipc_array_buffers_with_metadata(*plain)[1:] == (None, None)


def test_ipc_repeated_keys_match_arrow_dictionary_conversion() -> None:
    # PyArrow accepts a list of pairs for repeated keys, but its stubs only specify a mapping.
    metadata = pa.KeyValueMetadata([(b"tag", b"first"), (b"tag", b"second")])  # ty: ignore[invalid-argument-type]
    array, dtype = encode_ipc_array_buffers(vx.array([1]), array_metadata=metadata)
    reader = vx.ipc.StreamReader(io.BytesIO(b"".join(dtype + array)))
    _, restored = next(reader)
    assert restored == metadata.to_dict() == {b"tag": b"first"}


def test_ipc_stream_metadata() -> None:
    array = vx.array([1, 2, 3])
    sink = io.BytesIO()
    writer = vx.ipc.StreamWriter(sink, array.dtype, stream_metadata={b"id": b"123"})
    writer.write(array.slice(0, 0), metadata={b"cancel": b""})
    writer.write(array)
    writer.write(array, metadata={})
    writer.flush()

    class ShortReader:
        def read(self, size: int) -> bytes:
            return sink.read(min(size, 3))

    sink.seek(0)
    reader = vx.ipc.StreamReader(ShortReader())
    assert reader.dtype == array.dtype
    assert reader.stream_metadata == {b"id": b"123"}
    (control, cancel), (data, absent), (_, empty) = reader
    assert len(control) == 0
    assert cancel == {b"cancel": b""}
    assert data.to_arrow_array() == array.to_arrow_array()
    assert absent is None
    assert empty == {}
    assert reader.stream_metadata == {b"id": b"123"}


@pytest.mark.parametrize("error", [BlockingIOError, TimeoutError, InterruptedError, None])
def test_ipc_resumes_partial_batch(error: type[OSError] | None) -> None:
    array = vx.array([1, 2, 3])
    batch, dtype = encode_ipc_array_buffers(array, array_metadata={b"id": b"42"})
    source = io.BytesIO(b"".join(dtype + batch))
    # Interrupt the read halfway through the batch's four-byte length prefix.
    offset = sum(map(len, dtype)) + 2

    class InterruptedSource:
        interrupted = False

        def read(self, size: int) -> bytes | None:
            if not self.interrupted:
                if source.tell() == offset:
                    self.interrupted = True
                    if error is None:
                        return None
                    raise error("try again")
                size = min(size, offset - source.tell())
            return source.read(size)

    reader = vx.ipc.StreamReader(InterruptedSource())
    if error is not InterruptedError:
        with pytest.raises(error or BlockingIOError, match="try again" if error else "would block"):
            next(reader)
    restored, metadata = next(reader)
    assert restored.to_arrow_array() == array.to_arrow_array()
    assert metadata == {b"id": b"42"}
    assert next(reader, None) is None


def test_ipc_writer_rejects_mismatched_dtype_before_writing() -> None:
    sink = io.BytesIO()
    writer = vx.ipc.StreamWriter(sink, vx.array([1]).dtype)
    with pytest.raises(ValueError, match="dtype"):
        writer.write(vx.array(["wrong"]))
    sink.seek(0)
    reader = vx.ipc.StreamReader(sink)
    assert reader.stream_metadata is None
    assert list(reader) == []

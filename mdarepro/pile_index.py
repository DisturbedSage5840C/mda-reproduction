"""Read records from a GPT-NeoX memory-mapped dataset (``.idx`` + ``.bin``).

Both files are accessed through a byte source, ``read(offset, length)``, so the
same code works on a local shard and on small ranges of a remote one.
"""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ByteSource = Callable[[int, int], bytes]

MAGIC = b"MMIDIDX\x00\x00"
VERSION = 1
HEADER_FIELDS = "<QBQQ"
HEADER_LEN = len(MAGIC) + struct.calcsize(HEADER_FIELDS)
DTYPES = {
    1: np.uint8,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.float32,
    7: np.float64,
    8: np.uint16,
}


@dataclass(frozen=True)
class Header:
    dtype: np.dtype
    n_records: int


@dataclass(frozen=True)
class Extent:
    """Byte range of a contiguous run of records in the ``.bin`` file."""

    first_byte: int
    end_byte: int
    dtype: np.dtype


def file_source(path: Path) -> ByteSource:
    def read(offset: int, length: int) -> bytes:
        with open(path, "rb") as handle:
            handle.seek(offset)
            return handle.read(length)

    return read


def read_exact(source: ByteSource, offset: int, length: int) -> bytes:
    data = source(offset, length)
    if len(data) != length:
        raise ValueError(f"short read at byte {offset}: got {len(data)} of {length}")
    return data


def read_header(idx: ByteSource) -> Header:
    raw = read_exact(idx, 0, HEADER_LEN)
    if not raw.startswith(MAGIC):
        raise ValueError("not an MMIDIDX index: bad magic")
    version, code, n_records, _ = struct.unpack(HEADER_FIELDS, raw[len(MAGIC) :])
    if version != VERSION or code not in DTYPES:
        raise ValueError(f"unsupported index version {version} or dtype code {code}")
    return Header(dtype=np.dtype(DTYPES[code]), n_records=n_records)


def read_extent(idx: ByteSource, start: int, count: int, record_len: int) -> Extent:
    header = read_header(idx)
    if start < 0 or count <= 0 or start + count > header.n_records:
        raise ValueError(f"slice {start}+{count} outside {header.n_records} records")
    sizes_at = HEADER_LEN + 4 * start
    sizes = np.frombuffer(read_exact(idx, sizes_at, 4 * count), dtype="<i4")
    if np.any(sizes != record_len):
        raise ValueError(f"record length differs from {record_len} in this slice")
    pointers_at = HEADER_LEN + 4 * header.n_records + 8 * start
    pointers = np.frombuffer(read_exact(idx, pointers_at, 8 * count), dtype="<i8")
    record_bytes = record_len * header.dtype.itemsize
    first = int(pointers[0])
    if not np.array_equal(pointers, first + record_bytes * np.arange(count)):
        raise ValueError("records in this slice are not contiguous")
    return Extent(first, first + record_bytes * count, header.dtype)


def read_records(
    idx: ByteSource, binary: ByteSource, start: int, count: int, record_len: int
) -> np.ndarray:
    """Return ``count`` records as an array of shape ``(count, record_len)``."""
    extent = read_extent(idx, start, count, record_len)
    raw = read_exact(binary, extent.first_byte, extent.end_byte - extent.first_byte)
    return np.frombuffer(raw, dtype=extent.dtype).reshape(count, record_len)

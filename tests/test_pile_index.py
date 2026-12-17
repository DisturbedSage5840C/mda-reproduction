"""The index reader against a tiny file written in the official MMIDIDX layout."""

import struct

import numpy as np
import pytest

from mdarepro.pile_index import (
    file_source,
    read_extent,
    read_header,
    read_records,
)

RECORD_LEN = 5
N_RECORDS = 6


def _write_pair(tmp_path, sizes=None):
    sizes = sizes or [RECORD_LEN] * N_RECORDS
    tokens = np.arange(sum(sizes), dtype=np.uint16)
    pointers = np.cumsum([0] + [s * 2 for s in sizes[:-1]])
    idx = tmp_path / "tiny.idx"
    idx.write_bytes(
        b"MMIDIDX\x00\x00"
        + struct.pack("<QBQQ", 1, 8, len(sizes), len(sizes) + 1)
        + np.array(sizes, dtype=np.int32).tobytes()
        + pointers.astype(np.int64).tobytes()
        + np.arange(len(sizes) + 1, dtype=np.int64).tobytes()
    )
    binary = tmp_path / "tiny.bin"
    binary.write_bytes(tokens.tobytes())
    return file_source(idx), file_source(binary), tokens


def test_header_reports_record_count_and_token_type(tmp_path):
    idx, _, _ = _write_pair(tmp_path)

    header = read_header(idx)

    assert header.n_records == N_RECORDS
    assert header.dtype == np.uint16


def test_bad_magic_is_rejected(tmp_path):
    path = tmp_path / "bad.idx"
    path.write_bytes(b"x" * 64)

    with pytest.raises(ValueError, match="magic"):
        read_header(file_source(path))


def test_records_match_the_tokens_written(tmp_path):
    idx, binary, tokens = _write_pair(tmp_path)

    rows = read_records(idx, binary, start=2, count=3, record_len=RECORD_LEN)

    assert rows.shape == (3, RECORD_LEN)
    assert np.array_equal(rows.ravel(), tokens[10:25])


def test_extent_gives_the_byte_range_of_a_slice(tmp_path):
    idx, _, _ = _write_pair(tmp_path)

    extent = read_extent(idx, start=2, count=3, record_len=RECORD_LEN)

    assert (extent.first_byte, extent.end_byte) == (20, 50)


def test_unexpected_record_length_is_rejected(tmp_path):
    idx, binary, _ = _write_pair(tmp_path, sizes=[5, 5, 4, 5])

    with pytest.raises(ValueError, match="length"):
        read_records(idx, binary, start=1, count=3, record_len=RECORD_LEN)


@pytest.mark.parametrize("start,count", [(-1, 2), (5, 2), (0, 0)])
def test_slice_outside_the_dataset_is_rejected(tmp_path, start, count):
    idx, binary, _ = _write_pair(tmp_path)

    with pytest.raises(ValueError, match="slice"):
        read_records(idx, binary, start, count, record_len=RECORD_LEN)


def test_truncated_data_file_is_an_error_not_a_short_batch(tmp_path):
    idx, binary, _ = _write_pair(tmp_path)
    (tmp_path / "tiny.bin").write_bytes(b"\x00" * 8)

    with pytest.raises(ValueError, match="short read"):
        read_records(idx, binary, start=0, count=2, record_len=RECORD_LEN)

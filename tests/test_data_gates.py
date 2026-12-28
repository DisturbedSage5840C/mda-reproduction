import hashlib
import py_compile

import numpy as np
import pytest

from mdarepro.data_gates import check_batches, check_shard_bound, load_official

from test_pile_index import RECORD_LEN, _write_pair


def test_shard_bound_reports_the_last_byte_of_the_training_prefix(tmp_path):
    idx, _, _ = _write_pair(tmp_path)

    result = check_shard_bound(idx, n_records=4, record_len=RECORD_LEN, shard_bytes=40)

    assert result["end_byte"] == 40


def test_training_prefix_past_the_shard_is_an_error(tmp_path):
    idx, _, _ = _write_pair(tmp_path)

    with pytest.raises(ValueError, match="past the first shard"):
        check_shard_bound(idx, n_records=5, record_len=RECORD_LEN, shard_bytes=40)


def test_batches_that_match_the_official_slices_are_hashed(tmp_path):
    idx, binary, tokens = _write_pair(tmp_path)
    official = tokens.reshape(-1, RECORD_LEN)

    result = check_batches(idx, binary, official, steps=[0, 2], batch_size=2,
                           record_len=RECORD_LEN)

    assert result["2"] == hashlib.sha256(official[4:6].tobytes()).hexdigest()


def test_a_batch_that_differs_from_the_official_slice_is_an_error(tmp_path):
    idx, binary, tokens = _write_pair(tmp_path)
    official = tokens.reshape(-1, RECORD_LEN).copy()
    official[3, 0] += 1

    with pytest.raises(ValueError, match="step 1"):
        check_batches(idx, binary, official, steps=[0, 1], batch_size=2,
                      record_len=RECORD_LEN)


def test_official_reader_with_unexpected_contents_is_not_loaded(tmp_path):
    (tmp_path / "mmap_dataset.py").write_text("raise SystemExit('ran')\n")

    with pytest.raises(ValueError, match="sha256"):
        load_official(tmp_path / "mmap_dataset.py", sha256="0" * 64)


def test_a_cached_bytecode_file_is_never_run_in_place_of_the_checked_source(tmp_path):
    source = tmp_path / "mmap_dataset.py"
    source.write_text("ORIGIN = 'planted'\n")
    py_compile.compile(str(source),
                       invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    source.write_text("ORIGIN = 'reviewed'\n")

    module = load_official(source, sha256=hashlib.sha256(source.read_bytes()).hexdigest())

    assert module.ORIGIN == "reviewed"

import pytest
import yaml

from mdarepro.config import load_e0_config

GOOD = dict(model_name="pythia-14m", steps=[0, 1, 2000], seed=1234, device="cpu",
            prepend_bos=True, n_sequences=100, min_len=8, max_len=20,
            vocab_low=1, vocab_high=50277, output_dir="results/e0/pythia-14m")


def write(tmp_path, data):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_loads_a_valid_config(tmp_path):
    cfg = load_e0_config(write(tmp_path, GOOD))

    assert cfg.steps == (0, 1, 2000)
    assert cfg.model_name == "pythia-14m"


@pytest.mark.parametrize("change", [
    {"steps": []}, {"steps": [5, 5]}, {"steps": [-1]}, {"unknown_key": 1},
])
def test_rejects_bad_values_and_unknown_keys(tmp_path, change):
    with pytest.raises(ValueError):
        load_e0_config(write(tmp_path, {**GOOD, **change}))


def test_rejects_a_missing_key(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        load_e0_config(write(tmp_path, {k: v for k, v in GOOD.items() if k != "seed"}))

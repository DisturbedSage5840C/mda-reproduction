"""Compare one training gradient across devices and precisions (Gate A1 diagnosis)."""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from transformers import GPTNeoXForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdarepro.grad_check import compare_gradients, loss_and_gradients  # noqa: E402
from mdarepro.loss_bands import load_slice  # noqa: E402
from mdarepro.runlog import append_run, current_commit  # noqa: E402


def load_at(cfg: dict, ssd_root: Path, step: int) -> torch.nn.Module:
    if step == 0:
        source, extra = cfg["reference_model"], {"revision": "step0"}
    else:
        source, extra = ssd_root / cfg["checkpoint_dir"] / "model" / f"step{step}", {}
    return GPTNeoXForCausalLM.from_pretrained(
        source, local_files_only=True, torch_dtype=torch.float32, **extra)


def check_step(cfg: dict, ssd_root: Path, step: int, batch: torch.Tensor) -> dict:
    model = load_at(cfg, ssd_root, step).train()
    model.config.use_cache = False
    results, reference = {}, None
    for way in cfg["ways"]:
        dtype = torch.float16 if way["autocast"] == "fp16" else None
        loss, grads = loss_and_gradients(
            model.to(way["device"]), batch, dtype, loss_scale=way["loss_scale"],
            batch_size=cfg["batch_size"])
        reference = reference or grads
        results[way["name"]] = {"loss": loss, **compare_gradients(reference, grads)}
        logging.info("step %d %s: loss %.4f, gradient differs by %.4f (worst %s %.4f)",
                     step, way["name"], loss, results[way["name"]]["relative_difference"],
                     results[way["name"]]["worst_parameter"],
                     results[way["name"]]["worst_relative_difference"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ssd-root", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = time.monotonic()
    cfg = yaml.safe_load(args.config.read_text())
    torch.manual_seed(cfg["seed"])
    commit = current_commit(ROOT)
    record = json.loads((ROOT / "results/heldout/slice.json").read_text())
    batch = load_slice(ROOT / cfg["slice_data"], record)[:cfg["records"]]
    steps = {step: check_step(cfg, args.ssd_root, step, batch) for step in cfg["steps"]}
    output = ROOT / cfg["output"]
    output.write_text(json.dumps({"records": cfg["records"], "commit": commit,
                                  "steps": steps}, indent=2) + "\n")
    append_run(ROOT / "runs/run_table.csv",
               run_id=f"gradient-check-{datetime.now():%Y%m%d-%H%M%S}", commit=commit,
               config=str(args.config), seed=cfg["seed"], outcome="ok",
               wall_seconds=round(time.monotonic() - started, 1))


if __name__ == "__main__":
    main()

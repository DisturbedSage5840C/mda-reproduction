"""The released EK-FAC influence scoring, run on this Mac and resumable.

The released classes, probes and per-sample gradients are used as they are. Ours are the
loops around them: progress is saved per chunk, the eigendecomposition is done on the CPU,
and the Lambda pass is redone here because the released one creates a float64 tensor on
the device, which MPS does not have. Every sample's score is kept, so top-K is chosen later.
"""

import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THIRD_PARTY = Path(__file__).parents[1] / "third_party" / "Mechanistic-Data-Attribution"
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

from core import ekfac_fit, influence_phase2  # noqa: E402
from core.ekfac_blocks import EKFAC_QK_Head, EKFAC_QKVO_Head  # noqa: E402
from probes import get_probe  # noqa: E402

# (start record, count) -> tokens of shape (count, seq_length + 1)
Reader = Callable[[int, int], torch.Tensor]
_LAMBDA_SEED_OFFSET = 1_000_000  # keeps the two passes' pseudo-label draws apart


@dataclass(frozen=True)
class FitPlan:
    mode: str  # "qk" or "qkvo"
    layer: int
    head: int
    seq_length: int
    first_record: int
    n_records: int
    batch_size: int  # Lambda is fitted on gradients of batches this large
    micro_batch_size: int  # forward/backward size; does not change the result
    chunk_batches: int  # progress is saved after this many batches
    seed: int
    damping: float
    damping_alpha: float


def prepare_model(model, layer: int, head: int):
    """Gradients for the four weights of one attention layer only, as the release does."""
    model.cfg.use_attn_result = False
    model.cfg.track_head_grad_idx = head
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    attn = model.blocks[layer].attn
    for parameter in (attn.W_Q, attn.W_K, attn.W_V, attn.W_O):
        parameter.requires_grad = True
    return model


def _device(model) -> torch.device:
    return next(model.parameters()).device


def _new_ekfac(model, plan: FitPlan):
    cls = {"qk": EKFAC_QK_Head, "qkvo": EKFAC_QKVO_Head}[plan.mode]
    return cls(model.cfg.d_model, model.cfg.d_head, plan.damping, plan.damping_alpha)


def _save(path: Path, value: dict) -> None:
    """Write then rename, so a power cut never leaves half a file under the real name."""
    partial = path.with_name(path.name + ".partial")
    torch.save(value, partial)
    partial.replace(path)


def _check_plan(out_dir: Path, plan: FitPlan) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    record = out_dir / "plan.json"
    if record.exists():
        if json.loads(record.read_text()) != asdict(plan):
            raise ValueError(f"{record}: saved progress is for a different plan")
        return
    record.write_text(json.dumps(asdict(plan), indent=2))


def _batches(plan: FitPlan) -> list[tuple[int, int]]:
    end = plan.first_record + plan.n_records
    return [(start, min(plan.batch_size, end - start))
            for start in range(plan.first_record, end, plan.batch_size)]


def _micro_batches(read: Reader, plan: FitPlan, start: int, count: int):
    for offset in range(0, count, plan.micro_batch_size):
        size = min(plan.micro_batch_size, count - offset)
        yield read(start + offset, size), None


def _accumulate_covariances(model, read: Reader, plan: FitPlan, out_dir: Path):
    """Released stage 1A, one chunk at a time with the eigendecomposition held back."""
    path = out_dir / "covariances.pt"
    ekfac = _new_ekfac(model, plan)
    ekfac.finalize_eigendecomposition = lambda device=None: None
    done = 0
    if path.exists():
        saved = torch.load(path, map_location=_device(model), weights_only=True)
        ekfac.A_accum, ekfac.S_accum = saved["A"], saved["S"]
        ekfac.token_count, done = saved["tokens"], saved["done"]
    batches = _batches(plan)
    while done < len(batches):
        chunk = batches[done:done + plan.chunk_batches]
        torch.manual_seed(plan.seed + done)
        loader = (item for start, count in chunk
                  for item in _micro_batches(read, plan, start, count))
        ekfac_fit.stage1A_accumulate_AS(
            model, loader, ekfac, plan.layer, plan.head, plan.seq_length,
            model.cfg.d_model, model.cfg.d_head, torch.float32, _device(model))
        done += len(chunk)
        _save(path, {"A": ekfac.A_accum, "S": ekfac.S_accum,
                     "tokens": ekfac.token_count, "done": done})
    del ekfac.finalize_eigendecomposition
    return ekfac


def _on(value, device: torch.device):
    return [v.to(device) for v in value] if isinstance(value, list) else value.to(device)


def _eigendecompose(ekfac, device: torch.device) -> None:
    """The released eigendecomposition on the CPU (MPS has no eigh)."""
    cpu = torch.device("cpu")
    ekfac.A_accum, ekfac.S_accum = _on(ekfac.A_accum, cpu), _on(ekfac.S_accum, cpu)
    ekfac.finalize_eigendecomposition(device=cpu)
    ekfac.Q_A, ekfac.Q_S = _on(ekfac.Q_A, device), _on(ekfac.Q_S, device)


def _weight_blocks(model, plan: FitPlan, loss: torch.Tensor) -> list[torch.Tensor]:
    """d loss / d the head's weights, grouped as the EK-FAC blocks are."""
    attn = model.blocks[plan.layer].attn
    weights = [attn.W_Q, attn.W_K]
    if plan.mode == "qkvo":
        weights += [attn.W_V, attn.W_O]
    grads = [g[plan.head].float() for g in torch.autograd.grad(loss, weights)]
    return [torch.cat(grads[:2], dim=-1), *grads[2:]]


def _batch_gradient(model, read: Reader, plan: FitPlan, start: int, count: int):
    total = None
    for tokens, _ in _micro_batches(read, plan, start, count):
        with torch.enable_grad():
            logits = model(tokens[:, :plan.seq_length].to(_device(model)))
            labels = ekfac_fit.compute_pseudo_labels(logits)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels,
                                   reduction="sum")
            grads = _weight_blocks(model, plan, loss)
        total = grads if total is None else [t + g for t, g in zip(total, grads)]
    return total


def _fit_lambda(model, read: Reader, plan: FitPlan, ekfac, out_dir: Path) -> None:
    """Released stage 1B: squared batch gradients in the eigenbasis, per sequence."""
    path = out_dir / "lambda.pt"
    single = plan.mode == "qk"
    q_a = [ekfac.Q_A] if single else ekfac.Q_A
    q_s = [ekfac.Q_S] if single else ekfac.Q_S
    sums, done, sequences = [None] * len(q_a), 0, 0
    if path.exists():
        saved = torch.load(path, map_location=_device(model), weights_only=True)
        sums, done, sequences = saved["sums"], saved["done"], saved["sequences"]
    batches = _batches(plan)
    while done < len(batches):
        torch.manual_seed(plan.seed + _LAMBDA_SEED_OFFSET + done)
        chunk = batches[done:done + plan.chunk_batches]
        for start, count in chunk:
            grads = _batch_gradient(model, read, plan, start, count)
            squares = [(a.t() @ g @ s).pow(2) for a, g, s in zip(q_a, grads, q_s)]
            sums = [sq if old is None else old + sq for old, sq in zip(sums, squares)]
            sequences += count
        done += len(chunk)
        _save(path, {"sums": sums, "done": done, "sequences": sequences})
    values = [(total / sequences).flatten() for total in sums]
    ekfac.Lambda = values[0] if single else values


def fit_ekfac(model, read: Reader, plan: FitPlan, out_dir: Path):
    """Covariances, eigenvectors and Lambda for one head, resuming what `out_dir` holds."""
    out_dir = Path(out_dir)
    _check_plan(out_dir, plan)
    ekfac = _accumulate_covariances(model, read, plan, out_dir)
    vectors = out_dir / "eigenvectors.pt"
    # eigh may flip signs between machines, and saved Lambda sums belong to one basis
    if vectors.exists():
        saved = torch.load(vectors, map_location=_device(model), weights_only=True)
        ekfac.Q_A, ekfac.Q_S = saved["Q_A"], saved["Q_S"]
    else:
        _eigendecompose(ekfac, _device(model))
        _save(vectors, {"Q_A": ekfac.Q_A, "Q_S": ekfac.Q_S})
    _fit_lambda(model, read, plan, ekfac, out_dir)
    return ekfac


def probe_gradient(model, plan: FitPlan, probe: dict) -> list[torch.Tensor]:
    """The released probe, with its random sequences seeded."""
    torch.manual_seed(probe["seed"])  # the released copy-target probe ignores probe.seed
    config = {"target": {"layer": plan.layer, "head": plan.head}, "probe": probe}
    return list(get_probe(probe["type"])().compute_grad(model, config, plan.mode))


def precondition(ekfac, vector: list[torch.Tensor]) -> list[torch.Tensor]:
    """H^-1 v, block by block."""
    if isinstance(ekfac, EKFAC_QK_Head):
        return [ekfac.inverse_hvp(vector[0])]
    return [ekfac.inverse_hvp(i, block) for i, block in enumerate(vector)]


def sample_gradients(model, tokens: torch.Tensor, plan: FitPlan) -> tuple[list, float]:
    """The released per-sample gradient of the summed token loss."""
    compute = {"qk": influence_phase2.compute_sample_grads_qkonly,
               "qkvo": influence_phase2.compute_sample_grads_qkvo}[plan.mode]
    *grads, loss = compute(model, tokens, plan.layer, plan.head, plan.seq_length,
                           torch.float32, _device(model))
    return grads, loss


def score_samples(model, read: Reader, plan: FitPlan, probes: dict[str, list[torch.Tensor]],
                  out_dir: Path, chunk: int) -> None:
    """Write -<g, H^-1 v> for every record, one file per `chunk` records and probe.

    `probes` maps a name to its preconditioned vector. One backward pass serves all of them.
    """
    folders = {name: Path(out_dir) / name for name in probes}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    end = plan.first_record + plan.n_records
    for start in range(plan.first_record, end, chunk):
        count = min(chunk, end - start)
        file_name = f"scores_{start:010d}_{count}.npz"
        if all((folder / file_name).exists() for folder in folders.values()):
            continue
        records = read(start, count)
        scores = {name: np.empty(count) for name in probes}
        losses = np.empty(count)
        for i in range(count):
            grads, losses[i] = sample_gradients(model, records[i:i + 1], plan)
            for name, p in probes.items():
                scores[name][i] = -sum(
                    (g * q).sum() for g, q in zip(grads, p, strict=True)).item()
        for name, folder in folders.items():
            if not np.isfinite(scores[name]).all():
                raise FloatingPointError(f"non-finite influence score at records {start}+")
            partial = folder / f"partial_{start:010d}.npz"
            np.savez(partial, index=np.arange(start, start + count), score=scores[name],
                     loss=losses)
            partial.replace(folder / file_name)


def ranked(out_dir: Path, k: int) -> tuple[dict, dict]:
    """The `k` highest and `k` lowest scoring records, each most extreme first."""
    files = sorted(Path(out_dir).glob("scores_*.npz"))
    if not files:
        raise FileNotFoundError(f"{out_dir}: no scores")
    parts = [np.load(f) for f in files]
    table = {key: np.concatenate([part[key] for part in parts])
             for key in ("index", "score", "loss")}
    if not (np.diff(table["index"]) == 1).all():
        raise ValueError(f"{out_dir}: records are missing between score files")
    order = np.argsort(table["score"], kind="stable")

    def take(rows: np.ndarray) -> dict:
        return {key: value[rows] for key, value in table.items()}

    return take(order[::-1][:k]), take(order[:k])

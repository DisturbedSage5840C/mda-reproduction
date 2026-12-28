# Closest laptop-based reproduction plan

Decision date: 2026-12-17. This is the selected plan for the closest feasible
reproduction on the Apple M4 laptop, not a claim of bitwise equivalence to the
original CUDA run.

## Decision

Use the **official first 3,000 Pythia training steps**, the official Pythia-14M
architecture and hyperparameters, seed 1234, the official global batch of 1,024
sequences, and a locally implemented MPS training loop. Store source data and
all run artifacts on the external SSD.

Initialise from the public `EleutherAI/pythia-14m` `step0` weights. Run to step
2,100 first; extend to 3,000 only when the owner says so. Work that needs the
SSD starts on 2026-12-20.

This preserves the experimental quantities most relevant to the paper:

- token stream and sequence order;
- model size and architecture;
- seed, initialization family, optimiser, schedule, dropout, weight decay, and
  clipping;
- sequence length and global batch semantics;
- checkpoint steps and the project’s predeclared E1 evaluations.

It cannot preserve CUDA/NCCL/FlashAttention kernels. That is an unavoidable
numerical implementation difference on Apple hardware and must be logged with
every result.

## Alternatives considered

| Option | Data and recipe fidelity | Runs locally | Decision |
|---|---|---|---|
| Original GPT-NeoX/DeepSpeed with CUDA/NCCL/FlashAttention | Exact implementation | No: Apple MPS is not CUDA/NCCL | Impossible on this laptop |
| CPU-only GPT-NeoX | Higher code similarity, impractically slow | Partly | Rejected: MPS is materially faster and still differs from CUDA |
| MPS run on reduced/random data | Low data fidelity | Yes | Rejected as primary; useful only for unit tests |
| MPS run with full 602-GB corpus | Full corpus available | Yes with external storage | Unnecessary for the first 3,000 ordered steps |
| MPS loop + official first 3,000 ordered records | Highest feasible data/recipe fidelity | Yes | **Selected** |
| Remote NVIDIA GPU | Closest overall | Not laptop-only | Deferred; use only as a future sensitivity comparison |

## Why only the first official shard is needed

The official `utils/batch_viewer.py` reads records directly as
`dataset[start_iteration * 1024 : (end_iteration + 1) * 1024]`. Each record is
2,049 uint16 tokens. Therefore steps 0--2,999 use exactly the first 3,072,000
records: 12,589,056,000 bytes (11.724 GiB) of token payload. The source data is
sharded in 30-GB `.bin` files, so stage `document-00000-of-00020.bin` (30 GB)
and the official `document.idx` (1.757 GB). No merged duplicate is needed.

The reader must check that the maximum byte pointer among records 0--3,071,999
is within that first shard before any training. If it is not, download only the
additional official shard(s) that the index proves are required. This is a
validation gate, not an assumption.

## External SSD layout

After connecting the SSD, identify its mounted path with `df -h`; do not rely on
a hard-coded volume name. Use one directory such as:

```text
<external-ssd>/mda-reproduction/
  data/pythia-standard/
    document-00000-of-00020.bin
    document.idx
    manifest.json
  checkpoints/e1b-14m-mps/
  logs/e1b-14m-mps/
  cache/huggingface/
```

Require at least 100 GB free before the 50-step timing run and at least 200 GB
before the 3,000-step run. This leaves headroom for checkpoints, model exports,
logs, and failed-download recovery. Keep the data as a shard plus index; do not
create a 602-GB merged copy.

## MPS implementation contract

Use `transformers.GPTNeoXForCausalLM` instantiated from the official Pythia 14M
configuration values, not an arbitrary transformer. The required properties are
six 128-wide layers, four heads, 512-wide MLP, partial rotary factor 0.25,
parallel residual, untied embedding/unembedding, vocabulary 50,304, and context
length 2,048. Match Adam `(lr=1e-3, betas=(0.9,0.95), eps=1e-8)`, weight decay
0.1, gradient clip 1.0, cosine schedule to `1e-4`, and 1% warmup. The schedule
horizon is 143,000 steps (warmup 1,430), not the length of our run.

### Behaviour read from the training code

Read from GPT-NeoX v1.0 and DeeperSpeed commit `eb7f5cf`. That these are the
versions used to train Pythia is an assumption, not independently confirmed.

- The `"Adam"` optimizer setting runs FusedAdam in AdamW mode: weight decay is
  decoupled from the gradient (`torch.optim.AdamW`, not `torch.optim.Adam`).
- No weight decay on biases or LayerNorm parameters; decay on everything else,
  including the embedding and output matrices.
- The schedule steps after the optimizer. The first optimizer step has learning
  rate 0, and warmup gives step `k` the rate `1e-3 * (k - 1) / 1430`.
- After warmup the rate is `1e-3 / 2 * (cos(pi * (s - 1430) / 143000) + 1)`,
  floored at `1e-4`, where `s` counts successful optimizer steps. The divisor is
  143,000, not 143,000 - 1,430.
- Gradients are clipped by global norm to 1.0 after unscaling.
- Dynamic loss scaling: initial scale 2^12, window 1,000, minimum 1,
  hysteresis 2. An overflow skips the whole optimizer step (the moments and the
  schedule do not advance), but the batch is still consumed.
  Rule (Q16, decided 2026-12-28): `DynamicLossScaler` from DeeperSpeed `eb7f5cf`
  `loss_scaler.py`, ported in `mdarepro/loss_scaler.py`. The official fused path
  ignores hysteresis, so the two can skip different steps.

Run MPS with microbatch 1 and accumulate gradients for 1,024 microbatches before
each optimizer step. Divide each microbatch loss by 1,024 before backward so the
accumulated gradient matches a mean-loss global batch. Disable dropout and cache
as in the official configuration. Save model, optimizer, data step, scheduler,
Python/NumPy/Torch RNG, and MPS-relevant run metadata for resumability.

## Measured laptop feasibility

On this Apple M4 / 16-GB system, PyTorch 2.14.1 MPS ran a synthetic
microbatch-1 forward/backward update of the exact 14M HF GPT-NeoX architecture
in 0.260 seconds under fp16 autocast with fp32 parameters and Adam states plus
dynamic loss scaling (mean of four accumulated microbatches, after warmup).
This is selected because the official recipe also uses fp16 dynamic loss scaling.
At 1,024 accumulation passes this projects to 266.4 seconds per global step and
9.25 compute-days for 3,000 steps, excluding data I/O, checkpointing, scoring,
and thermal throttling. A larger-microbatch trial did not finish reliably, so it
is not part of the selected plan unless it passes the 50-step stability gate.

The mandatory 50-step timing run consumes only 0.195 GiB of token payload. Its
measured duration, maximum memory, temperature/throttling behaviour, and loss
trace determine whether the 3,000-step run should proceed.

Checked against the public weights (cached revisions, 2026-12-17): `step1` is
identical to `step0`, as a zero learning rate at the first step implies. The
public checkpoints are stored in fp16, so our weights are compared after casting
to fp16.

## Required gates before the run to step 2,100

1. External SSD is mounted, writable, and has the required free capacity.
2. Download checksums match the Hub LFS SHA-256 values.
3. Index-pointer check proves staged shards cover the first 3,000-step records.
4. A data-reader test returns byte-identical records to the official
   `batch_viewer.py` for selected start/end batches.
5. One MPS forward/backward update yields finite loss and gradients.
6. The 50-step run completes, creates a resumable checkpoint, and produces a
   monotonic data position with no repeated or skipped record.
7. The projected duration and external-SSD behavior are written to
   `COMPLETION_REPORT.md` and reported to the owner before the longer run.
8. Loss and weights at steps 1, 2, 4, 8, 16 and 32 are compared with the public
   checkpoints of the same step, and the differences are reported.

The run to 2,100 keeps a full resumable checkpoint every 25 steps plus the SPEC
E1 checkpoints. Step 3,000 needs a separate approval.

## Remaining fidelity limits

- CUDA fp16 plus fused FlashAttention operations will not equal MPS operations.
- The original distributed 32-GPU reduction order differs from sequential
  gradient accumulation; this can alter weights even with identical data.
- The published 14M YAML references a `pile_deduped` local path even though the
  official model table describes 14M as standard Pile. The primary run follows
  the standard model-card/table declaration and logs this source inconsistency.
- The held-out slice for Gate A1 is records 7,168,000 to 7,169,023 of the
  training stream, not a Pile validation set (SPEC amendment of 2026-12-17).
  The PolyPythia seed runs may use a different data order, so a few of these
  records may appear in their first 2,000 steps (not checked).

## Sources

- Official Pythia model and training-data instructions:
  https://github.com/EleutherAI/pythia
- Official 14M configuration:
  https://raw.githubusercontent.com/EleutherAI/pythia/main/models/14M/pythia-14m.yml
- Official standard pre-shuffled dataset:
  https://huggingface.co/datasets/EleutherAI/pile-standard-pythia-preshuffled

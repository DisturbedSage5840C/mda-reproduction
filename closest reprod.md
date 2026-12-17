# Closest reproduction plan

This is the closest feasible reproduction of the paper on this Apple M4 laptop.
It preserves the official Pythia-14M experiment inputs wherever laptop hardware
allows, while documenting the remaining unavoidable differences.

## Selected approach

Train Pythia-14M locally with an Apple-MPS-compatible PyTorch loop, using the
official first 3,000 Pythia training steps in their published order.

Preserve:

- 14M Pythia architecture: 6 layers, width 128, 4 heads, 32-dimensional heads;
- 2,048-token sequence length and 50,304-token vocabulary;
- seed 1234, initialised from the public `EleutherAI/pythia-14m` `step0` weights;
- Adam with decoupled weight decay (what GPT-NeoX's `"Adam"` setting runs):
  learning rate 1e-3, betas (0.9, 0.95), epsilon 1e-8;
- weight decay 0.1 (not on biases or LayerNorm), gradient clipping 1.0, no dropout;
- cosine schedule to 1e-4 with a horizon of 143,000 steps (warmup 1,430 steps).
  The horizon is the official one, not the length of our run;
- official global batch: 1,024 sequences / 2,097,152 tokens per optimizer step;
- official Pythia training-record order, checkpoints, and E1 evaluation plan.

Use microbatch 1 and accumulate 1,024 gradients before every optimizer update.
Each microbatch loss is divided by 1,024 before backward propagation, so the
accumulated gradient represents the official mean-loss global batch.

## Data staging on the external SSD

The full official standard Pile stream is about 602 GB, but the first 3,000
steps use only the first 3,072,000 fixed records. Each record contains 2,049
uint16 token IDs, so the payload for those steps is about 11.724 GiB.

The official data is stored in 30-GB shards. Stage the first official data shard
and the official index on the external SSD:

```text
<external-ssd>/mda-reproduction/
  data/pythia-standard/
    document-00000-of-00020.bin     # 30 GB
    document.idx                    # 1.76 GB
    manifest.json                   # checksums and provenance
  checkpoints/e1b-14m-mps/
  logs/e1b-14m-mps/
  cache/huggingface/
```

Before training, verify from the index that all first-3,000-step records point
inside the staged shard. Download an additional shard only if that check proves
one is necessary. Do not make a duplicate merged 602-GB dataset.

## Required order of work

Work that needs the external SSD (steps 1-4 and 6 onward) starts on 2026-12-20.
The training code and its tests are written before then.

1. Connect the external SSD and verify it is writable with at least 200 GB free.
2. Download the first official standard-Pile shard and index to the SSD.
3. Verify the Hub SHA-256 checksums.
4. Verify the local reader returns the same records as the official Pythia
   `batch_viewer.py` for selected batches.
5. Implement the MPS training loop and test a single finite forward/backward
   update.
6. Run 50 steps using exact data order, saving a fully resumable checkpoint.
   At steps 1, 2, 4, 8, 16 and 32, compare loss and weights with the public
   `pythia-14m` checkpoints of the same step and report the differences.
7. Record real timing, memory, thermals, SSD behavior, and loss trace.
8. Stop and report to the owner.
9. If approved, run to step 2,100 with a full resumable checkpoint every 25 steps,
   plus the SPEC E1 checkpoints and scores.
10. Extend to step 3,000 only when the owner says so.

## Held-out slice for Gate A1

Records 7,168,000 to 7,169,023 of the official stream (one global batch, the
batch of training step 7,000). None of our run's steps reach it. The index must
show that the range lies inside the staged shard, and its SHA-256 is recorded.
Public and own checkpoints are scored on the same records.

## Measured feasibility

On this M4 / 16-GB machine, a 14M GPT-NeoX microbatch of one 2,049-token record
took about 0.260 seconds for forward pass and backward pass under MPS fp16
autocast, with fp32 parameters/Adam states and dynamic loss scaling. This mirrors
the official fp16-with-dynamic-scaling policy and is more stable than storing
the model parameters directly in fp16. At 1,024 accumulation passes per official
global step, the projection is:

- about 266 seconds per optimizer step;
- about 6.5 compute-days for 2,100 steps and 9.25 for 3,000;
- plus checkpointing, E1 scoring, external-SSD I/O, and any thermal throttling.

The 50-step test is mandatory before committing to the full run.

## Safe speed improvements

These do not change the official token order, architecture, global batch,
optimizer schedule, or evaluation protocol:

1. Use MPS fp16 autocast with dynamic loss scaling and fp32 optimizer state.
   This is selected: it is closer to the published fp16 recipe and reduced the
   local projection to about 9.25 compute-days.
2. Memory-map the official source shard directly from the external SSD. Do not
   copy, retokenize, decompress, or dynamically shuffle records during training.
3. Keep the laptop on mains power, prevent sleep, and maintain sustained cooling.
   These improve wall-clock consistency without changing the experiment.
4. Test microbatch 2 during the mandatory 50-step run. If it remains stable for
   the full test and preserves the same 1,024-sequence global batch through 512
   accumulation passes, it is scientifically acceptable and may be faster. The
   preliminary larger-microbatch test was not reliable on this 16-GB machine,
   so microbatch 1 remains the safe default.
5. Treat compilation or kernel-selection changes as optional only after a
   fixed-input loss/gradient regression check. Do not use them if they introduce
   instability or a material numerical difference.

## Unavoidable differences from the original paper setup

The original Pythia implementation uses CUDA, NCCL, and FlashAttention on a
multi-GPU system. Apple MPS cannot run those components. Therefore this run is
the closest laptop reproduction, not a bitwise-identical execution. Different
kernel arithmetic and sequential gradient accumulation may change weights and
which heads become strongest, even with matching data and hyperparameters.

Results must report this implementation difference and must not claim exact
identity with the original CUDA training run.

## Source locations

- Official Pythia instructions: https://github.com/EleutherAI/pythia
- Official 14M configuration:
  https://raw.githubusercontent.com/EleutherAI/pythia/main/models/14M/pythia-14m.yml
- Official standard pre-shuffled data:
  https://huggingface.co/datasets/EleutherAI/pile-standard-pythia-preshuffled

The detailed reasoning, rejected alternatives, and validation gates are in
`notes/laptop_closest_reproduction.md`.

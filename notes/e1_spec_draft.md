# E1: training baseline (DRAFT, not the spec)

Drafted by the implementer on 2026-12-17 as a starting point for the planner, which
writes SPEC.md. Nothing here is decided. Items marked "proposed" are the
implementer's suggestions; the rest is taken from the roadmap and the paper.

## Aim

Retrain Pythia-14M so that later interventions have a baseline we control.

## Setup

| Item | Value |
|------|-------|
| Model | 6 layers, d_model 128, 4 heads, d_head 32, LR 1e-3 |
| Recipe (to be verified against Pythia before use) | AdamW betas 0.9/0.95, weight decay 0.1 (official config; an earlier draft said 0.01), cosine schedule, warmup 1% of 143,000 steps, seed 1234, 1024 sequences of 2048 tokens per step |
| Data | first 2000 steps of the public Pythia stream (standard or deduplicated: Q2) |
| Checkpoints | full training state every 100 steps |
| Scores | induction and previous-token score for every head, every 50 steps |
| Hardware | CUDA GPU, not chosen (Q1) |

## Gate A (roadmap Phase 1)

1. A no-intervention branch from a checkpoint matches the baseline.
2. The baseline loss curve and emergence step match public Pythia-14M within the
   spread seen across the PolyPythia seeds.

## Proposed, to make Gate A checkable

- Write down the tolerance for item 1 before running (bit-identical if the
  kernels are deterministic, otherwise a stated bound).
- Fix the emergence definition first (Q3).
- Compare emergence on the best of all heads, not on L3H3 alone: on the public
  model L3H1 is level with L3H3 (DISCREPANCIES.md D2), and a retrained model may
  give the role to another head.
- Reference values from E0, public 14M, seed 1234: L3H3 induction 0.06 at step
  1000 and 0.62 at step 2000; L2H2 previous-token 0.28 and 0.71.

## Out of scope

Masking, insertion and influence scores.

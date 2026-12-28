# Completion report

Last updated: 2026-12-17 (E1a public-seed head metrics complete)

## Purpose

This is the current implementation and experiment hand-off. It records what is
complete, the evidence location, active work, limitations, and the next
verifiable action. It is updated whenever a material project milestone completes.

## Completed

| Area | Status | Evidence |
|---|---|---|
| Third-party code audit | Complete, read-only | `notes/repo_map.md` |
| E0 public-checkpoint scoring | Complete | `results/e0/`, `runs/run_table.csv`, `RESULTS.md` |
| E0 per-sequence bootstrap | Complete | `results/e0/pythia-14m-robustness1000/` |
| E0 14M L3H3/L3H1 comparison | Complete | L3H3 - L3H1 = -0.0080; paired 95% CI [-0.0134, -0.0027] in `RESULTS.md` |
| E1 specification | Complete before E1 runs | `SPEC.md` |
| Paper-review rulings | Complete | `OPEN_QUESTIONS.md`, `DISCREPANCIES.md`, `RESULTS.md` |
| E1a runner | Complete and tested | `scripts/run_e1a.py`, `mdarepro/` |
| E1a 14M public-seed band | Complete | `results/e1a/pythia-14m/`, `RESULTS.md` |
| E1a 31M public-seed band | Complete | `results/e1a/pythia-31m/`, `RESULTS.md` |
| E1a 70M public-seed band | Complete | `results/e1a/pythia-70m/`, `RESULTS.md` |
| E1a 160M public-seed band | Complete | `results/e1a/pythia-160m/`, `RESULTS.md` |
| Copy-target index oracle | Complete | `tests/test_copy_target_indexing.py`, commit `f0697e0` |
| Direct versus released probe objective test | Complete | `tests/test_copy_target_indexing.py`, commit `822fd32` |
| Released configuration facts | Complete | `notes/repo_map.md`, commit `58c29fa` |
| E1b readiness investigation | Complete | `notes/e1b_readiness.md` |
| Closest laptop reproduction design | Complete; in use | `notes/laptop_closest_reproduction.md` |

## Current work

E1b, the Pythia-14M retrain on the Apple M4 (MPS), is running from step 50 to
step 2,100 (`configs/e1b_train.yaml`). Going on to 3,000 needs the owner's say-so.
At the measured speed the run ends around 3 January 2027.

### E1b 50-step test (28 December 2026)

- All 50 steps completed. Loss went from 11.005 to 10.488, with no overflow and
  no loss-scale change from 4096.
- About 242 s per step (12,239 s of wall time for the run). Thermal state stayed
  at 0 in the logged steps checked. MPS driver memory was about 4.2 GB.
- Resume check: steps 26 and 27, redone from the step 25 checkpoint, gave exactly
  the original losses.

Comparison with the public checkpoints (same held-out slice, fp32 scoring,
`results/compare/public_comparison.json`):

| Step | Own loss | Public loss | Largest weight gap | RMS weight gap | Gap / movement |
|---|---|---|---|---|---|
| 1 | 11.00671 | 11.00671 | 0 | 0 | n/a |
| 2 | 11.00594 | 11.00666 | 1.9e-6 | 9.2e-8 | 0.88 |
| 4 | 11.00212 | 11.00591 | 1.1e-5 | 1.8e-6 | 1.73 |
| 8 | 10.98538 | 10.98684 | 6.1e-5 | 8.7e-6 | 0.63 |
| 16 | 10.91763 | 10.92014 | 2.4e-4 | 2.8e-5 | 0.49 |
| 32 | 10.70024 | 10.70105 | 7.3e-4 | 8.6e-5 | 0.38 |

Losses track closely, but the weights are not identical from step 2 on. The cause
of the difference has not been investigated.

### Problems during staging

- The external SSD disconnected more than once, which interrupted the shard
  download and the comparison.
- The first full-size shard failed its SHA-256 check. A full comparison with the
  server found 49 wrong 64 KiB blocks between bytes 6,851,376,256 and
  6,854,587,520 and none elsewhere. The original blocks were backed up, the
  server's blocks written in, and the whole file then passed SHA-256. The cause
  was not established.

## Main findings so far

- The paper's models were retrained, so E0 public checkpoints are reference
  evidence, not a direct check of the paper's head identities.
- Across public 14M, 31M, 70M, and 160M seeds, best-head identity is not stable.
  The paper's named head is frequently not the best head at either checkpoint.
- This supports using the predeclared E1 target-head rule: select the best head
  in the project baseline and report paper heads alongside it.
- The released `current` copy-target setting is one logit position earlier than
  the paper index oracle; the released objective is a whole-model log-probability
  sum rather than a selected-head direct logit contribution.

## Known limitation

E1a held-out loss is not yet measured. SPEC E1 requires a fixed Pile validation
slice shared by public and retrained models. No such local, verifiable slice is
present. The original Pile validation endpoint currently fails TLS validation,
and no alternative corpus has been substituted. All E1a summary CSVs mark the
loss field unavailable explicitly.

E1b cannot run on the current workstation: it has no CUDA device and insufficient
storage for the roughly 561-GiB official standard Pile corpus.

The selected laptop plan stages only the official first 30-GB data shard plus
the 1.76-GB index, then trains the official first 3,000 ordered steps with MPS.
A synthetic MPS fp16-autocast benchmark projects about 9.25 compute-days for
those 3,000 steps with microbatch 1 and exact global-batch accumulation.

## Next work

1. Let the run reach step 2,100. It saves a resumable checkpoint every 25 steps,
   so it can be restarted with the same command after an interruption.
2. Compare the step 2,100 checkpoints with the public ones and evaluate the E1
   criteria.
3. Ask the owner whether to extend to 3,000.

## Verification

The test suite passed before the active 160M evaluation: `33 passed, 4
deselected`. Commit history and run rows use the project owner's GitHub identity
only.

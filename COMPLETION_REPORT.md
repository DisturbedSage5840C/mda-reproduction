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
| E1b readiness investigation | Complete; training not started | `notes/e1b_readiness.md` |
| Closest laptop reproduction design | Complete; awaits external SSD | `notes/laptop_closest_reproduction.md` |

## Current work

No experiment is currently running. E1a head metrics are complete for 14M,
31M, 70M, and 160M. Each size includes the original public run plus nine public
seed variants at steps 1000 and 2000, measured with 1,000 sequences and 10,000
sequence-bootstrap resamples.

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

1. Connect the external SSD, verify capacity/filesystem, then stage and checksum
   the minimum official source shard and index.
2. Implement the MPS-compatible exact-recipe trainer and run the required
   50-step timing/validation run before starting 3,000 steps.
3. Obtain and pin a fixed, verifiable Pile validation slice so E1a loss bands
   and Gate A1 can be evaluated.

## Verification

The test suite passed before the active 160M evaluation: `33 passed, 4
deselected`. Commit history and run rows use the project owner's GitHub identity
only.

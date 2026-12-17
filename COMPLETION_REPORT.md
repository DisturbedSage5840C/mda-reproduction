# Completion report

Last updated: 2026-12-17 (E1a 160M run in progress)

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

## Current work

E1a 160M is evaluating the original public run and seed variants 1--9 at steps
1000 and 2000. It uses 1,000 evaluation sequences and 10,000 sequence-bootstrap
resamples per head and metric. Results will be saved to
`results/e1a/pythia-160m/`, summarized in `RESULTS.md`, and committed/pushed on
completion.

## Main findings so far

- The paper's models were retrained, so E0 public checkpoints are reference
  evidence, not a direct check of the paper's head identities.
- Across public 14M, 31M, and 70M seeds, best-head identity is not stable.
  The paper's named head is frequently not the best head at either checkpoint.
- This supports using the predeclared E1 target-head rule: select the best head
  in the project baseline and report paper heads alongside it.

## Known limitation

E1a held-out loss is not yet measured. SPEC E1 requires a fixed Pile validation
slice shared by public and retrained models. No such local, verifiable slice is
present. The original Pile validation endpoint currently fails TLS validation,
and no alternative corpus has been substituted. All E1a summary CSVs mark the
loss field unavailable explicitly.

## Next work

1. Complete and record E1a 160M.
2. Add the E1a seed-band amendment to `SPEC.md` before any E1b work.
3. Add the requested probe-oracle and objective-difference tests without editing
   `third_party/`.
4. Document the official Pythia-14M training configuration, preshuffled Pile
   source, data size, and 50-step timing-run requirements. Do not start E1b
   training without CUDA hardware.

## Verification

The test suite passed before the active 160M evaluation: `33 passed, 4
deselected`. Commit history and run rows use the project owner's GitHub identity
only.

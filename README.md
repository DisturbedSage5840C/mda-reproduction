# mda-reproduction

An independent reproduction of *Mechanistic Data Attribution: Tracing the
Training Origins of Interpretable LLM Units* (Chen, Luo and Pan,
[arXiv:2601.21996](https://arxiv.org/abs/2601.21996), ICML 2026).

The authors' code is included as a git submodule in `third_party/`, pinned at
`faa0890` and never edited. The one install-time patch is described in
[PATCHES.md](PATCHES.md).

## Status (18 December 2026)

| Stage | What it asks | State |
|---|---|---|
| E0 | Do the heads named in the paper stand out on the public Pythia checkpoints? | Done |
| E1a | How much do head scores vary across the public PolyPythia seeds? | Head scores done for 14M, 31M, 70M, 160M; held-out loss done for 14M only |
| E1b | Retrain Pythia-14M with dense checkpoints on a laptop | Training code in progress; nothing trained yet |
| Phases 1-6 | Attribution and interventions | Not started |

No gate has been attempted, so this repository does not yet confirm or refute
the paper.

### What has been found so far

- **14M matches.** At step 2000 the paper's induction head L3H3 (score 0.62)
  and previous-token head L2H2 (0.71) stand out, although L3H1 is level with
  L3H3.
- **Beyond 14M the E0 result is inconclusive.** On the public 31M, 70M and 160M
  models most of the paper's heads do not show the behaviour. The paper trained
  its own models, so this is not evidence that its head indices are wrong.
- **Head indices move with the seed.** Across ten public 14M runs at step 2000,
  seven different heads came out as the best induction head.
- **Held-out loss, 14M, ten public runs:** 5.1123 (SD 0.0239) at step 1000 and
  4.0799 (SD 0.0267) at step 2000. The original `pythia-14m` has the highest
  loss of the ten at both steps; the cause is not known.

Full tables, run ids and caveats are in [RESULTS.md](RESULTS.md). Differences
from the paper are logged in [DISCREPANCIES.md](DISCREPANCIES.md).

## Setup

Needs `git` and [`uv`](https://docs.astral.sh/uv/). The environment uses
Python 3.10.

```bash
git clone https://github.com/DisturbedSage5840C/mda-reproduction
cd mda-reproduction
git submodule update --init
scripts/setup_env.sh
```

## Tests

```bash
.venv/bin/python -m pytest              # offline tests
.venv/bin/python -m pytest -m network   # only the tests that download checkpoints
```

## Running the experiments

The scripts download public checkpoints or byte ranges of the official dataset,
and write into `results/`, so a rerun overwrites the committed files.

```bash
# E0: head scores for one config, then the summary table
.venv/bin/python scripts/run_e0.py --config configs/e0_pythia14m.yaml
.venv/bin/python scripts/summarize_e0.py

# E1a: head scores across the public seeds (size: 14m, 31m, 70m or 160m)
.venv/bin/python scripts/run_e1a.py --size 14m --device mps

# Held-out loss: pin the data slice (about 4 MB), then score the ten runs
.venv/bin/python scripts/pin_heldout.py --config configs/heldout_slice.yaml
.venv/bin/python scripts/score_heldout.py --config configs/heldout_scoring.yaml
```

`--device mps` is for Apple silicon; leave it out to run `run_e1a.py` on the
CPU. The held-out scoring config is set to `mps`, and took about 22 minutes on
a 16 GB M4.

## Tracing a number to its code

E0 and the held-out-loss runs add a row to
[runs/run_table.csv](runs/run_table.csv) with the git commit they ran from.
The E1a head-score runs have no run-table row yet; their results are tied to
the code only by the git history. The history was rewritten once before
publication, and [runs/hash_map.csv](runs/hash_map.csv) maps old commit hashes
to new ones.

## Layout

| Path | Contents |
|---|---|
| `mdarepro/` | Package code |
| `scripts/` | Entry points and environment setup |
| `configs/` | Experiment configs |
| `tests/` | pytest suite |
| `results/` | CSVs, plots and records from runs |
| `runs/` | Run table and logs |
| `notebooks/` | E0 notebook |
| `notes/` | Plans, readiness review and a map of the authors' code |
| `third_party/` | The authors' code (submodule) |

## Documents

| File | Purpose |
|---|---|
| [SPEC.md](SPEC.md) | Acceptance criteria, changed only by dated amendment |
| [RESULTS.md](RESULTS.md) | Measured numbers |
| [TASKS.md](TASKS.md) | What is done and what is open |
| [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) | Decisions still needed |
| [DISCREPANCIES.md](DISCREPANCIES.md) | Differences from the paper |
| [ENVIRONMENT.md](ENVIRONMENT.md) | Hardware and software versions |
| [COMPLETION_REPORT.md](COMPLETION_REPORT.md) | Running hand-off report |
| [notes/laptop_closest_reproduction.md](notes/laptop_closest_reproduction.md) | The E1b laptop plan |

In these documents, the **planner** decides and interprets, the **implementer**
builds and runs, and the **owner** is the person running the project.

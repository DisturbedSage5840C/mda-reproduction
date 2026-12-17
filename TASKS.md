# Tasks

The planner owns the plan; the implementer ticks what is in the repository.

## Phase 0

- [x] (Build) Project repository, paper repository pinned in third_party/, Python 3.10
      environment, import works on CPU
- [x] (Build) E0 on public Pythia checkpoints (14M all published steps up to 2000;
      31M, 70M, 160M on a reduced step set)
- [x] (Build) E0 notebook: notebooks/e0.ipynb
- [x] (Build) OPEN_QUESTIONS.md, DISCREPANCIES.md, RESULTS.md
- [x] (Build) Draft of the E1 spec page for the planner: notes/e1_spec_draft.md
- [x] (Plan) SPEC.md, first page for E1 with acceptance criteria
- [x] (Build) Review SPEC.md for feasibility: notes/e1b_readiness.md and
      notes/laptop_closest_reproduction.md

## E1

- [x] (Build) E1a public-seed head-score bands (results/e1a/)
- [x] (Build) E1a held-out-loss bands on the fixed slice, 14M (results/heldout/)
- [ ] (Build) E1a held-out-loss bands on the fixed slice, 31M, 70M and 160M
- [ ] (Build) E1b training code and tests (MPS)
- [ ] (Build) E1b data staging on the external SSD (from 2026-12-20)
- [ ] (Build) E1b 50-step run, then report to the owner
- [ ] (Build) E1b run to step 2,100 (needs approval)

## Next for Code

- [x] notes/repo_map.md: map of the paper's code (needed before Phase 2)
- [ ] Phase 1 data dump and training loop (blocked on Q1 and Q2)

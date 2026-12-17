# Status report and hand-off to the planner (2026-12-17)

Measured against the project roadmap (kept locally). "Planner" decides and
interprets, "implementer" builds and runs, "owner" is the person running the
project.

## 1. Where the project is

Phase 0 is partly done. The implementer's Phase 0 build items are finished. The
planner's and owner's items are open, so the Phase 0 milestone ("every [verify]
item resolved or logged as an open question") is not met. Phases 1-6 have not
started. No gate (A, B, C) has been attempted.

| Experiment | Status |
|---|---|
| E0 head scores of public checkpoints | run; verdict not written |
| E1 retrain Pythia-14M baseline | draft only (notes/e1_spec_draft.md), nothing trained |
| E2-E10 | not started |

## 2. Done

| Roadmap item | What exists |
|---|---|
| Repository with standing rules | public repository; history is under the owner's identity only |
| Paper code pinned and unmodified | third_party/ submodule at faa0890; one install-time patch (PATCHES.md P1) |
| Python 3.10 environment | scripts/setup_env.sh, requirements.lock.txt, ENVIRONMENT.md; imports work on CPU |
| E0 on public checkpoints | mdarepro/, 6 configs; 14M at all published steps to 2000 plus late steps; 31M, 70M, 160M at fewer steps |
| E0 notebook | notebooks/e0.ipynb, results/e0/ |
| Run table with commit hashes | runs/run_table.csv (old-to-new hashes in runs/hash_map.csv) |
| Records | OPEN_QUESTIONS.md, DISCREPANCIES.md (D1-D4), RESULTS.md, TASKS.md |
| Tests | tests/ (network tests run with `-m network`) |

## 3. What E0 found

- **14M previous-token head L2H2 stands out**: first of 24 heads, 0.28 at step
  1000 and 0.71 at step 2000.
- **14M induction head L3H3 is level with L3H1**: 0.06 at step 1000 (rank 6),
  0.62 at step 2000 (seed 1234, rank 1). With seed 4321 it is second
  (0.61 against L3H1 0.62). (D2, Q7)
- **At 31M, 70M and 160M five of the six paper heads do not stand out** on the
  public checkpoints. Only 31M L3H0 matches. A separate hand check with the
  Hugging Face model gave the same top heads. Untested explanation: the paper's
  indices come from the authors' own retrained models. (D3, Q15)
- Our induction formula was first wrong (averaged over L positions, not
  i = 1..L-1) and was fixed in commit 42e48f1. The paper has it in Appendix C;
  the roadmap cites Appendix D. (D4)
- **Gate A problem**: public checkpoints exist at steps 512, 1000 and 2000 with
  nothing between, so they cannot place emergence to within 100 steps. Gate A in
  roadmap section 6.4 needs rewording (see 4.3).

## 4. What the planner has to do next

Do these in order. Items 4.1-4.3 unblock Phase 1.

### 4.1 Check the [verify] items against the paper PDF

The roadmap's numbers came through a summarising tool. For each, answer from the
PDF or write "not stated".

- [ ] Appendix E tables: head, window, batch, samples, top-K, insertion step for
      every model. For 14M: is the window 1000-1999 and insertion at step 900?
- [ ] Appendix E.3 / section 6.3: does insertion replace or add, how is it spread
      over steps, in what mix (Q9, Q14)
- [ ] Which Pile variant, and how the 2000-step data was obtained (Q2)
- [ ] The emergence definition behind "delay" and "acceleration" (Q3)
- [ ] Seeds per curve and any error bars (Q8)
- [ ] Appendix C/D test sequences: lengths, repeats, count, BOS, and what the
      previous-token score is measured on (Q5, Q6)
- [ ] How a masked sample is removed from the loss (Q10)
- [ ] The checkpoint at which influence is computed (Q11)
- [ ] "Excluded for masking" in the 160M top-K (Q12)
- [ ] Eq. 1 and Eq. 2 match roadmap section 3.1
- [ ] Section 5.3 windows and the 95% masking result; Table 2 numbers;
      Appendix G.1 ranking stability; limitations not listed in roadmap 8.5
- [ ] Abstract wording: "LaTeX and HTML" or "LaTeX, XML" (Q13)

### 4.2 Rule on the open questions

The proposals are the implementer's suggestions, not decisions.

| ID | Question | Proposal | Needed by |
|----|----------|----------|-----------|
| Q2 | Standard or deduplicated Pile | standard for 14M, the only public variant | Phase 1 |
| Q3 | Emergence definition | roadmap default D7, fixed before any run | Phase 1 |
| Q5 | BOS token in test sequences | keep it, unless Appendix C says otherwise | Phase 1 |
| Q6 | Sequences for previous-token score | keep repeated random tokens | Phase 1 |
| Q7 | L3H3 or L3H1 | keep L3H3 as target, record L3H1 in every run | Phase 2 |
| Q8-Q11 | Seeds, insertion, masking, checkpoint | defaults D3-D6, unless the PDF differs | Phase 3 |
| Q15 | Target heads at 31M and above | choose from our own baselines, report paper indices too | Phase 4 |

### 4.3 Write SPEC.md, E1 first

Start from notes/e1_spec_draft.md. One page per experiment with exact inputs,
outputs, success criterion and a date, written before the run. E1 needs:

- the training recipe from the Pythia configs (optimiser, warmup, decay,
  precision, initialisation, seed);
- a new Gate A criterion. Proposal: no-op branch reproduces the baseline; loss
  and both head scores at steps 1000 and 2000 fall within the PolyPythia seed
  spread, with the tolerance stated beforehand. PolyPythia's checkpoint steps and
  spread still have to be checked.

Then E2-E6 (scoring, categorising, deletion, insertion, ablations) with Gates B
and C. E7-E10 can wait.

### 4.4 Write verdicts

- RESULTS.md: verdict on E0.
- DISCREPANCIES.md: final wording and status for D2 and D3.

## 5. What the owner has to decide

1. **Compute (Q1), the main blocker.** The local machine has no NVIDIA GPU. The
   roadmap's rough estimate for Tier 1 is about 100 GPU-hours.
2. Which tier to aim for.
3. Whether to email the corresponding author (Liangming Pan) about defaults
   D2-D4 and the number of seeds.
4. Read arXiv 2601.21996 v2, sections 1-6, with the planner.

## 6. What the implementer does after that

1. Review SPEC.md for feasibility (last open Phase 0 build item).
2. Phase 1: dump the first 2000 steps of data with checksums, write the training
   loop, run E1, present Gate A for review.

Not blocked by any decision, and ready now: notes/repo_map.md (needed before
Phase 2).

## 7. Prompt to give the planner

Attach this report, the roadmap PDF and the paper PDF.

> I am reproducing arXiv 2601.21996 (Mechanistic Data Attribution). Read the
> attached status report. Do section 4 in order. For 4.1 answer from the paper
> pages only and say "not stated" where they do not say. For 4.2 decide each
> question or tell me what you still need. For 4.3 give me the full SPEC.md text
> for E1. Do not say anything replicated unless its stated criterion is met.

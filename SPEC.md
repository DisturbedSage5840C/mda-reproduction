# SPEC.md

Status: written before any E1 run. Edit only by dated amendment (see end), and never after looking at E2 or later results.

## E1: baseline retrain of Pythia-14M with dense checkpoints, and Gate A

### Why
App. E.1 of the paper says its models were trained from scratch. The public checkpoints only exist at steps 0, 1, 2, ... 512, 1000, 2000, ... so emergence cannot be timed to +-100 steps from them. E1 builds our own baseline and decides whether our pipeline is trustworthy enough to start interventions (Gate A).

### Inputs (to be pinned in ENVIRONMENT.md before launch)
- Architecture and hyperparameters: Pythia-14M config from the official repo (6 layers, d_model 128, 4 heads, batch 1024 x 2048 tokens, seed 1234).
- Data: standard Pile, official preshuffled order for seed 1234 if available (assumption, not stated by the paper, log as D-entry). If the official order is unavailable, log that and use a documented shuffle.
- Evaluation sequences: the paper's sampler (R=2, L ~ U[8,20], ids 1..50276, BOS prepended, 100 sequences, fixed seed). A 1000-sequence set for bootstrap intervals. Held-out loss on a fixed slice of the Pile validation data, same slice for public and own checkpoints.
- Heads tracked: every head. Scores per head: induction (App. C formula), previous-token (primary: i.i.d. random tokens, length 2L; secondary: duplicated).

### Part E1a (no GPU, can start now): public-seed reference band
For 14M, 31M, 70M, 160M: pythia-{size} (seed 1234) and pythia-{size}-seed1..9 from PolyPythia, at steps 1000 and 2000 (and 512 if available).
Record, per model and step: held-out loss, all-head induction and previous-token scores, the best induction head (layer, head), the best previous-token head, the score and rank of the paper's heads (Tables 4 and 5).
Derive, per size and step: mean, SD, min, max (10 runs) for loss, best-head induction, best-head previous-token.
Output: results/e1a/ (CSV) plus a short RESULTS.md section. The band numbers are written into this SPEC by amendment BEFORE E1b is launched.
Question E1a answers: are the best-head indices stable across seeds? Report the fraction of seeds in which the best induction head and best previous-token head match the paper's indices.

### Part E1b (needs one GPU): retrain
1. Timing run of 50 steps. Report projected wall time and cost for 3000 steps. If the projection exceeds what the user has approved, stop and ask.
2. Train seed 1234 to step 3000.
3. Save model-only checkpoints every 50 steps from 0 to 3000, and full training state (model, optimizer, data position, RNG) at steps 500, 600, 700, 800, 900 (the paper's insertion steps for 14M are 500 and 900).
4. Score every checkpoint (all heads, both metrics, held-out loss).
5. Branch test (no-op): resume from the step-800 full state with the insertion and masking code path enabled but empty (zero samples, zero masks). Train to step 2000. Score at 1000, 1500, 2000.

### Gate A: criteria (fixed now)
Let band(metric, step) be [min - SD, max + SD] from the 10 public runs in E1a. Best head means the head with the highest score at that step in the run being tested.

- A1 loss: our baseline's held-out loss at steps 1000 and 2000 lies inside band(loss).
- A2 mechanism: our baseline's best-head induction score and best-head previous-token score at steps 1000 and 2000 each lie inside their band.
- A3 timing: on our dense curve (best induction head), t_10 in [900, 1500] and t_40 in [1300, 2100]. These ranges come from the paper's prose (transition "between step 1200 and 2000", window 1000-1999) widened by the 100-step grid and by seed variation we cannot measure from public checkpoints.
  t_10 = first checkpoint with score > 0.10. t_40 = first checkpoint with score >= 0.40. This definition is ours; the paper gives prose only.
- A4 no-op branch: at steps 1000, 1500 and 2000, |no-op minus plain| on loss, best-head induction and best-head previous-token is <= 0.25 x the public SD of that metric. If this fails because of GPU nondeterminism, measure it with two plain reruns, write the measured floor into an amendment, and rerun A4 once. Never loosen the threshold after seeing intervention results.
- A5 no-BOS check: recompute A2 and A3 without BOS. If either outcome flips, log a discrepancy and report both.

### Outcomes
- **PASS**: A1, A2, A3, A4 all hold. Interventions (E2 onward) may start.
- **PASS (pipeline only)**: A1, A2, A4 hold, A3 fails. The pipeline is trustworthy but our emergence window differs from the paper's. Re-derive windows from our own curve (using the rule in App. C: leaves ~0.1, reaches 0.4-0.5) before E2, and log the difference.
- **FAIL**: A1 or A2 or A4 fails. Stop, find the cause (data order, config, eval code), do not start interventions.
- Never write "replicated" or "matches the paper" for a result unless the criterion above that states it is met. A result with no stated criterion is described, not graded.

### Target-head rule (Q15)
Our induction target = argmax induction score at the last window step on our own baseline. Previous-token target = argmax previous-token score at the same step. Tie-break: lower layer, then lower head. Paper heads (L3H3, L2H2 for 14M) are reported alongside. If the rule picks a different head than the paper, E2 runs both.

### Probe variants (fixed now, used from E2 on)
Three probe variants are implemented in our own code (never by editing third_party/) and run on the 14M window, with top-K overlap between them reported before any intervention:
- P1 = released behaviour: log-prob objective, `induction_match: "current"`, as in the shipped configs.
- P0 = same code with `induction_match: "previous"` (the paper's rho(t) indexing, log-prob objective).
- P2 = paper A.3 literal: direct logit contribution of the head to y_t = x_{rho(t)+1}.
Primary for grading the paper's claims: P1, because it is what the released configs would have produced. P0 and P2 are graded separately. A claim counts as replicated only for the variant(s) where its stated criterion is met. If P1 works and P0/P2 do not, that is reported as a finding about the released setting, not hidden.

### Out of scope for E1
Insertion semantics (Q9), masking semantics (Q10), influence checkpoint (Q11): to be fixed in the E3/E4 specs, after the author questions are answered or after defaults are chosen and logged.

### Amendment log
(date, what changed, why, whether any intervention result had been seen: must be "no")

- 2026-12-17 — Added E1a head-score bands from 10 public PolyPythia runs at
  steps 1000 and 2000; no intervention result had been seen: no. Head-score
  bands are recorded in `RESULTS.md`. Held-out-loss bands remain unavailable:
  the specified fixed Pile validation slice was not locally available and was
  not replaced with another corpus. Therefore A1 cannot be evaluated until that
  dataset is obtained; A2 can use the recorded head-score bands.
  (Clarification added later the same day: the wording "no intervention result
  had been seen: no" above means that none had been seen.)

- 2026-12-17 — Laptop run plan and held-out slice, from the owner's
  instructions; no intervention result seen: yes (true: no intervention has
  been run, so none has been seen).
  - E1b runs on an Apple M4 laptop (MPS) instead of a CUDA GPU, because no GPU
    is available. Plan: `notes/laptop_closest_reproduction.md`.
  - The learning-rate schedule horizon is 143,000 steps (warmup 1,430), as in
    the official config, whatever the length of our run.
  - E1b starts from the public `EleutherAI/pythia-14m` `step0` weights. In the
    50-step timing run, loss and weights at steps 1, 2, 4, 8, 16 and 32 are
    compared with the public checkpoints and the differences are reported.
  - "Held-out loss on a fixed slice of the Pile validation data" is replaced by:
    records 7,168,000 to 7,169,023 of the official training stream (the batch of
    step 7,000; 1,024 records of 2,049 tokens), mean next-token cross-entropy,
    the same records for public and own checkpoints. The index must show the
    range is inside the first shard; indices and SHA-256 are recorded in the
    repository. Reason: the validation set was not available. Limit: the
    PolyPythia seed runs may use a different data order (not checked), so a few
    of these records may be among their first 2,000 batches.
  - E1b trains to step 2,100 first (covers A3's upper bound), with a full
    resumable checkpoint every 25 steps in addition to the E1b checkpoints.
    Model-only checkpoints are also saved at steps 1, 2, 4, ... 512 for the
    public comparison. Training continues to 3,000 only on the owner's say-so.
  - Gate A criteria and thresholds are unchanged.
- 2026-12-18 — Held-out-loss bands for Pythia-14M (E1a), written before the E1b
  launch; no intervention result seen: yes (true: no intervention has been run,
  so none has been seen). Mean next-token cross-entropy on the held-out slice
  (records 7,168,000 to 7,169,023), fp32 on MPS, ten public runs, sample SD:

  | Step | Mean | SD | A1 band [min - SD, max + SD] |
  |---:|---:|---:|---|
  | 1000 | 5.1123 | 0.0239 | 5.0685 to 5.1972 |
  | 2000 | 4.0799 | 0.0267 | 4.0313 to 4.1721 |

  A1 uses the unrounded values in `results/heldout/bands.json`. This replaces the
  statement above that the held-out-loss bands were unavailable. The criteria
  are unchanged.

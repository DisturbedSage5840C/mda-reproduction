# Results

Numbers are recorded by the implementer. Verdicts are left to the planner.

## E0: head scores of the public Pythia checkpoints

Question: do the heads named in the paper (Tables 4 and 5) stand out?

Setup: 100 sequences of repeated random tokens, block length 8-20, BOS
prepended, seed 1234 unless the run name says otherwise. Induction score as in
Appendix C. Full per-head scores and plots are in results/e0/, and
notebooks/e0.ipynb shows them.

Runs behind the table (all from a clean tree):

| Run | Run id | Commit |
|-----|--------|--------|
| pythia-14m | e0-20261217T121502Z | 42e48f1 |
| pythia-14m-seed4321 | e0-20261217T121753Z | db01a1d |
| pythia-14m-late | e0-20261217T121801Z | db01a1d |
| pythia-31m | e0-20261217T121827Z | db01a1d |
| pythia-70m | e0-20261217T121635Z | db01a1d |
| pythia-160m | e0-20261217T121703Z | db01a1d |

The E0 code is the same at both commits.

Other rows in the run table are superseded and kept: the first seven used the
earlier induction average (DISCREPANCIES.md D4), and three marked `-dirty`
(seed4321, late, 31m at 12:15-12:16) were started with uncommitted edits in the
tree. Their clean reruns produced byte-identical CSVs. One 70M run that was
stopped by hand has no row.

Regenerate the table with `.venv/bin/python scripts/summarize_e0.py`. It shows
the paper's head, its rank among all heads, and the top head (steps from 1000).

| Run | Metric | Step | Paper head | Score | Rank | Top head | Top score |
|---|---|---|---|---|---|---|---|
| pythia-14m | induction | 1000 | L3H3 | 0.06 | 6 of 24 | L5H2 | 0.07 |
| pythia-14m | induction | 2000 | L3H3 | 0.62 | 1 of 24 | L3H3 | 0.62 |
| pythia-14m | prev_token | 1000 | L2H2 | 0.28 | 1 of 24 | L2H2 | 0.28 |
| pythia-14m | prev_token | 2000 | L2H2 | 0.71 | 1 of 24 | L2H2 | 0.71 |
| pythia-14m-late | induction | 1000 | L3H3 | 0.06 | 6 of 24 | L5H2 | 0.07 |
| pythia-14m-late | induction | 2000 | L3H3 | 0.62 | 1 of 24 | L3H3 | 0.62 |
| pythia-14m-late | induction | 3000 | L3H3 | 0.73 | 1 of 24 | L3H3 | 0.73 |
| pythia-14m-late | induction | 4000 | L3H3 | 0.80 | 1 of 24 | L3H3 | 0.80 |
| pythia-14m-late | induction | 5000 | L3H3 | 0.78 | 1 of 24 | L3H3 | 0.78 |
| pythia-14m-late | induction | 10000 | L3H3 | 0.79 | 1 of 24 | L3H3 | 0.79 |
| pythia-14m-late | induction | 20000 | L3H3 | 0.81 | 1 of 24 | L3H3 | 0.81 |
| pythia-14m-late | induction | 50000 | L3H3 | 0.86 | 2 of 24 | L3H1 | 0.87 |
| pythia-14m-late | induction | 143000 | L3H3 | 0.81 | 2 of 24 | L3H1 | 0.86 |
| pythia-14m-late | prev_token | 1000 | L2H2 | 0.28 | 1 of 24 | L2H2 | 0.28 |
| pythia-14m-late | prev_token | 2000 | L2H2 | 0.71 | 1 of 24 | L2H2 | 0.71 |
| pythia-14m-late | prev_token | 3000 | L2H2 | 0.74 | 1 of 24 | L2H2 | 0.74 |
| pythia-14m-late | prev_token | 4000 | L2H2 | 0.78 | 1 of 24 | L2H2 | 0.78 |
| pythia-14m-late | prev_token | 5000 | L2H2 | 0.80 | 1 of 24 | L2H2 | 0.80 |
| pythia-14m-late | prev_token | 10000 | L2H2 | 0.90 | 1 of 24 | L2H2 | 0.90 |
| pythia-14m-late | prev_token | 20000 | L2H2 | 0.92 | 1 of 24 | L2H2 | 0.92 |
| pythia-14m-late | prev_token | 50000 | L2H2 | 0.93 | 1 of 24 | L2H2 | 0.93 |
| pythia-14m-late | prev_token | 143000 | L2H2 | 0.91 | 1 of 24 | L2H2 | 0.91 |
| pythia-14m-seed4321 | induction | 2000 | L3H3 | 0.61 | 2 of 24 | L3H1 | 0.62 |
| pythia-14m-seed4321 | prev_token | 2000 | L2H2 | 0.71 | 1 of 24 | L2H2 | 0.71 |
| pythia-31m | induction | 1000 | L4H3 | 0.07 | 11 of 48 | L4H1 | 0.33 |
| pythia-31m | induction | 2000 | L4H3 | 0.03 | 31 of 48 | L4H1 | 0.75 |
| pythia-31m | induction | 5000 | L4H3 | 0.01 | 38 of 48 | L4H1 | 0.82 |
| pythia-31m | induction | 143000 | L4H3 | 0.01 | 35 of 48 | L4H1 | 0.75 |
| pythia-31m | prev_token | 1000 | L3H0 | 0.56 | 1 of 48 | L3H0 | 0.56 |
| pythia-31m | prev_token | 2000 | L3H0 | 0.94 | 1 of 48 | L3H0 | 0.94 |
| pythia-31m | prev_token | 5000 | L3H0 | 0.95 | 1 of 48 | L3H0 | 0.95 |
| pythia-31m | prev_token | 143000 | L3H0 | 0.90 | 1 of 48 | L3H0 | 0.90 |
| pythia-70m | induction | 1000 | L4H3 | 0.09 | 9 of 48 | L3H6 | 0.76 |
| pythia-70m | induction | 2000 | L4H3 | 0.05 | 15 of 48 | L3H6 | 0.87 |
| pythia-70m | induction | 5000 | L4H3 | 0.05 | 14 of 48 | L3H6 | 0.90 |
| pythia-70m | induction | 143000 | L4H3 | 0.08 | 12 of 48 | L3H6 | 0.86 |
| pythia-70m | prev_token | 1000 | L3H3 | 0.06 | 44 of 48 | L2H1 | 0.95 |
| pythia-70m | prev_token | 2000 | L3H3 | 0.09 | 27 of 48 | L2H1 | 0.93 |
| pythia-70m | prev_token | 5000 | L3H3 | 0.08 | 30 of 48 | L2H1 | 0.95 |
| pythia-70m | prev_token | 143000 | L3H3 | 0.05 | 36 of 48 | L2H1 | 0.90 |
| pythia-160m | induction | 1000 | L5H10 | 0.25 | 8 of 144 | L4H6 | 0.82 |
| pythia-160m | induction | 2000 | L5H10 | 0.24 | 7 of 144 | L4H6 | 0.91 |
| pythia-160m | induction | 5000 | L5H10 | 0.23 | 11 of 144 | L4H6 | 0.94 |
| pythia-160m | induction | 143000 | L5H10 | 0.19 | 25 of 144 | L4H6 | 0.95 |
| pythia-160m | prev_token | 1000 | L4H10 | 0.04 | 144 of 144 | L3H2 | 0.94 |
| pythia-160m | prev_token | 2000 | L4H10 | 0.04 | 142 of 144 | L3H2 | 0.96 |
| pythia-160m | prev_token | 5000 | L4H10 | 0.04 | 142 of 144 | L3H2 | 0.97 |
| pythia-160m | prev_token | 143000 | L4H10 | 0.04 | 136 of 144 | L3H2 | 0.95 |

## E0 robustness: Pythia-14M, step 2000

A separate run of 1,000 repeated-random sequences (seed 1234) saves all
per-sequence per-head values in `results/e0/pythia-14m-robustness1000/
per_sequence_scores.npz`. The score CSV reports 10,000-resample percentile
95% bootstrap intervals for every head and both metrics.

For induction, L3H3 was 0.6136 (95% CI [0.6057, 0.6215]) and L3H1 was 0.6216
(95% CI [0.6160, 0.6272]). Their paired per-sequence difference, L3H3 minus
L3H1, was -0.0080 (95% CI [-0.0134, -0.0027]); the heads are distinguishable
by this paired bootstrap, with L3H1 higher. Individual intervals overlap, so
that conclusion relies on the paired comparison rather than non-overlap.

## E0 verdict (17 Dec 2026)

**Outcome: inconclusive beyond 14M. Not a failure of the pipeline, not a confirmation of the paper's head indices.**

What was tested: public Pythia checkpoints at step 2000, 100 repeated-random-token sequences (App. C sampler, BOS prepended), all heads.

What the paper says about its models (App. E.1): the 14M/31M/70M/160M models were trained from scratch with denser checkpoints. The public checkpoints are therefore not the paper's models, and head indices can differ.

Findings:
- 14M: induction L3H3 (0.625) and previous-token L2H2 match the paper (Tables 4 and 5). L3H1 is marginally higher: on 1,000 sequences L3H3 minus L3H1 = -0.0080, paired 95% CI [-0.0134, -0.0027]. That is distinguishable from zero but tiny, and it covers probe-sequence sampling only, not model seed. The paper's own Fig 7 shows L3H1, L3H3 and L3H0 as its three induction heads, so a near-tie is not a surprise.
- 31M: previous-token L3H0 matches. Most other paper heads at 31M, 70M and 160M do not show the behaviour on the public models.
- Structure: in the paper the induction layer is always the previous-token layer +1. On the public 70M and 160M models that pair sits one layer lower. This is a hypothesis about layout, not a tested explanation.
- Level: public 14M L3H3 = 0.625 at step 2000, while the paper's 14M baseline is 0.432 (Table 2) and Fig 12 tops out near 0.5. Unexplained (D5).

What would change this verdict: E1a (PolyPythia seeds) shows whether head indices vary by seed; E1b (own retrain) gives the paper-like checkpoints.

Not claimed: that the paper's 31M-160M head indices are wrong; that the paper's models were not retrained.

## E1a: PolyPythia 14M public-seed reference band (17 Dec 2026)

Ten public runs were measured: the original Pythia-14M (seed 0) and the nine
PolyPythia seed variants, at steps 1000 and 2000. Induction used the Appendix-C
repeated-token sampler; previous-token used independent random-token sequences.
Each metric used 1,000 sequences and 10,000 sequence-bootstrap resamples.
All-head measurements and per-run summaries are in `results/e1a/pythia-14m/`.

| Step | Metric | Best-head mean | SD | Min--max | Paper-head best fraction |
|---|---|---:|---:|---:|---:|
| 1000 | induction | 0.0672 | 0.0020 | 0.0644--0.0699 | L3H3: 0/10 |
| 1000 | previous-token | 0.2623 | 0.0242 | 0.2105--0.2917 | L2H2: 1/10 |
| 2000 | induction | 0.6652 | 0.0694 | 0.5616--0.7941 | L3H3: 1/10 |
| 2000 | previous-token | 0.7581 | 0.0398 | 0.6993--0.8152 | L2H2: 2/10 |

Best-head indices are not stable across 14M seeds. At step 2000 the ten
induction runs selected seven distinct heads and the previous-token runs
selected six. This supports the hypothesis that a retrain can assign these
roles to different head indices. Held-out loss was not evaluated in that run
because the Pile validation slice was not available; it was measured later on a
different fixed slice (see "E1a: held-out loss" below).

## E1a: PolyPythia 31M public-seed reference band (17 Dec 2026)

The same protocol on the original 31M model and nine seed variants gave:

| Step | Metric | Best-head mean | SD | Min--max | Paper-head best fraction |
|---|---|---:|---:|---:|---:|
| 1000 | induction | 0.3984 | 0.1117 | 0.1744--0.5537 | L4H3: 0/10 |
| 1000 | previous-token | 0.5819 | 0.0891 | 0.3942--0.6993 | L3H0: 1/10 |
| 2000 | induction | 0.7479 | 0.0295 | 0.6868--0.7869 | L4H3: 0/10 |
| 2000 | previous-token | 0.8551 | 0.0413 | 0.8103--0.9341 | L3H0: 1/10 |

At step 2000, induction selected six distinct best heads and previous-token
selected eight. The all-head data are in `results/e1a/pythia-31m/`; held-out
loss remains unavailable for the same fixed-validation-slice reason as 14M.

## E1a: PolyPythia 70M public-seed reference band (17 Dec 2026)

| Step | Metric | Best-head mean | SD | Min--max | Paper-head best fraction |
|---|---|---:|---:|---:|---:|
| 1000 | induction | 0.7761 | 0.0393 | 0.7141--0.8227 | L4H3: 0/10 |
| 1000 | previous-token | 0.9103 | 0.0297 | 0.8608--0.9492 | L3H3: 0/10 |
| 2000 | induction | 0.8026 | 0.0512 | 0.7371--0.8679 | L4H3: 0/10 |
| 2000 | previous-token | 0.9217 | 0.0149 | 0.8878--0.9377 | L3H3: 0/10 |

Seven distinct best heads occurred for each metric at both steps. The all-head
data are in `results/e1a/pythia-70m/`; held-out loss is still unavailable.

## E1a: PolyPythia 160M public-seed reference band (17 Dec 2026)

| Step | Metric | Best-head mean | SD | Min--max | Paper-head best fraction |
|---|---|---:|---:|---:|---:|
| 1000 | induction | 0.8018 | 0.0276 | 0.7531--0.8354 | L5H10: 0/10 |
| 1000 | previous-token | 0.9520 | 0.0134 | 0.9280--0.9747 | L4H10: 0/10 |
| 2000 | induction | 0.8876 | 0.0396 | 0.7978--0.9313 | L5H10: 0/10 |
| 2000 | previous-token | 0.9585 | 0.0175 | 0.9177--0.9793 | L4H10: 0/10 |

At step 1000, induction selected nine distinct best heads and previous-token
selected seven; both selected seven at step 2000. The all-head data are in
`results/e1a/pythia-160m/`. Held-out loss remains unavailable.

## E1a: held-out loss on the fixed slice, Pythia-14M (18 Dec 2026)

Mean next-token cross-entropy on records 7,168,000 to 7,169,023 of the official
stream (SPEC amendments of 17 and 18 Dec), fp32 on MPS, batch of one.
Run `lossbands-20261217T181533Z`, config `configs/heldout_scoring.yaml`, data in
`results/heldout/`.

| Step | Ten-run mean | SD | min--max | `pythia-14m` | Other nine, min--max |
|---:|---:|---:|---:|---:|---:|
| 1000 | 5.1123 | 0.0239 | 5.0924--5.1732 | 5.1732 | 5.0924--5.1284 |
| 2000 | 4.0799 | 0.0267 | 4.0580--4.1454 | 4.1454 | 4.0580--4.0955 |

The original `pythia-14m`, whose setup E1b follows, has the highest loss of the
ten at both steps. It lies 6.0 (step 1000) and 5.1 (step 2000) of the other
nine runs' SDs above their mean. The cause is not known. It matters for Gate A1:
a retrain that reproduces `pythia-14m` exactly would sit 0.024 and 0.027 below
the upper edge of the band.

Only 14M has been scored; the 31M, 70M and 160M loss bands are still missing.

## E1b: our retrain to step 2,100, Gate A so far (2 Jan 2027)

Source: `results/e1b/summary.csv` and `losses.csv` (1,000 sequences), bands from E1a.

| Check | Result |
|---|---|
| A1 loss | **FAIL.** Step 1000: 5.359, band 5.068 to 5.197. Step 2000: 4.233, band 4.031 to 4.172. |
| A2 head scores, with BOS | Pass at 1000 (induction 0.064, previous-token 0.271) and 2000 (0.649, 0.745). |
| A3 timing | Pass. Best induction head t_10 = 1300, t_40 = 1500, with and without BOS. |
| A4 no-op branch | Not run. |
| A5 without BOS | A2 flips: induction at 1000 is 0.059, band 0.062 to 0.072. Both reported. |

Best heads at the end: induction layer 3 head 1, previous-token layer 2 head 2.

**Gate A: FAIL on A1.** As `SPEC.md` says, no interventions start until the cause
is found. The cause is not known yet.

## Commit hashes

The history was rewritten once before publication (author address, local paths and
document wording), which changed every commit hash. The hashes above and in
`runs/run_table.csv` are the new ones; `runs/hash_map.csv` maps old to new.

### Cause found for the A1 failure (2 Jan 2027)

The fp16 loss scale was applied to a group 32 times larger than in the official run (DISCREPANCIES.md D10). The gradient check is in `results/e1b/gradient_check.json`. The numbers above are from that run. A corrected run starts again from step 0.

# Open questions

Rulings below follow the paper-PDF review on 2026-12-17. Defaults are explicit
where the paper is silent; unresolved items remain open.

## Needed before Phase 1

| ID | Question | Default for now |
|----|----------|-----------------|
| Q1 | Which GPU do we use for Phase 1 and later? The local machine has no NVIDIA GPU. | none |
| Q2 | Standard or deduplicated Pile for each model size? | Standard Pile as primary; record it as an unverified assumption. |
| Q3 | What is the exact emergence definition? | t_10 = first checkpoint with score > 0.10; t_40 = first with score >= 0.40, on the best head. These are ours, not a paper formula. |

## Raised by the E0 run

| ID | Question | What E0 did |
|----|----------|-------------|
| Q5 | Should a BOS token be prepended to the test sequences? | BOS prepended as primary; also compute no-BOS and log a discrepancy if a gate metric differs by >= 0.05. |
| Q6 | Is the previous-token score measured on repeated random tokens or on natural text? | Primary: i.i.d. random tokens of length 2L, with L from [8,20]. Also report the duplicated version. |
| Q7 | 14M induction: target L3H3 only, although L3H1 is level with it on the public model? | Keep L3H3; record L3H1 and L3H0 as co-induction heads; use best-of-all-heads for timing. |
| Q15 | On retrained models, do we target the paper's indices or the heads that score highest in our own run? | Select argmax at the last window step; tie-break lower layer then lower head; always report paper heads alongside. |

Q4 (which induction formula to use) is closed: Appendix C gives it, the mean over
i = 1..L-1, and the code follows it since commit 42e48f1.

## Needed before the E1b launch

| ID | Question | Recommendation |
|----|----------|----------------|
| Q16 | Which loss-scaler rule do we use? The laptop plan says "hysteresis 2". In GPT-NeoX v1.0 with DeeperSpeed `eb7f5cf`, the official 14M setup (`Adam`, ZeRO stage 0) goes through `FP16_Optimizer` in `fused_optimizer.py`, which never reads `hysteresis`: every overflow halves the scale, and it doubles when the number of clean steps since the last overflow is positive and divisible by 1,000. The hysteresis rule is in `loss_scaler.py`, used by the unfused path. The two rules can skip different steps. | Resolved 2026-12-28: hysteresis 2, as planned (the `loss_scaler.py` rule). The official fused path ignores hysteresis, so record this as a deviation if those versions trained Pythia. |
| Q17 | How close must the no-intervention branch be to the baseline to pass Gate A? The roadmap says it must reproduce the baseline loss curve and gives no tolerance; repeated MPS runs may not be bit-identical. | Open. The branch run reports the loss difference at every step and the weight difference at every saved model; the planner sets the tolerance. |
| Q18 | Which induction matching rule does the influence probe use? The released `copy_target.yaml` says `induction_match: current`; Appendix A.3 describes matching the previous token. | Open. Both are scored in one run (the scoring pass is shared); the planner picks one before any deletion or insertion. |
| Q19 | How many samples are the influential set? The released `prev_attn.yaml` keeps 204,800; the paper and roadmap say 100,000 for 14M. | Open. Every sample's score is saved, so K is chosen at deletion time. |
| Q20 | On which samples is EK-FAC fitted? The released script fits on the whole scoring set, which costs two extra passes. Its eigenvalue correction also uses batch-summed gradients, so it depends on the EK-FAC batch size. | Followed as released (whole set, batch 10). A subsample would be much faster but changes the method; the planner decides. |
| Q21 | What precision is influence computed in? The released configs use `bfloat16`; training here is fp16. | Influence runs in fp32. Recorded as a deviation; the planner may change it. |

## From the roadmap, section 8

| ID | Question | Default for now |
|----|----------|-----------------|
| Q8 | How many seeds per curve? | At least 3 training seeds per arm; fewer are descriptive single-seed results only. |
| Q9 | Insertion: replace or add samples, and how are they spread (App. E.3, H)? | Open, not blocking E1. Default for E3: replace slots in fixed 1024-sample batches, plus a dispersed run. |
| Q10 | How is the loss normalised when samples are masked? | Open, not blocking E1. Default: zero sample loss and retain the original batch denominator; run renormalised sensitivity check. |
| Q11 | At which checkpoint is influence computed? | One checkpoint at the end of the window, scored against all window sequences. |
| Q12 | What does "excluded for masking" mean for the 160M top-K? | Open: induction masking count is resolved; 160M previous-token masking count remains unexplained. |
| Q13 | "LaTeX and HTML" or "LaTeX, XML" (the abstract wording differs)? | Resolved: LaTeX/XML. |
| Q14 | In what mix are the synthetic samples inserted? App. E.3 gives counts and steps (14M 100,000 at 900; 31M 20,000 at 800; 70M 20,000 at 700; 160M 10,000 at 600). | none |

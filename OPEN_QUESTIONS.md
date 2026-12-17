# Open questions

Research decisions belong to the planner or the project owner. "Default" is the
roadmap default (D1-D7) or what the code does today; none of it is settled.

## Needed before Phase 1

| ID | Question | Default for now |
|----|----------|-----------------|
| Q1 | Which GPU do we use for Phase 1 and later? The local machine has no NVIDIA GPU. | none |
| Q2 | Standard or deduplicated Pile for each model size? (14M and 31M exist only as standard.) | same stream as public Pythia (D2) |
| Q3 | What is the exact emergence definition? Public checkpoints are only at 1000 and 2000 inside the window, so the retrain must resolve it. | midpoint between noise floor and plateau, every 50 steps, plus AUC (D7) |

## Raised by the E0 run

| ID | Question | What E0 did |
|----|----------|-------------|
| Q5 | Should a BOS token be prepended to the test sequences? Appendix C does not mention one. | yes, token 0 |
| Q6 | Is the previous-token score measured on repeated random tokens or on natural text? | the same repeated random sequences |
| Q7 | 14M induction: target L3H3 only, although L3H1 is level with it on the public model? | all heads recorded; no target chosen |
| Q15 | The paper's heads do not stand out on the public 31M, 70M and 160M checkpoints (DISCREPANCIES.md D3). On our retrained models, do we target the paper's indices, or the heads that score highest in our own run? | nothing chosen; all heads recorded |

Q4 (which induction formula to use) is closed: Appendix C gives it, the mean over
i = 1..L-1, and the code follows it since commit 42e48f1.

## From the roadmap, section 8

| ID | Question | Default for now |
|----|----------|-----------------|
| Q8 | How many seeds per curve? | at least 3 (D6) |
| Q9 | Insertion: replace or add samples, and how are they spread (App. E.3, H)? | replace random samples, spread uniformly (D4) |
| Q10 | How is the loss normalised when samples are masked? | keep the batch denominator, zero the sample's loss (D3) |
| Q11 | At which checkpoint is influence computed? | end of the window (D5) |
| Q12 | What does "excluded for masking" mean for the 160M top-K? | none |
| Q13 | "LaTeX and HTML" or "LaTeX, XML" (the abstract wording differs)? | none |
| Q14 | In what mix are the synthetic samples inserted? App. E.3 gives counts and steps (14M 100,000 at 900; 31M 20,000 at 800; 70M 20,000 at 700; 160M 10,000 at 600). | none |

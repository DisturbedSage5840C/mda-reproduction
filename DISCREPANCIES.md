# Discrepancies

Raw evidence appended by the implementer. Final wording and status belong to the
planner. A cause marked "hypothesis" or "unknown" has not been tested.
Head indices are 0-based. Run ids refer to runs/run_table.csv.

| ID | Where | Paper says | We found or did | Likely cause | Evidence (run ids) | Status |
|----|-------|------------|-----------------|--------------|--------------------|--------|
| D1 | Released repo, `libs/transformer_lens` | n/a | `factories/` and `components/mlps/` have no `__init__.py`, so a non-editable install cannot be imported | `find_packages()` skips them | PATCHES.md P1 | patched at install time |
| D4 | Induction score formula | Appendix C: mean over i = 1..L-1 (the roadmap cites Appendix D) | E0 first averaged over all L positions of the second block. Corrected in commit 42e48f1. Induction scores moved by at most 0.022; previous-token scores did not change | our error | old: results at commit e79973a; new: run ids in RESULTS.md | fixed |

Note on D3: an independent check with Hugging Face `GPTNeoXForCausalLM` (eager
attention, same sequences, metric code at commit cb82aa6) gave the same top
three heads on both metrics, with the same scores to two decimals, for 31M, 70M
and 160M at step 2000. So D3 is not an indexing or TransformerLens error. That
check was run by hand and is not in the run table.

### D2: 14M induction target L3H3 vs L3H1: status CLOSED (measured)
On 1,000 sequences (public pythia-14m, step 2000, seed 1234): L3H3 minus L3H1 = -0.0080, paired bootstrap 95% CI [-0.0134, -0.0027]. L3H1 is higher and the difference is distinguishable from zero on this probe set, but it is tiny (under 0.01 on a score near 0.62). The interval covers probe-sequence sampling only, not model seed. The paper's Fig 7 also lists L3H1, L3H3 and L3H0 as induction heads, with L3H1 scoring highest on L3H3's own top samples. Decision (Q7): keep L3H3 as the target (the paper names it), record L3H1 and L3H0, use best-of-all-heads for timing. Under the Q15 argmax rule, our own baseline may pick L3H1, in which case E2 runs both.

### D3: paper's 31M/70M/160M heads absent on public checkpoints: status CLOSED (E1a head scores measured, 2026-12-17)
App. E.1 states the paper's models were trained from scratch, so public Pythia checkpoints need not share its head indices. E1a measured all heads on 10 public seeds per size at steps 1000 and 2000 (RESULTS.md, results/e1a/). Best-head indices are not stable across seeds at any size: for example, at step 2000 the ten 14M induction runs picked seven distinct heads and the ten 31M induction runs picked six. The paper's named induction head was the best head in 0 of 10 runs at 31M, 70M and 160M at step 2000. So a public checkpoint lacking the paper's indices is expected seed variation. This does not show which head our own retrain (E1b) will select, and held-out loss was not part of this check.

### D5 (new): level gap at 14M: status OPEN
Public pythia-14m L3H3 = 0.625 at step 2000; paper Table 2 baseline 0.432 ("at the conclusion of the training interval", step not stated), Fig 12 maximum near 0.5. Candidates (untested): retrain differs, BOS or token-range differences in the probe, different step. Test: E1a, E1b, and the no-BOS variant.

### D6 (new): emergence formula not stated: status OPEN
App. C gives prose only (~0.1 floor, 0.4-0.5 plateau). We use t_10 and t_40 (SPEC E1) and label them ours.

### D8 (new): the released probe is not the paper's probe: status TESTED (commit 822fd32, tests/test_copy_target_indexing.py)
The test runs the released `_compute_loss` on a tiny random model and shows that its value differs from the direct head-to-unembedding objective. It checks the two functions differ; it does not measure how much the top-K sample lists differ on Pythia.
Paper (A.3): f_ind = direct logit contribution of the head, <r_t, W_U[:, y_t]>, with y_t = x_{rho(t)+1}, rho(t) = latest r<t with x_r = x_t.
Released code (probes/copy_target.py, `_compute_loss`): runs the whole model and sums log-probabilities of the copy targets, `log_probs[t-1, target]`, then differentiates that with respect to the target head's weights. That is a through-the-network log-probability objective, not a direct head-to-unembedding contribution. The two are related but not the same function, so their top-K lists can differ.
Also: the synthetic probe is a prefix of length seq_len/2 (32 tokens at the shipped setting) repeated once, i.e. R=2, with token ids drawn from the full padded vocabulary `d_vocab`; the paper's A.3 text says the block is "repeated across the context".

### D9 (new): all shipped configs use the off-by-one indexing mode: status TESTED (commit f0697e0, tests/test_copy_target_indexing.py)
The test shows that `"previous"` matches the Appendix A.3 rule and that `"current"` does not (a strict expected failure).
`induction_match: "previous"` takes the key token at position t-1 (the token at the query position whose logits are scored at t-1) and looks only at positions before it: this is the paper's rho(t) rule.
`induction_match: "current"` takes the key at position t (the token being predicted) and scores the successor of its earlier occurrence at logit position t-1. In a repeated sequence p p, at t = h + j the target becomes p_{j+1}, but the logits at t-1 should predict p_j. So "current" asks each position to predict one token further ahead than induction does.
Both config/base.yaml and config/copy_target.yaml set `induction_match: "current"`. So either the authors' reported results used a different setting than their released configs, or their induction attribution used the skip-ahead objective. We cannot tell which.

### D7 (new): paper-internal oddities: status OPEN, ask author
(a) 14M induction EK-FAC window starts at 1000, all others at 0, which does not match the App. C window definition. (b) 160M induction top-K 100,000 is 12.2% of 819,200 samples, above the "<=10%" claim; masking uses 80,000. (c) 160M previous-token masking count 10,000 (1.4%) is unexplained.

### D10 (new): our first retrain scaled the fp16 loss 32 times too small: status TESTED (tests/test_loss_scale_records.py, results/e1b/gradient_check.json)
The official 14M run averages the loss over 32 records on each GPU and applies the loss scale to that average (`train_micro_batch_size_per_gpu: 32`; `cross_entropy` in GPT-NeoX `megatron/model/gpt2_model.py` divides by the micro-batch token count). Our first retrain applied the same scale to the mean over all 1,024 records, so each record's backward pass was 32 times smaller. On MPS in fp16 the gradients then lost small values: against CPU fp32 they differed by 0.9% at step 0, 8% at step 128, 61% at step 256 and 72% at step 1000. With the official scaling (`scaled_loss_records: 32`) the differences are 0.03%, 0.05%, 0.11% and 2.1%.
The first run's checkpoints and logs are kept (`e1b-14m-mps`). The corrected run starts from step 0 (`e1b-14m-mps-v2`). Whether this explains all of the Gate A1 failure is not known until the corrected run reaches the same steps.

### D11 (new): first retrain, Gate A: status CLOSED (measured), superseded by the rerun
A1 failed: loss 5.359 at step 1000 (band 5.068 to 5.197) and 4.233 at step 2000 (band 4.031 to 4.172). A2 passed with the BOS token and failed one of four values without it (induction at step 1000, 0.059 against 0.062 to 0.072), so the result depends on that choice (A5). No interventions were run on this model.

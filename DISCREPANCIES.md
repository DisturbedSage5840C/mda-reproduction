# Discrepancies

Raw evidence appended by the implementer. Final wording and status belong to the
planner. A cause marked "hypothesis" or "unknown" has not been tested.
Head indices are 0-based. Run ids refer to runs/run_table.csv.

| ID | Where | Paper says | We found or did | Likely cause | Evidence (run ids) | Status |
|----|-------|------------|-----------------|--------------|--------------------|--------|
| D1 | Released repo, `libs/transformer_lens` | n/a | `factories/` and `components/mlps/` have no `__init__.py`, so a non-editable install cannot be imported | `find_packages()` skips them | PATCHES.md P1 | patched at install time |
| D2 | 14M induction head (Table 4) | L3H3 | L3H3 and L3H1 are level. Step 2000, seed 4321: L3H1 0.62, L3H3 0.61. Steps 50000 and 143000: L3H1 first (0.87, 0.86), L3H3 second (0.86, 0.81). L3H3 is first at the other steps from 2000 to 20000 with seed 1234 | unknown | e0-20261217T121753Z, e0-20261217T121801Z | open (Q7) |
| D3 | 31M, 70M, 160M target heads (Tables 4, 5) | induction L4H3, L4H3, L5H10; previous-token L3H0, L3H3, L4H10 | Only 31M L3H0 matches. At step 2000 the other five paper heads score low on their metric: 31M L4H3 0.03 (top L4H1 0.75); 70M L4H3 0.05 (top L3H6 0.87); 160M L5H10 0.24 (top L4H6 0.91); 70M L3H3 0.09 (top L2H1 0.93); 160M L4H10 0.04 (top L3H2 0.96). 160M L4H10 scores 0.79 on induction | hypothesis: the paper's indices come from the authors' own retrained models (App. E.1), where other heads took these roles | e0-20261217T121827Z, e0-20261217T121635Z, e0-20261217T121703Z | open (Q15) |
| D4 | Induction score formula | Appendix C: mean over i = 1..L-1 (the roadmap cites Appendix D) | E0 first averaged over all L positions of the second block. Corrected in commit 4b15f8b. Induction scores moved by at most 0.022; previous-token scores did not change | our error | old: results at commit ccff0b9; new: run ids in RESULTS.md | fixed |

Note on D3: an independent check with Hugging Face `GPTNeoXForCausalLM` (eager
attention, same sequences, metric code at commit 69d8878) gave the same top
three heads on both metrics, with the same scores to two decimals, for 31M, 70M
and 160M at step 2000. So D3 is not an indexing or TransformerLens error. That
check was run by hand and is not in the run table.

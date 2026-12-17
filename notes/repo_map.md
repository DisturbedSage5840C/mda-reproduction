# Repository map: `third_party/Mechanistic-Data-Attribution`

Read-only review completed 2026-12-17.  This document describes the pinned
third-party checkout; it does **not** change or execute it.

## Entry point and data flow

`scripts/run_influence.py --config CONFIG` parses one YAML file directly (there
is no defaults/merge mechanism), loads the tokenizer and a TransformerLens
`HookedTransformer`, enables gradients on the selected attention layer's
`W_Q/W_K/W_V/W_O`, and calls `run`.

1. `data.loader.build_dataloaders` memory-maps `data.npy`, verifies `(N,
   seq_length + 1)`, keeps rows `[0, min(num_train_samples, N))`, and creates
   two sequential distributed loaders.  Each item is `(tokens, original_row)`.
2. `probes.get_probe(type)().compute_grad(...)` creates the target/probe
   gradient `v`: synthetic copied halves for `copy_target_synthetic`, dataset
   rows for `copy_target_dataset`, or random sequences and the subdiagonal of
   attention pattern for `prev_attn`.
3. Stage 1A (`core.ekfac_fit.stage1A_accumulate_AS`) forwards the EK-FAC
   loader, samples pseudo-labels from model logits, hooks the target layer, and
   estimates activation and output-gradient factors.  `core.ekfac_blocks`
   eigendecomposes them.  Stage 1B repeats the pass and estimates diagonal
   eigenbasis curvature `Lambda`.  These tensors can be cached in
   `ekfac_cache_<target+EKFAC hash>.pt`.
4. `inverse_hvp` applies the EK-FAC inverse to `v`, yielding `p` (one QK
   matrix for `qk`; QK, V, O matrices for `qkvo`).
5. Stage 2 (`core.influence_phase2`) makes one next-token-loss gradient per
   training row, computes `-<g, p>`, and keeps positive and negative top-k
   heaps.  `utils.gather` all-gathers heap rows, and rank 0 sorts descending by
   the stored score and writes `top_pos.npy` and `top_neg.npy`.

`top_pos.npy` therefore has shape `[min(top_k, retained rows), 3]` and columns
`[positive_projection_score, source_npy_row_index, summed_next_token_loss]`.
`top_neg.npy` uses `-projection_score` in its first column, so its rows are the
most negative original projections, but the saved first-column values are
positive magnitudes.

## Files owned by the MDA project

| File | Role |
|---|---|
| `.gitignore` | Ignores local Python/editor/output artifacts. |
| `LICENSE` | MIT licence for the repository. |
| `README.md` | Installation, YAML example, invocation, and output contract. |
| `assets/MDA.png` | Framework diagram used by the README. |
| `requirements.txt` | Python dependency list. |
| `config/base.yaml` | Example/default-like full experiment configuration; it is not automatically inherited. |
| `config/copy_target.yaml` | Copy-target synthetic-probe example configuration. |
| `config/prev_attn.yaml` | Previous-token-attention probe example configuration. |
| `scripts/__init__.py` | Marks the scripts directory as a package. |
| `scripts/run_influence.py` | CLI/orchestrator: model loading, probe gradient, EK-FAC fit/cache, stage-2 scoring, and NPY output. |
| `data/__init__.py` | Package marker. |
| `data/loader.py` | NPY dataset, collator, and deterministic sequential single/distributed loaders. |
| `model/__init__.py` | Package marker. |
| `model/hooks.py` | TransformerLens hook installation and activation-cache types for QK, QKVO, and attention pattern. |
| `probes/__init__.py` | Imports/registers public probe classes and exposes lookup. |
| `probes/base.py` | Abstract probe interface (`build_dataloader`, `compute_grad`) and qk/qkvo return contract. |
| `probes/registry.py` | Decorator-backed name-to-probe-class registry. |
| `probes/copy_target.py` | Synthetic and dataset copy-target objectives; differentiates them with respect to selected head weights. |
| `probes/prev_attn.py` | Random-token previous-position attention objective; differentiates the selected head. |
| `core/__init__.py` | Package marker. |
| `core/ekfac_blocks.py` | QK and QKVO EK-FAC state, factor accumulation/eigendecomposition, and inverse-HVP routines. |
| `core/ekfac_fit.py` | Stage 1A factor accumulation and Stage 1B eigenbasis-curvature fitting from sampled pseudo-label loss. |
| `core/influence_phase2.py` | Per-row next-token gradients, dot products with inverse-HVPs, and signed top-k heaps. |
| `utils/__init__.py` | Re-exports gather, seeding, and logging helpers. |
| `utils/gather.py` | Converts local heaps to `[score,index,loss]`, pads/all-gathers them, and returns rank-0 rows. |
| `utils/logging.py` | Timestamped `print` helper. |
| `utils/seed.py` | Seeds Python, NumPy, CPU Torch, and CUDA Torch RNGs. |
| `utils/bath_view_influence.py` | (Filename appears to mean batch-view.) Reads top-NPY/JSON/pickle indices, decodes source NPY rows, optionally writes JSON. |

## Vendored `libs/` files

`libs/setup.py` packages the bundled TransformerLens.  Everything below it is
a vendored TransformerLens implementation, rather than MDA-specific pipeline
code.  It supplies the model, hook, cache, utility, architecture-component,
and checkpoint-conversion APIs used by the files above.

| Paths | What each file in the path set does |
|---|---|
| `transformer_lens/__init__.py` | Public TransformerLens exports. |
| `ActivationCache.py`, `FactoredMatrix.py`, `HookedTransformerConfig.py` | Cached-activation analysis object; low-rank matrix helper; model configuration object. |
| `HookedTransformer.py`, `HookedEncoder.py`, `HookedEncoderDecoder.py` | Hookable decoder-only transformer; encoder variant; encoder-decoder variant. |
| `BertNextSentencePrediction.py`, `SVDInterpreter.py`, `head_detector.py` | BERT NSP wrapper; SVD-based circuit interpretation; attention-head detection helpers. |
| `hook_points.py`, `past_key_value_caching.py`, `patching.py` | Hook point/module infrastructure; generation KV cache; activation-patching utilities. |
| `loading_from_pretrained.py` | Model-name aliases, checkpoint loading, and weight conversion dispatch. |
| `evals.py`, `train.py`, `utils.py` | Evaluation helpers; training support; broad token/model/device utility functions. |
| `components/__init__.py` | Component public exports. |
| `components/abstract_attention.py`, `attention.py`, `grouped_query_attention.py`, `t5_attention.py` | Shared attention base; normal multi-head attention; grouped-query attention; T5 attention. |
| `components/transformer_block.py`, `bert_block.py`, `t5_block.py` | Decoder, BERT, and T5 transformer-block compositions. |
| `components/embed.py`, `bert_embed.py`, `pos_embed.py`, `token_typed_embed.py`, `unembed.py` | Token embedding; BERT embedding composition; positional embedding; BERT token-type embedding; vocabulary projection. |
| `components/layer_norm.py`, `layer_norm_pre.py`, `rms_norm.py`, `rms_norm_pre.py` | LayerNorm/RMSNorm implementations, including pre-normalization variants. |
| `components/bert_mlm_head.py`, `bert_nsp_head.py`, `bert_pooler.py` | BERT masked-LM head, next-sentence head, and pooled-output layer. |
| `components/mlps/__init__.py` (absent), `can_be_used_as_mlp.py`, `mlp.py`, `gated_mlp.py`, `gated_mlp_4bit.py`, `moe.py` | MLP interface/mixin; ordinary, gated, quantized-gated, and mixture-of-experts MLPs. |
| `factories/activation_function_factory.py`, `factories/mlp_factory.py` | Build activation functions and MLP variants from config. |
| `utilities/__init__.py`, `activation_functions.py`, `addmm.py`, `attention.py`, `devices.py` | Utility exports; activation implementations; matrix-add helper; attention masks/pattern helpers; device selection/movement. |
| `pretrained/__init__.py` | Pretrained-model namespace. |
| `pretrained/weight_conversions/__init__.py` | Weight-conversion exports/dispatch helpers. |
| `pretrained/weight_conversions/{bert,bloom,coder,gemma,gpt2,gptj,llama,mingpt,mistral,mixtral,nanogpt,neel_solu_old,neo,neox,olmo2,opt,phi,phi3,qwen,qwen2,qwen3,t5}.py` | One file per named upstream architecture; maps that architecture's checkpoint tensors into TransformerLens names/layout. |

## Shape and index conventions that matter

| Location | Convention / consequence |
|---|---|
| `data/loader.py` | Source NPY is exactly `[N, S+1]`, not `[N, S]`. Row identity is the original NPY row index; only prefix rows are used. DistributedSampler partitions/pads this ordered set. |
| `influence_phase2.py` | `tokens[:, :S]` are inputs and `tokens[:, 1:S+1]` are next-token labels; logits are `[B,S,V]`, flattened against `B*S` labels. Stage 2 assumes influence batch size 1 when calling `batch_indices.item()`. |
| `hooks.py` | `X=[B,S,d_model]`; Q/K/V/Z=`[B,S,n_heads,d_head]`; result=`[B,S,n_heads,d_model]`; pattern=`[B,n_heads,S,S]`. Layer/head values are zero-based TransformerLens indices. |
| `ekfac_fit.py` | Selecting `[:, :, head_idx, :]` before flattening preserves B/S alignment. `X` and Q/K/V are flattened to `[B*S,*]`; result gradient is flattened to `[B*S,d_model]`. QK is concatenated on its final axis. |
| `ekfac_blocks.py` | QK block is `[d_model,2*d_head]`; V is `[d_model,d_head]`; O is `[d_head,d_model]`. `A=XᵀX` and `S=GᵀG`; `Lambda` is flattened and reshaped back to each block. The denominator has `Q_A.T @ grad @ Q_S` shape. |
| `copy_target.py` | `tokens` is `[1, 2*half]`; `_compute_loss` evaluates logit position `t-1` for a target associated with sequence position `t`. `_find_match_p` searches prefix positions and returns the token immediately after the selected match. This temporal convention is especially sensitive to slicing. |
| `prev_attn.py` | Pattern selection `pattern[0, head]` yields `[S,S]`; `diagonal(offset=-1)` corresponds to query `t` attending key `t-1` under TransformerLens's query-row/key-column layout. Random probe work is split as `local_n = ceil(num_samples/world_size)`, but normalization is by global `num_samples`. |
| `run_influence.py` | Model `target.layer` / `target.head` choose the same zero-based block/head for all stages. Model parameters are normally `[n_heads,d_model,d_head]` for Q/K/V and `[n_heads,d_head,d_model]` for O, hence `[head]` selects a head. |
| `gather.py` and output | Heap tuples contain `(score, tie_uid, (row_index, loss))`; gathered rows are float64 `[score, index, loss]`, so the index must be cast back to int. Padding uses `-1e18` but is removed by gathered lengths. |
| `bath_view_influence.py` | Column 1 of either NPY is treated as a source-array row; decode uses `arr[row, :max_length]`, not the shifted input/label split. |

## Suspected issues to test later (not fixed here)

1. `probes/copy_target.py`: `induction_match == "current"` may be off by one:
   `left = tokens[:t]` excludes the current token, while loss uses `log_probs[t-1]`.
2. `probes/prev_attn.py`: the `qkvo` branch obtains `gq/gk/gv/go` but never
   adds them to `v_acc_qk/v_acc_v/v_acc_o`.
3. `probes/copy_target.py`: synthetic copy-target generation uses Torch RNG but
   does not apply `probe.seed`, so its configured seed is ignored.
4. `probes/copy_target.py`: `CopyTargetDatasetProbe.build_dataloader` calls
   `build_dataloaders(cfg)` even though its signature requires separate keyword
   arguments (including rank and world size).

## Config facts

- `config/base.yaml` and `config/copy_target.yaml` set
  `induction_match: "current"`; this is the released skip-ahead configuration,
  rather than the Appendix-A.3 index convention exercised in
  `tests/test_copy_target_indexing.py`.
- `probe.seed` is present in those configurations but is not applied by the
  synthetic copy-target probe; generation uses the ambient Torch RNG.
- `config/prev_attn.yaml` loads a path named `nomask1200`, sets
  `num_train_samples: 1228800` (= 1200 x 1024), and sets `top_k: 204800`.
  Paper Table 5 reports 100,000 top samples for 14M previous-token.
- `config/copy_target.yaml` uses `batch_size_ekfac: 16` for 160M, while paper
  Table 4 reports 4. All shipped configs request `dtype: "bfloat16"`.
- The README says the experiments use only samples from the first 2,000 Pythia
  training steps.
- Suspected issue 2 (the `prev_attn` qkvo branch does not accumulate Q/K/V/O
  gradients) is not on the current reproduction path: previous-token uses qk.
- Suspected issue 4 (the dataset copy-target loader has the wrong call
  signature) is not on the current reproduction path: induction uses the
  synthetic copy-target probe.

## Uncertainties / limits of this review

* The source contains no tests, pinned revision metadata, or semantics proving
  the intended copy-target indexing; the first issue is therefore marked
  suspected rather than established.
* I did not run the third-party checkout, inspect external TransformerLens
  documentation, or validate its modified hook semantics.  The vendored files
  are described from their names/import roles; architecture conversion details
  and any local deviations from upstream TransformerLens remain unverified.
* The README says output has exactly `[top_k,3]`; fewer than `top_k` retained
  source rows can instead produce fewer rows, as implied by the heap logic.

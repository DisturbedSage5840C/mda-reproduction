# E1b readiness: Pythia-14M baseline retrain

Checked: 2026-12-17. This is an investigation only; no training was started.

## Official model recipe

The official Pythia 14M configuration is `models/14M/pythia-14m.yml` in the
EleutherAI Pythia repository.

| Setting | Value |
|---|---:|
| layers / model width / heads / head width | 6 / 128 / 4 / 32 |
| sequence length | 2048 |
| position encoding | rotary, 25% rotary dimensions |
| residual style / tied embeddings | GPT-J residual / untied |
| optimizer | Adam, lr 1e-3, betas (0.9, 0.95), eps 1e-8 |
| schedule | cosine to 1e-4, warmup 1% |
| regularization | weight decay 0.1, clip norm 1.0, no dropout |
| precision | fp16 with dynamic loss scaling |
| global batch | 1024 sequences = 2,097,152 tokens |
| original launcher | 32 GPUs x microbatch 32 x accumulation 1 |

The configuration file currently names a path containing `pile_deduped`, despite
the official Pythia table and seed-1234 model card describing 14M as a standard
Pile model. For E1b, the predeclared primary data choice remains the standard
Pile and this mismatch must be retained as an implementation risk.

## Data source and size

Use the official `EleutherAI/pile-standard-pythia-preshuffled` dataset. It
contains 21 token `.bin` shards plus `document.idx`; the official Pythia tools
merge these into the memory-mapped input used by GPT-NeoX. It represents the
standard Pile training order for seed 1234.

Current Hub metadata totals 600,078,336,000 bytes of `.bin` data plus a
1,757,184,042-byte index: 601,835,520,042 bytes (about 602 GB decimal, 561
GiB) before merged output or checkpoints. This workspace has about 36 GiB free,
so the corpus cannot be staged here.

The 14M PolyPythia runs use `EleutherAI/pile-preshuffled-seeds` for seed-specific
`.idx` files. The original seed-1234 run has no numeric suffix and uses the
standard Pythia preshuffled corpus.

## 50-step timing run requirements

The exact E1b timing run must preserve a 2,097,152-token global batch. At 2048
tokens per sequence, that is 1,024 sequences per optimizer step and 104,857,600
tokens for 50 steps. On fewer than 32 GPUs, reduce microbatch and increase
gradient accumulation to preserve:

`GPU_count * microbatch_per_GPU * gradient_accumulation / parallelism = 1024`.

Requirements before launch:

1. Linux CUDA hardware; the current Apple M4 workstation reports no CUDA.
2. NVIDIA-compatible PyTorch, NCCL, and GPT-NeoX v1.0 with FlashAttention.
3. Roughly 0.6 TB of fast local/shared storage for source data, plus merged-data
   and checkpoint space.
4. A fixed, checksummed Pile validation slice for SPEC E1 loss measurements.
5. A chosen GPU count and memory-informed microbatch/accumulation plan.

The official recipe demonstrates 32 GPUs; it does not establish single-GPU
memory or throughput. The 50-step timing measurement must therefore occur on
selected CUDA hardware before projecting a 3,000-step duration or cost.

## Sources

- https://github.com/EleutherAI/pythia
- https://raw.githubusercontent.com/EleutherAI/pythia/main/models/14M/pythia-14m.yml
- https://huggingface.co/datasets/EleutherAI/pile-standard-pythia-preshuffled
- https://huggingface.co/EleutherAI/pythia-14m-seed1

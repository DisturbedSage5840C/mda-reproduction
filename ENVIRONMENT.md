# Environment

- Tier 0 machine: Apple M4, 16 GB RAM, macOS (arm64), no NVIDIA GPU.
- Python 3.10 (uv). Exact package versions: requirements.lock.txt.
- requirements.txt = the paper repo's pins (minus `-e ./libs`) plus matplotlib, pytest, pytest-cov.
- The paper pins only `torch>=2.2`; the version used here is in the lock file.
- E1b runs on this machine with PyTorch MPS (torch 2.14.1, transformers 4.55.0):
  fp16 autocast with fp32 parameters and optimizer states. No CUDA GPU is
  available; see notes/laptop_closest_reproduction.md.
- E1b data, checkpoints, logs and Hugging Face cache go on an external SSD,
  connected from 2026-12-20 (at least 200 GB free). The internal disk is too full
  (19 GiB free on 2026-12-17).
- Keep the laptop on mains power and prevent sleep during training runs.

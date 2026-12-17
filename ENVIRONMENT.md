# Environment

- Tier 0 machine: Apple M4, 16 GB RAM, macOS (arm64), no NVIDIA GPU.
- Python 3.10 (uv). Exact package versions: requirements.lock.txt.
- requirements.txt = the paper repo's pins (minus `-e ./libs`) plus matplotlib, pytest, pytest-cov.
- The paper pins only `torch>=2.2`; the version used here is in the lock file.
- Phase 1 and later need a CUDA GPU (not chosen yet, see OPEN_QUESTIONS.md).

# Patches to third_party

Pinned: chenjianhuii/Mechanistic-Data-Attribution @ faa0890bc2d7961a0f177a422849b4e0801943c0

| ID | What | Why | Where applied |
|----|------|-----|---------------|
| P1 | Add empty `__init__.py` to `libs/transformer_lens/factories/` and `components/mlps/` | `find_packages()` skips both, so a non-editable install cannot be imported (`ModuleNotFoundError: transformer_lens.components.mlps`) | On a temporary copy, by scripts/setup_env.sh |

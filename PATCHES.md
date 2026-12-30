# Patches to third_party

Pinned: chenjianhuii/Mechanistic-Data-Attribution @ faa0890bc2d7961a0f177a422849b4e0801943c0

| ID | What | Why | Where applied |
|----|------|-----|---------------|
| P1 | Add empty `__init__.py` to `libs/transformer_lens/factories/` and `components/mlps/` | `find_packages()` skips both, so a non-editable install cannot be imported (`ModuleNotFoundError: transformer_lens.components.mlps`) | On a temporary copy, by scripts/setup_env.sh |
| P2 | Replace the released stage-1B (Lambda) loop with our own and override `finalize` on the instance; run the eigendecomposition on the CPU | The released loop creates a float64 tensor on the device, which MPS does not support; ours also saves progress so a run can resume | At run time in mdarepro/influence.py; no file under third_party/ is changed |

"""The environment must provide the paper's patched TransformerLens on CPU."""

import transformer_lens
from transformer_lens import HookedTransformer, HookedTransformerConfig


def test_patched_transformer_lens_exposes_per_head_result_hook():
    cfg = HookedTransformerConfig(
        n_layers=1, d_model=8, n_ctx=4, d_head=4, n_heads=2,
        d_vocab=16, attn_only=True, use_attn_result=True, device="cpu",
    )

    model = HookedTransformer(cfg)

    assert "blocks.0.attn.hook_result" in model.hook_dict


def test_transformer_lens_is_installed_outside_third_party():
    assert "third_party" not in transformer_lens.__file__

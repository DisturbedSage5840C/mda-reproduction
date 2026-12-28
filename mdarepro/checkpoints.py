"""Load public training checkpoints through the paper's patched TransformerLens."""

import torch
from transformer_lens import HookedTransformer
from transformer_lens.loading_from_pretrained import (
    MODEL_ALIASES,
    OFFICIAL_MODEL_NAMES,
    make_model_alias_map,
)


def load_checkpoint(model_name, step, device):
    """Weights exactly as published (no layer-norm folding or weight centring)."""
    if model_name not in OFFICIAL_MODEL_NAMES:
        OFFICIAL_MODEL_NAMES.append(model_name)
        MODEL_ALIASES[model_name] = [model_name.rsplit("/", 1)[-1]]
        make_model_alias_map()
    return HookedTransformer.from_pretrained_no_processing(
        model_name, checkpoint_value=step, device=device)


def hooked_from_hf(reference_model, hf_model, device, tolerance=1e-3):
    """Our Hugging Face weights as a HookedTransformer, checked to give the same output."""
    hooked = HookedTransformer.from_pretrained_no_processing(
        reference_model, hf_model=hf_model.to(device), device=device)
    probe = torch.arange(1, 33, device=device).unsqueeze(0)
    with torch.no_grad():
        expected = hf_model(input_ids=probe, use_cache=False).logits.log_softmax(-1)
        actual = hooked(probe).log_softmax(-1)[..., :expected.shape[-1]]
    gap = (expected - actual).abs().max().item()
    if gap > tolerance:
        raise ValueError(f"conversion changed the model: log-probabilities differ by {gap}")
    return hooked

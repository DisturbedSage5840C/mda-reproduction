"""Load public training checkpoints through the paper's patched TransformerLens."""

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

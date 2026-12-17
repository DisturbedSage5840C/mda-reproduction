"""Load public training checkpoints through the paper's patched TransformerLens."""

from transformer_lens import HookedTransformer


def load_checkpoint(model_name, step, device):
    """Weights exactly as published (no layer-norm folding or weight centring)."""
    return HookedTransformer.from_pretrained_no_processing(
        model_name, checkpoint_value=step, device=device)

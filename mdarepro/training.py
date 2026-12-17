"""Optimizer setup for the Pythia-14M retrain, following GPT-NeoX v1.0."""

from torch import nn


def decay_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Two AdamW groups: decayed, then LayerNorm parameters and biases.

    Same rule as GPT-NeoX `get_params_for_weight_decay_optimization`.
    """
    named = [(isinstance(module, nn.LayerNorm) or name == "bias", param)
             for module in model.modules()
             for name, param in module.named_parameters(recurse=False)]
    return [{"params": [p for skip, p in named if not skip], "weight_decay": weight_decay},
            {"params": [p for skip, p in named if skip], "weight_decay": 0.0}]

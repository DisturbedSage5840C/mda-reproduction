"""Induction and previous-token scores from attention patterns [..., dest, source]."""

import torch


def induction_scores(pattern, base_len, offset):
    """Prefix-matching attention on [BOS?] block block sequences.

    For each destination t in the second block, the same token appeared at
    t - base_len, so the induction target is the source t - base_len + 1.
    Returns the mean over those destinations; leading axes are kept.
    """
    seq_len = offset + 2 * base_len
    if pattern.shape[-1] != seq_len or pattern.shape[-2] != seq_len:
        raise ValueError(f"pattern is {tuple(pattern.shape[-2:])}, expected {seq_len} "
                         f"(offset={offset}, base_len={base_len})")
    # Appendix C: the last query of block 2 is left out, its target is not in block 1.
    dest = torch.arange(offset + base_len, seq_len - 1, device=pattern.device)
    return pattern[..., dest, dest - base_len + 1].mean(dim=-1)


def previous_token_scores(pattern):
    """Mean attention from each destination t >= 1 to source t - 1."""
    return pattern.diagonal(offset=-1, dim1=-2, dim2=-1).mean(dim=-1)

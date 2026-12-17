"""Repeated random-token sequences used to measure head behaviour."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RepeatedBatch:
    """Sequences sharing one block length: [BOS?] block block."""

    tokens: torch.Tensor  # [batch, offset + 2 * base_len]
    base_len: int
    offset: int  # 1 if a BOS token is prepended, else 0


def repeated_random_batches(*, n_sequences, min_len, max_len, vocab_low, vocab_high,
                            bos_token_id, seed):
    """Draw a block length per sequence and group equal lengths into batches.

    Token ids are uniform in [vocab_low, vocab_high).
    """
    if n_sequences < 1:
        raise ValueError(f"n_sequences must be positive, got {n_sequences}")
    if not 2 <= min_len <= max_len:
        raise ValueError(f"need 2 <= min_len <= max_len, got {min_len}, {max_len}")
    if vocab_high - vocab_low < 2:
        raise ValueError(f"empty vocabulary range [{vocab_low}, {vocab_high})")

    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(min_len, max_len + 1, (n_sequences,), generator=generator)
    offset = 0 if bos_token_id is None else 1

    batches = []
    for base_len in sorted(set(lengths.tolist())):
        size = int((lengths == base_len).sum())
        block = torch.randint(vocab_low, vocab_high, (size, base_len), generator=generator)
        prefix = [torch.full((size, 1), bos_token_id)] if offset else []
        tokens = torch.cat([*prefix, block, block], dim=1)
        batches.append(RepeatedBatch(tokens=tokens, base_len=base_len, offset=offset))
    return batches


def random_token_batches(*, n_sequences, min_len, max_len, vocab_low, vocab_high,
                         bos_token_id, seed):
    """Draw i.i.d. random token sequences, grouped by total sequence length."""
    if n_sequences < 1:
        raise ValueError(f"n_sequences must be positive, got {n_sequences}")
    if not 2 <= min_len <= max_len:
        raise ValueError(f"need 2 <= min_len <= max_len, got {min_len}, {max_len}")
    if vocab_high - vocab_low < 2:
        raise ValueError(f"empty vocabulary range [{vocab_low}, {vocab_high})")
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(min_len, max_len + 1, (n_sequences,), generator=generator)
    offset = 0 if bos_token_id is None else 1
    batches = []
    for base_len in sorted(set(lengths.tolist())):
        size = int((lengths == base_len).sum())
        tokens = torch.randint(vocab_low, vocab_high, (size, 2 * base_len), generator=generator)
        prefix = [torch.full((size, 1), bos_token_id)] if offset else []
        batches.append(RepeatedBatch(tokens=torch.cat([*prefix, tokens], dim=1),
                                     base_len=base_len, offset=offset))
    return batches

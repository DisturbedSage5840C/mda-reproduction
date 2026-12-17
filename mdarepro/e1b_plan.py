"""What the E1b retrain reads at each step and when it saves."""

from dataclasses import dataclass

import numpy as np
import torch

from mdarepro.pile_index import ByteSource, read_records


def batch_at(idx: ByteSource, binary: ByteSource, data_step: int, batch_size: int,
             record_len: int) -> torch.Tensor:
    """Global batch `data_step`: the next `batch_size` records in official order."""
    records = read_records(idx, binary, data_step * batch_size, batch_size, record_len)
    return torch.from_numpy(records.astype(np.int64))


@dataclass(frozen=True)
class SavePlan:
    model_every: int  # model-only checkpoints on this grid, including step 0
    early_model_steps: tuple[int, ...]  # extra model-only steps for the public comparison
    full_every: int  # resumable full state

    def saves_model(self, step: int) -> bool:
        return step % self.model_every == 0 or step in self.early_model_steps

    def saves_full(self, step: int) -> bool:
        return step > 0 and step % self.full_every == 0

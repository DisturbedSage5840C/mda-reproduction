"""Warmup then cosine decay, as GPT-NeoX's ``AnnealingLR`` computes it.

``lr(n)`` is the rate used by the optimizer step that follows ``n`` successful
steps. Skipped (overflowed) steps do not count.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LrSchedule:
    base_lr: float
    min_lr: float
    warmup_steps: int
    total_steps: int

    def lr(self, successful_steps: int) -> float:
        if successful_steps < 0:
            raise ValueError(f"negative step count: {successful_steps}")
        capped = min(successful_steps, self.total_steps - self.warmup_steps)
        if successful_steps <= self.warmup_steps:
            return self.base_lr * capped / self.warmup_steps
        angle = math.pi * (capped - self.warmup_steps) / self.total_steps
        return max(self.base_lr / 2 * (math.cos(angle) + 1), self.min_lr)

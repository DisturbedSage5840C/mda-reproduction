"""Dynamic fp16 loss scaling with hysteresis (the Q16 decision).

A port of DynamicLossScaler.update_scale in DeeperSpeed eb7f5cf,
deepspeed/runtime/fp16/loss_scaler.py, with consecutive_hysteresis off.
"""

from dataclasses import asdict, dataclass, replace

SCALE_FACTOR = 2.0


@dataclass(frozen=True)
class DynamicLossScaler:
    window: int
    min_scale: float
    hysteresis: int
    scale: float
    credit: int  # the scale halves on the overflow that finds this at 1
    step: int = 0
    last_overflow: int = -1

    @classmethod
    def restore(cls, state: dict, *, initial_scale: float, window: int,
                min_scale: float, hysteresis: int) -> "DynamicLossScaler":
        """A new scaler if state is empty, else the saved one."""
        fresh = {"scale": float(initial_scale), "credit": hysteresis}
        return cls(window=window, min_scale=min_scale, hysteresis=hysteresis,
                   **(state or fresh))

    def state(self) -> dict:
        fixed = ("window", "min_scale", "hysteresis")
        return {k: v for k, v in asdict(self).items() if k not in fixed}

    def updated(self, overflow: bool) -> "DynamicLossScaler":
        after = replace(self, step=self.step + 1)
        if not overflow:
            if (self.step - self.last_overflow) % self.window:
                return after
            return replace(after, credit=self.hysteresis, scale=self.scale * SCALE_FACTOR)
        after = replace(after, last_overflow=self.step)
        if self.credit > 1:
            return replace(after, credit=self.credit - 1)
        if self.scale == self.min_scale:
            raise RuntimeError(f"overflow with the loss scale at its minimum {self.min_scale}")
        return replace(after, scale=max(self.scale / SCALE_FACTOR, self.min_scale))

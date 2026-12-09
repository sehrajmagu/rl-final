"""The teacher's context and learning-progress reward (spec §8, §9)."""

import math

import numpy as np

from common.constants import EMA_ALPHA, N_ARMS


class ContextTracker:
    """Per-arm success rates: an EMA of training success, refreshed by each evaluation."""

    def __init__(self, n_arms: int = N_ARMS, alpha: float = EMA_ALPHA):
        self.alpha = alpha
        self.ema = np.zeros(n_arms, dtype=np.float64)  # §8: all entries start at 0

    def vector(self) -> np.ndarray:
        """A copy of the current context, safe to hand to a teacher."""
        return self.ema.copy()

    def learning_progress(self, arm: int, batch_success: float) -> float:
        """§9: batch_success(a) - ema_before(a). Call before `update`."""
        return float(batch_success - self.ema[arm])

    def update(self, arm: int, batch_success: float) -> None:
        """§8: ema <- (1 - alpha) * ema + alpha * batch_success. NaN (no finished episodes) is ignored."""
        if math.isnan(batch_success):
            return
        self.ema[arm] = (1 - self.alpha) * self.ema[arm] + self.alpha * batch_success

    def overwrite_from_eval(self, per_arm_success: np.ndarray) -> None:
        """§8: every evaluation replaces all entries with fresh measurements."""
        per_arm_success = np.asarray(per_arm_success, dtype=np.float64)
        if per_arm_success.shape != self.ema.shape:
            raise ValueError(f"expected shape {self.ema.shape}, got {per_arm_success.shape}")
        self.ema[:] = per_arm_success

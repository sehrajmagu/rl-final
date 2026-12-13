"""The teacher's context and learning-progress reward (spec §8, §9)."""

import math

import numpy as np

from common.constants import EMA_ALPHA, N_ARMS


class ContextTracker:
    """Two per-arm EMAs of training success, with the same alpha:

    - `ema`, the context the teacher sees (`vector()`): refreshed by each evaluation.
    - `train_ema`, the baseline for learning progress: training success only, never
      overwritten, so learning progress compares like with like (spec §9).
    Before the first evaluation the two are identical.
    """

    def __init__(self, n_arms: int = N_ARMS, alpha: float = EMA_ALPHA):
        self.alpha = alpha
        self.ema = np.zeros(n_arms, dtype=np.float64)  # §8: all entries start at 0
        self.train_ema = np.zeros(n_arms, dtype=np.float64)  # §9: starts at 0 too

    def vector(self) -> np.ndarray:
        """A copy of the current context, safe to hand to a teacher."""
        return self.ema.copy()

    def learning_progress(self, arm: int, batch_success: float) -> float:
        """§9: batch_success(a) - train_ema_before(a). Call before `update`."""
        return float(batch_success - self.train_ema[arm])

    def update(self, arm: int, batch_success: float) -> None:
        """§8, §9: x <- (1 - alpha) * x + alpha * batch_success for both EMAs. NaN is ignored."""
        if math.isnan(batch_success):
            return
        for x in (self.ema, self.train_ema):
            x[arm] = (1 - self.alpha) * x[arm] + self.alpha * batch_success

    def overwrite_from_eval(self, per_arm_success: np.ndarray) -> None:
        """§8: every evaluation replaces all context entries with fresh measurements.

        Only the context: evaluation success (T_max steps, 20 fixed mazes) isn't comparable with
        batch_success (one 128-step rollout, random training mazes), so train_ema is left alone.
        """
        per_arm_success = np.asarray(per_arm_success, dtype=np.float64)
        if per_arm_success.shape != self.ema.shape:
            raise ValueError(f"expected shape {self.ema.shape}, got {per_arm_success.shape}")
        self.ema[:] = per_arm_success

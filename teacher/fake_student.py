"""A cheap stand-in for PPOStudent, so teachers can be developed without PPO.

The model:
- A hidden skill in [0, 1] per arm, starting at 0.
- Training on arm a moves skill[a] towards 1 by rate[size] * gate * (1 - skill[a]).
  Bigger mazes learn more slowly.
- Prerequisites: the gate is about 1 for short paths. For medium and long paths it stays
  near `gate_floor` until the next-easier path bin of the same size passes about 0.5.
- Spillover: neighbouring arms (path bin +-1 in the same size, size +-1 with the same
  path bin) get `spillover` times the same kind of improvement.
- Each update, episodes finish at a rate set by the episode length (long when failing,
  up to T_max), so 15x15 updates often have no finished episode and batch_success is NaN,
  as with the real student.
- batch_success is a binomial sample of the skill before the update (the rollout happens
  before the gradient step). Evaluation is a binomial sample over 20 mazes per arm.
"""

import math

import numpy as np

from common.constants import (
    EVAL_MAZES_PER_ARM,
    N_ARMS,
    PATH_BINS,
    SIZES,
    STEPS_PER_UPDATE,
    arm_to_size_path,
    size_path_to_arm,
    t_max,
)
from common.interfaces import PPO_DIAGNOSTICS


class FakeStudent:
    def __init__(
        self,
        seed: int = 0,
        rates: tuple[float, ...] = (0.02, 0.01, 0.005),
        spillover: float = 0.2,
        gate_floor: float = 0.02,
        gate_width: float = 0.05,
        success_len_frac: float = 0.25,
    ):
        self.rng = np.random.default_rng(seed)
        self.rates = rates
        self.spillover = spillover
        self.gate_floor = gate_floor
        self.gate_width = gate_width
        self.success_len_frac = success_len_frac
        self.skill = np.zeros(N_ARMS)

    def _gate(self, arm: int) -> float:
        size_idx, path_idx = arm_to_size_path(arm)
        if path_idx == 0:
            return 1.0
        easier = self.skill[size_path_to_arm(size_idx, path_idx - 1)]
        sigmoid = 1.0 / (1.0 + math.exp(-(easier - 0.5) / self.gate_width))
        return self.gate_floor + (1.0 - self.gate_floor) * sigmoid

    def _neighbours(self, arm: int) -> list[int]:
        size_idx, path_idx = arm_to_size_path(arm)
        out = []
        for s, p in ((size_idx, path_idx - 1), (size_idx, path_idx + 1),
                     (size_idx - 1, path_idx), (size_idx + 1, path_idx)):
            if 0 <= s < len(SIZES) and 0 <= p < len(PATH_BINS):
                out.append(size_path_to_arm(s, p))
        return out

    def _improve(self, arm: int, scale: float) -> None:
        size_idx, _ = arm_to_size_path(arm)
        gain = scale * self.rates[size_idx] * self._gate(arm) * (1.0 - self.skill[arm])
        self.skill[arm] = min(1.0, self.skill[arm] + gain)

    def _sample_batch(self, arm: int) -> tuple[int, float]:
        size_idx, _ = arm_to_size_path(arm)
        T = t_max(SIZES[size_idx])
        p = self.skill[arm]
        mean_len = p * self.success_len_frac * T + (1.0 - p) * T
        n_finished = int(self.rng.poisson(STEPS_PER_UPDATE / mean_len))
        if n_finished == 0:
            return 0, float("nan")
        return n_finished, self.rng.binomial(n_finished, p) / n_finished

    def train_one_update(self, arm: int) -> dict:
        n_finished, batch_success = self._sample_batch(arm)
        self._improve(arm, 1.0)
        for nb in self._neighbours(arm):
            self._improve(nb, self.spillover)
        out = {"env_steps": STEPS_PER_UPDATE, "batch_success": batch_success, "n_finished": n_finished}
        out.update({k: float("nan") for k in PPO_DIAGNOSTICS})
        return out

    def evaluate(self) -> np.ndarray:
        return self.rng.binomial(EVAL_MAZES_PER_ARM, self.skill) / EVAL_MAZES_PER_ARM

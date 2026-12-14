"""A cheap stand-in for PPOStudent, so teachers can be developed without PPO.

The model:
- A hidden skill in [0, 1] per arm, starting at 0.
- Training on arm a moves skill[a] towards 1 by rate[size] * gate * (1 - skill[a]).
  Bigger mazes learn more slowly.
- Prerequisites: the gate is about 1 for short paths. For medium and long paths it stays
  near `gate_floor` until the next-easier path bin of the same size passes about 0.5.
- Spillover: neighbouring arms (path bin +-1 in the same size, size +-1 with the same
  path bin) get `spillover` times the same kind of improvement.
- Each update simulates the real student's rollout and counting rule (spec §7): all
  NUM_ENVS envs start a fresh episode on the chosen arm and run NUM_STEPS steps.
  - Each episode succeeds with probability skill[a] (the skill before the update: the
    rollout happens before the gradient step). A success takes an exponential number of
    steps with mean `success_len_frac * T_max`; a failure runs to T_max, which never fits
    in one rollout.
  - Episodes that reach the goal within the rollout are counted. An env that finished none
    counts one failed "cut" episode; an env that finished some ignores its unfinished last
    episode.
  - So n_finished >= NUM_ENVS and batch_success is never NaN. batch_success is
    speed-limited: a success too slow for one rollout counts as a failure, so on 15x15 it
    sits well below the skill, as with the real student (spec §15).
- Evaluation is a binomial sample of the skill over 20 mazes per arm (T_max steps, no cut).
"""

import math

import numpy as np

from common.constants import (
    EVAL_MAZES_PER_ARM,
    N_ARMS,
    NUM_ENVS,
    NUM_STEPS,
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

    def _sample_env(self, p: float, mean_success_len: float) -> tuple[int, int]:
        """One env's rollout (spec §7): (counted episodes, counted successes)."""
        steps_left, successes = NUM_STEPS, 0
        while True:
            if self.rng.random() >= p:
                break  # a failure runs to T_max > NUM_STEPS: unfinished at the cut
            length = max(1, math.ceil(self.rng.exponential(mean_success_len)))
            if length > steps_left:
                break  # a success too slow to finish before the cut
            steps_left -= length
            successes += 1
        if successes == 0:
            return 1, 0  # the whole rollout was one unfinished episode: one cut failure
        return successes, successes  # the unfinished last episode is ignored

    def _sample_batch(self, arm: int) -> tuple[int, float]:
        size_idx, _ = arm_to_size_path(arm)
        mean_success_len = self.success_len_frac * t_max(SIZES[size_idx])
        n_finished = successes = 0
        for _ in range(NUM_ENVS):
            n, s = self._sample_env(self.skill[arm], mean_success_len)
            n_finished += n
            successes += s
        return n_finished, successes / n_finished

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

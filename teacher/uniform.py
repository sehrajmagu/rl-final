"""Uniform random teacher: the baseline curriculum (spec §10)."""

import numpy as np

from common.constants import N_ARMS
from common.interfaces import Teacher


class UniformTeacher(Teacher):
    def __init__(self, n_arms: int = N_ARMS, seed: int = 0):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)

    def choose(self, context: np.ndarray) -> int:
        return int(self.rng.integers(self.n_arms))

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        pass  # ignores feedback by design

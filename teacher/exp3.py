"""EXP3 teacher (spec §9, §10). Person B."""

import numpy as np

from common.constants import N_ARMS
from common.interfaces import Teacher


class EXP3Teacher(Teacher):
    """Adversarial bandit; ignores the context.

    Spec §9: EXP3 needs rewards in [0, 1], so `update` rescales the signed
    learning progress with (reward + 1) / 2.
    Hyperparameters (e.g. exploration rate gamma) are Person B's choice; record
    the final values in docs/shared-spec.md.
    """

    def __init__(self, n_arms: int = N_ARMS, seed: int = 0, **kwargs):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.kwargs = kwargs

    def choose(self, context: np.ndarray) -> int:
        raise NotImplementedError("Person B: sample from the EXP3 distribution")

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        raise NotImplementedError("Person B: importance-weighted EXP3 update on (reward + 1) / 2")

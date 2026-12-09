"""D-LinUCB teacher: discounted LinUCB (spec §8-10). Person B."""

import numpy as np

from common.constants import N_ARMS
from common.interfaces import Teacher


class DLinUCBTeacher(Teacher):
    """Contextual bandit on the 9-dim per-arm success context.

    Spec §8: the teacher may append a bias term of 1 to the context.
    Spec §10: `update` receives the context that was used at `choose` time.
    Hyperparameters (discount, exploration alpha, regulariser) and whether each arm
    has its own linear model are Person B's choice; record them in docs/shared-spec.md.
    """

    def __init__(self, n_arms: int = N_ARMS, seed: int = 0, **kwargs):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.kwargs = kwargs

    def choose(self, context: np.ndarray) -> int:
        raise NotImplementedError("Person B: argmax of discounted UCB scores")

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        raise NotImplementedError("Person B: discounted least-squares update for `arm`")

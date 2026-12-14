"""EXP3 teacher (spec §9, §10). Person B."""

import math

import numpy as np

from common.constants import N_ARMS, STEPS_PER_UPDATE, TOTAL_STEPS
from common.interfaces import Teacher

# Spec §12: about 1,950 teacher decisions per run.
DEFAULT_HORIZON = math.ceil(TOTAL_STEPS / STEPS_PER_UPDATE)


def theory_gamma(n_arms: int = N_ARMS, horizon: int = DEFAULT_HORIZON, switches: int = 0) -> float:
    """Exploration rate from Auer et al. (2002).

    switches = 0: Cor. 3.2 (EXP3, regret vs the best fixed arm).
    switches = S > 0: Cor. 8.3 (EXP3.S with share = 1 / horizon, regret vs the best
    sequence of arms with at most S switches).
    """
    if switches == 0:
        return min(1.0, math.sqrt(n_arms * math.log(n_arms) / ((math.e - 1) * horizon)))
    return min(1.0, math.sqrt(n_arms * (switches * math.log(n_arms * horizon) + math.e)
                              / ((math.e - 1) * horizon)))


class EXP3Teacher(Teacher):
    """Adversarial bandit (Auer et al. 2002); ignores the context.

        p(a)  = (1 - gamma) * w(a) / sum(w) + gamma / K
        xhat  = x / p(A) on the played arm, 0 elsewhere    (unbiased estimate)
        w(a) <- w(a) * exp(gamma * xhat(a) / K)
        w(a) <- w(a) + e * share / K * sum(w)               (only if share > 0: EXP3.S)

    Spec §9: rewards must lie in [0, 1], so `update` uses x = (reward + 1) / 2.
    The weights are renormalised after every update; both update rules scale
    linearly in w, so this changes nothing but avoids overflow.

    gamma: exploration rate; default is the Cor. 3.2 value for ~1,950 decisions (about 0.077).
    share: 0 gives EXP3; > 0 gives EXP3.S, which tracks a switching best arm.
    """

    def __init__(self, n_arms: int = N_ARMS, seed: int = 0, gamma: float | None = None,
                 share: float = 0.0):
        self.n_arms = n_arms
        self.gamma = theory_gamma(n_arms) if gamma is None else gamma
        self.share = share
        self.rng = np.random.default_rng(seed)
        self.w = np.full(n_arms, 1.0 / n_arms)

    def probs(self) -> np.ndarray:
        return (1 - self.gamma) * self.w / self.w.sum() + self.gamma / self.n_arms

    def choose(self, context: np.ndarray) -> int:
        return int(self.rng.choice(self.n_arms, p=self.probs()))

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        # Weights only change in update(), so probs() here equals the
        # distribution `arm` was sampled from in choose().
        p = self.probs()
        x = min(1.0, max(0.0, (reward + 1.0) / 2.0))
        total = self.w.sum()
        self.w[arm] *= math.exp(self.gamma * (x / p[arm]) / self.n_arms)
        if self.share > 0:
            self.w += math.e * self.share / self.n_arms * total
        self.w /= self.w.sum()

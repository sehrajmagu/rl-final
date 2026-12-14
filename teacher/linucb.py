"""D-LinUCB teacher: discounted LinUCB (spec §8-10). Person B.

Russac, Vernade & Cappe (2019), written in "discount" form. With weight gamma^(t-s)
on the observation from round s:

    V_t  = sum_s gamma^(t-s)    phi_s phi_s^T + lam I
    Vt_t = sum_s gamma^(2(t-s)) phi_s phi_s^T + lam I
    b_t  = sum_s gamma^(t-s)    r_s phi_s,          theta_t = V_t^{-1} b_t
    UCB(a) = phi(x, a)^T theta + beta * ||phi(x, a)||_{V^{-1} Vt V^{-1}}

gamma = 1 recovers LinUCB / OFUL (Abbasi-Yadkori et al. 2011), since then Vt = V.

Discounting is by *round*, not by observation: run.py skips `update` when
batch_success is NaN (spec §15), but those rounds still pass time. So `choose`
applies the decay (V <- gamma V + (1 - gamma) lam I, and the same for Vt with gamma^2
and for b) after scoring, and `update` adds the new observation with weight 1.
That reproduces the recursion above exactly.
"""

import math

import numpy as np

from common.constants import N_ARMS, PATH_BINS, SIZES, arm_to_size_path, size_path_to_arm
from common.interfaces import Teacher


# --- feature maps phi(context, arm) ------------------------------------------------
def disjoint_features(context: np.ndarray, arm: int) -> np.ndarray:
    """e_arm (kron) [context, 1]: an independent linear model per arm (Li et al. 2010). D = 90."""
    block = len(context) + 1
    phi = np.zeros(N_ARMS * block)
    phi[arm * block:(arm + 1) * block] = np.append(context, 1.0)  # spec §8: bias term 1
    return phi


def shared_features(context: np.ndarray, arm: int) -> np.ndarray:
    """One linear model for all arms, D = 6.

    [1, x_a, x_a (1 - x_a), ready_a, size_idx / 2, path_idx / 2]
    x_a (1 - x_a) peaks at 50% success, where a logistic learning curve makes the
    most progress. ready_a is the smallest success rate among the arm's easier
    neighbours (path bin - 1 in the same size, size - 1 with the same bin), or 1 for arm 0.
    """
    s, p = arm_to_size_path(arm)
    prereq = []
    if p > 0:
        prereq.append(context[size_path_to_arm(s, p - 1)])
    if s > 0:
        prereq.append(context[size_path_to_arm(s - 1, p)])
    ready = min(prereq) if prereq else 1.0
    xa = float(context[arm])
    return np.array([1.0, xa, xa * (1 - xa), ready,
                     s / (len(SIZES) - 1), p / (len(PATH_BINS) - 1)])


def onehot_features(context: np.ndarray, arm: int) -> np.ndarray:
    """Like `shared`, with the grid position dummy-coded instead of linear. D = 8.

    [1, x_a, x_a (1 - x_a), ready_a, [size = 11], [size = 15], [path = medium], [path = long]]
    7x7 and short are the reference levels (all indicators 0), absorbed by the bias.
    With size/2 and path/2, a medium arm's position features are the midpoint of short and
    long; the UCB index is convex in phi, so a medium arm could only win through its
    other features. Here the three levels are affinely independent, so the model can
    prefer the middle of the grid.
    """
    s, p = arm_to_size_path(arm)
    base = shared_features(context, arm)[:4]
    pos = np.zeros(4)
    if s > 0:
        pos[s - 1] = 1.0
    if p > 0:
        pos[2 + p - 1] = 1.0
    return np.concatenate([base, pos])


FEATURES = {
    # name: (function, dimension, bound L on ||phi||_2 for context in [0, 1]^9)
    "shared": (shared_features, 6, math.sqrt(5 + 0.25 ** 2)),
    "onehot": (onehot_features, 8, math.sqrt(5 + 0.25 ** 2)),
    "disjoint": (disjoint_features, N_ARMS * (N_ARMS + 1), math.sqrt(N_ARMS + 1)),
}


class DLinUCBTeacher(Teacher):
    """Contextual bandit on the 9-dim per-arm success context.

    gamma = 0.999 and the theoretical beta were picked with the "shared" features on the
    fake student, seeds 100-105, then checked on seeds 200-209 through run.py. The default
    features are "onehot", because "shared" can hardly prefer a medium arm (see
    `onehot_features`).

    features: "onehot" (dummy-coded grid position, D = 8, default), "shared" (linear grid
        position, D = 6) or "disjoint" (one model per arm, D = 90).
    gamma: discount per round; effective memory is about 1 / (1 - gamma) rounds.
    lam: ridge regulariser.
    alpha: constant exploration width beta. None uses the theoretical beta_t of
        Russac et al. (2019), with sigma (sub-Gaussian noise; rewards in [-1, 1] give
        sigma = 1), S (bound on ||theta||) and delta (failure probability).
    """

    def __init__(self, n_arms: int = N_ARMS, seed: int = 0, features: str = "onehot",
                 gamma: float = 0.999, lam: float = 1.0, alpha: float | None = None,
                 sigma: float = 1.0, S: float = 1.0, delta: float = 0.05):
        if features not in FEATURES:
            raise ValueError(f"features must be one of {sorted(FEATURES)}, got {features!r}")
        self.n_arms = n_arms
        self.phi, self.dim, self.L = FEATURES[features]
        self.gamma, self.lam, self.alpha = gamma, lam, alpha
        self.sigma, self.S, self.delta = sigma, S, delta
        self.rng = np.random.default_rng(seed)
        self.V = lam * np.eye(self.dim)
        self.Vt = lam * np.eye(self.dim)
        self.b = np.zeros(self.dim)
        self.t = 0                # rounds so far (calls to choose)
        self.last_scores = None   # UCB per arm from the last choose(), for diagnostics

    def beta(self) -> float:
        if self.alpha is not None:
            return self.alpha
        g, d = self.gamma, self.dim
        eff_n = self.t if g == 1 else (1 - g ** (2 * self.t)) / (1 - g ** 2)
        return math.sqrt(self.lam) * self.S + self.sigma * math.sqrt(
            2 * math.log(1 / self.delta) + d * math.log(1 + self.L ** 2 * eff_n / (self.lam * d)))

    def scores(self, context: np.ndarray) -> np.ndarray:
        Vinv = np.linalg.inv(self.V)
        theta = Vinv @ self.b
        M = Vinv @ self.Vt @ Vinv
        Phi = np.stack([self.phi(context, a) for a in range(self.n_arms)])
        width = np.sqrt(np.maximum(np.einsum("kd,de,ke->k", Phi, M, Phi), 0.0))
        return Phi @ theta + self.beta() * width

    def choose(self, context: np.ndarray) -> int:
        ucb = self.scores(np.asarray(context, dtype=np.float64))
        self.last_scores = ucb
        best = np.flatnonzero(ucb >= ucb.max() - 1e-12)
        arm = int(self.rng.choice(best))
        self._decay()  # one round passes, whether or not update() follows
        return arm

    def _decay(self) -> None:
        g, I = self.gamma, np.eye(self.dim)
        self.V = g * self.V + (1 - g) * self.lam * I
        self.Vt = g ** 2 * self.Vt + (1 - g ** 2) * self.lam * I
        self.b = g * self.b
        self.t += 1

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        f = self.phi(np.asarray(context, dtype=np.float64), arm)
        self.V += np.outer(f, f)
        self.Vt += np.outer(f, f)
        self.b += reward * f

"""Bandit teachers for curriculum learning (numpy only).

Interface shared by every teacher:
    teacher.choose(context: np.ndarray) -> int
    teacher.update(arm: int, context: np.ndarray, reward: float) -> None

`context` passed to update() must be the SAME vector that was passed to the
choose() call that produced `arm` (i.e. the pre-batch context).

Teachers
--------
UniformTeacher   - baseline, ignores everything.
EXP3Teacher      - Auer et al. (2002) EXP3; with share > 0 it is EXP3.S
                   (tracks the best *switching* sequence of arms).
DLinUCBTeacher   - Russac, Vernade & Cappe (2019) D-LinUCB, written in
                   "discount" form. gamma = 1 recovers LinUCB/OFUL
                   (Abbasi-Yadkori et al. 2011).

Feature maps for D-LinUCB (phi(x, a) in R^D)
--------------------------------------------
disjoint_features(K, d) - phi = e_a (kron) [x, 1]; one weight vector per arm
                          (Li et al. 2010 "disjoint" model). D = K * (d + 1).
curriculum_features()   - small shared map for the 3x3 maze grid, D = 6;
                          lets what is learned on one arm transfer to others.
"""

import numpy as np


# ----------------------------------------------------------------------------
# Reward scaling (EXP3 needs rewards in [0, 1])
# ----------------------------------------------------------------------------
class RewardScaler:
    """Maps raw teacher rewards to [0, 1].

    mode="fixed":    affine map of a known range [lo, hi] onto [0, 1].
    mode="quantile": Graves et al. (2017) style adaptive scaling: map the
                     20th/80th percentiles of the last `window` raw rewards to
                     0/1 and clip. Learning-progress rewards are tiny (~1e-2)
                     compared with their range [-1, 1], so the fixed map leaves
                     EXP3 almost unable to tell arms apart.
    """

    def __init__(self, mode="fixed", lo=-1.0, hi=1.0, window=500, q=(20, 80)):
        self.mode, self.lo, self.hi = mode, lo, hi
        self.window, self.q = window, q
        self.history = []

    def __call__(self, r):
        if self.mode == "fixed":
            return float(np.clip((r - self.lo) / (self.hi - self.lo), 0.0, 1.0))
        self.history.append(r)
        self.history = self.history[-self.window:]
        lo, hi = np.percentile(self.history, self.q)
        if hi - lo < 1e-8:
            return 0.5
        return float(np.clip((r - lo) / (hi - lo), 0.0, 1.0))


# ----------------------------------------------------------------------------
# 1. Uniform random
# ----------------------------------------------------------------------------
class UniformTeacher:
    def __init__(self, n_arms=9, seed=None):
        self.K = n_arms
        self.rng = np.random.default_rng(seed)

    def choose(self, context):
        return int(self.rng.integers(self.K))

    def update(self, arm, context, reward):
        pass


# ----------------------------------------------------------------------------
# 2. EXP3 / EXP3.S (Auer, Cesa-Bianchi, Freund & Schapire 2002)
# ----------------------------------------------------------------------------
class EXP3Teacher:
    """EXP3 with uniform exploration gamma; EXP3.S if share > 0.

    p_t(i) = (1 - gamma) w_i / sum_j w_j + gamma / K
    xhat   = x_t / p_t(A_t) on the played arm, 0 elsewhere (unbiased estimate)
    w_i   <- w_i * exp(gamma * xhat_i / K)                         (EXP3)
    w_i   <- w_i * exp(gamma * xhat_i / K) + (e * share / K) * sum_j w_j
                                                                  (EXP3.S)

    Guarantees (rewards in [0, 1], oblivious adversary, horizon T):
      EXP3   : E[regret vs best fixed arm] <= 2 sqrt(e - 1) sqrt(T K ln K)
      EXP3.S : with share = 1/T and gamma tuned for S switches,
               E[regret vs best sequence with S switches]
               = O(sqrt(K T S ln(K T))).
    Use theory_gamma() for the tuned gamma values.
    """

    def __init__(self, n_arms=9, gamma=0.1, share=0.0, scaler=None, seed=None):
        self.K, self.gamma, self.share = n_arms, gamma, share
        self.scaler = scaler or RewardScaler("fixed", -1.0, 1.0)
        self.w = np.ones(n_arms) / n_arms  # kept normalised (updates are 1-homogeneous)
        self.rng = np.random.default_rng(seed)
        self.p = self.probs()

    @staticmethod
    def theory_gamma(K, T, switches=0):
        if switches == 0:  # Auer et al. Cor. 3.2 with g = T
            return min(1.0, np.sqrt(K * np.log(K) / ((np.e - 1) * T)))
        # Auer et al. Cor. 8.3 with alpha = 1/T
        return min(1.0, np.sqrt(K * (switches * np.log(K * T) + np.e) / ((np.e - 1) * T)))

    def probs(self):
        return (1 - self.gamma) * self.w / self.w.sum() + self.gamma / self.K

    def choose(self, context=None):
        self.p = self.probs()
        return int(self.rng.choice(self.K, p=self.p))

    def update(self, arm, context, reward):
        x = self.scaler(reward)
        xhat = np.zeros(self.K)
        xhat[arm] = x / self.p[arm]
        total = self.w.sum()
        self.w = self.w * np.exp(self.gamma * xhat / self.K)
        if self.share > 0:
            self.w = self.w + np.e * self.share / self.K * total
        self.w /= self.w.sum()


# ----------------------------------------------------------------------------
# 3. D-LinUCB (Russac, Vernade & Cappe 2019)
# ----------------------------------------------------------------------------
def disjoint_features(n_arms=9, context_dim=9):
    """phi(x, a) = e_a kron [x, 1]: an independent linear model per arm."""
    block = context_dim + 1

    def phi(x, a):
        out = np.zeros(n_arms * block)
        out[a * block:(a + 1) * block] = np.append(x, 1.0)
        return out

    phi.dim = n_arms * block
    phi.max_norm = np.sqrt(block)  # ||phi|| <= L when x in [0, 1]^d
    return phi


def curriculum_features(n_sizes=3, n_bins=3):
    """Small shared feature map for the size x path-length grid (D = 6).

    [1, x_a, x_a (1 - x_a), ready_a, size_idx / 2, path_idx / 2]
    x_a (1 - x_a) peaks at 50% success: under a logistic learning curve the
    expected learning progress is proportional to it ("zone of proximal
    development"). ready_a = min success rate of the arm's prerequisites
    (one step easier in size or in path length), 1 for arm 0.
    """
    def phi(x, a):
        s, p = divmod(a, n_bins)
        prereq = []
        if p > 0:
            prereq.append(x[s * n_bins + p - 1])
        if s > 0:
            prereq.append(x[(s - 1) * n_bins + p])
        ready = min(prereq) if prereq else 1.0
        xa = x[a]
        return np.array([1.0, xa, xa * (1 - xa), ready,
                         s / (n_sizes - 1), p / (n_bins - 1)])

    phi.dim = 6
    phi.max_norm = np.sqrt(1 + 1 + 0.25 ** 2 + 1 + 1 + 1)
    return phi


class DLinUCBTeacher:
    """Discounted LinUCB.

    With weights gamma^(t-s) on the observation from round s:
      V_t  = sum_s gamma^(t-s)   phi_s phi_s^T + lam I
      Vt_t = sum_s gamma^(2(t-s)) phi_s phi_s^T + lam I
      b_t  = sum_s gamma^(t-s)   r_s phi_s
      theta_t = V_t^{-1} b_t
      UCB(a) = phi(x,a)^T theta_t + beta_t * ||phi(x,a)||_{V_t^{-1} Vt_t V_t^{-1}}
      beta_t = sqrt(lam) S
               + sigma sqrt(2 log(1/delta)
                            + D log(1 + L^2 (1 - gamma^(2t)) / (lam D (1 - gamma^2))))
    Recursions: V <- gamma V + phi phi^T + (1-gamma) lam I  (similarly Vt with gamma^2).
    gamma = 1 gives OFUL/LinUCB, with Vt = V and the usual ||phi||_{V^{-1}} bonus.

    alpha: if not None, use a constant beta_t = alpha (common in practice:
    the theoretical beta is very conservative). alpha = None uses the formula.
    sigma: sub-Gaussian noise level. LP rewards lie in [-1, 1], so sigma = 1 is valid.
    S: bound on ||theta||_2.
    """

    def __init__(self, phi, gamma=0.99, lam=1.0, alpha=0.3, delta=0.05,
                 sigma=1.0, S=1.0, seed=None):
        self.phi, self.D = phi, phi.dim
        self.gamma, self.lam, self.alpha = gamma, lam, alpha
        self.delta, self.sigma, self.S = delta, sigma, S
        self.L = phi.max_norm
        self.V = lam * np.eye(self.D)
        self.Vt = lam * np.eye(self.D)
        self.b = np.zeros(self.D)
        self.t = 0
        self.rng = np.random.default_rng(seed)
        self.last_ucb = None  # for logging/diagnostics

    def beta(self):
        if self.alpha is not None:
            return self.alpha
        g, D, lam = self.gamma, self.D, self.lam
        if g < 1:
            eff_n = (1 - g ** (2 * self.t)) / (1 - g ** 2)
        else:
            eff_n = self.t
        return (np.sqrt(lam) * self.S + self.sigma * np.sqrt(
            2 * np.log(1 / self.delta) + D * np.log(1 + self.L ** 2 * eff_n / (lam * D))))

    def choose(self, context):
        K = len(context)
        Vinv = np.linalg.inv(self.V)
        theta = Vinv @ self.b
        M = Vinv @ self.Vt @ Vinv
        Phi = np.stack([self.phi(context, a) for a in range(K)])  # K x D
        mean = Phi @ theta
        width = np.sqrt(np.maximum(np.einsum("kd,de,ke->k", Phi, M, Phi), 0.0))
        ucb = mean + self.beta() * width
        self.last_ucb = ucb
        best = np.flatnonzero(ucb >= ucb.max() - 1e-12)
        return int(self.rng.choice(best))

    def update(self, arm, context, reward):
        f = self.phi(context, arm)
        g, lam, I = self.gamma, self.lam, np.eye(self.D)
        self.V = g * self.V + np.outer(f, f) + (1 - g) * lam * I
        self.Vt = g ** 2 * self.Vt + np.outer(f, f) + (1 - g ** 2) * lam * I
        self.b = g * self.b + reward * f
        self.t += 1


# ----------------------------------------------------------------------------
# Reference: a hand-designed threshold curriculum (not a bandit)
# ----------------------------------------------------------------------------
class ThresholdTeacher:
    """Train on the easiest arm whose success rate is below `thr`.

    Uses only the context, so it also runs with the real student. It is a
    reference for what hand-coded domain knowledge achieves, not one of the
    three compared teachers.
    """

    def __init__(self, n_arms=9, n_bins=3, thr=0.7):
        self.order = sorted(range(n_arms), key=lambda a: sum(divmod(a, n_bins)))
        self.thr = thr

    def choose(self, context):
        for a in self.order:
            if context[a] < self.thr:
                return a
        return int(np.argmin(context))

    def update(self, arm, context, reward):
        pass


# ----------------------------------------------------------------------------
# Logging (use the same logger with the real PPO student)
# ----------------------------------------------------------------------------
class TeacherLog:
    """Per-update record of (arm, reward, context). Save with .save(path)."""

    def __init__(self):
        self.arms, self.rewards, self.contexts = [], [], []

    def record(self, arm, reward, context):
        self.arms.append(int(arm))
        self.rewards.append(float(reward))
        self.contexts.append(np.asarray(context, dtype=float).copy())

    def save(self, path, **extra):
        np.savez(path, arms=np.array(self.arms), rewards=np.array(self.rewards),
                 contexts=np.array(self.contexts), **extra)

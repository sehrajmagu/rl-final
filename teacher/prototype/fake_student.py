"""A cheap stand-in for the PPO student, for testing teachers (numpy only).

Arms: arm = 3 * size_idx + path_idx, with size_idx, path_idx in {0, 1, 2}.

Model
-----
Each arm a has a logit z_a and success probability p_a = sigmoid(z_a).
* Prerequisites: arm (s, p) depends on (s, p-1) and (s-1, p).
  gate_a = prod_{q in prereq(a)} min(1, p_q / tau), so an arm can only be
  learned once its easier neighbours are partly mastered (p_q ~ tau).
* Training one batch on arm a:
      z_a += eta * gate_a * (1 + noise)
  and each neighbour b of a (harder or easier) gets z_b += rho * eta * gate_b
  (transfer). Because p = sigmoid(z), dp/dz = p (1 - p): progress is slow
  at 0% success (sparse reward), fastest near 50%, slow near 100%.
* Forgetting: every arm's logit decays towards its initial value at rate
  `forget` per batch, so mastered arms need occasional revisits.
* Observation: a batch on arm a runs n_a episodes (fewer for larger mazes,
  as with a fixed step budget per rollout) and returns the fraction solved,
  Binomial(n_a, p_a) / n_a, measured BEFORE the gradient update (as in PPO:
  collect rollout, then update).

The simulator also exposes true success probabilities, so experiments can
measure the true expected teacher reward and its drift.
"""

import numpy as np

N_SIZES, N_BINS = 3, 3
K = N_SIZES * N_BINS


def prerequisites(a):
    s, p = divmod(a, N_BINS)
    out = []
    if p > 0:
        out.append(s * N_BINS + p - 1)
    if s > 0:
        out.append((s - 1) * N_BINS + p)
    return out


def neighbours(a):
    s, p = divmod(a, N_BINS)
    out = []
    for ds, dp in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        if 0 <= s + ds < N_SIZES and 0 <= p + dp < N_BINS:
            out.append((s + ds) * N_BINS + p + dp)
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class FakeStudent:
    def __init__(self, eta=0.08, rho=0.3, tau=0.5, forget=0.001, noise=0.3,
                 base_logit=-0.85, difficulty_step=2.0,
                 episodes_per_size=(32, 16, 8), seed=None):
        self.eta, self.rho, self.tau = eta, rho, tau
        self.forget, self.noise = forget, noise
        self.rng = np.random.default_rng(seed)
        diff = np.array([sum(divmod(a, N_BINS)) for a in range(K)])
        self.z0 = base_logit - difficulty_step * diff
        self.z = self.z0.copy()
        self.n_eps = np.array([episodes_per_size[a // N_BINS] for a in range(K)])
        self.prereq = [prerequisites(a) for a in range(K)]
        self.neigh = [neighbours(a) for a in range(K)]

    # --- ground truth (not available for the real student) ------------------
    @property
    def p(self):
        return sigmoid(self.z)

    def gate(self, a, p=None):
        p = self.p if p is None else p
        g = 1.0
        for q in self.prereq[a]:
            g *= min(1.0, p[q] / self.tau)
        return g

    # --- interaction ---------------------------------------------------------
    def evaluate(self, a, n):
        """Success fraction on n fresh episodes of arm a (no learning)."""
        return self.rng.binomial(n, self.p[a]) / n

    def train_batch(self, a):
        """Collect one rollout batch on arm a, then update. Returns success rate."""
        success = self.evaluate(a, self.n_eps[a])
        p = self.p
        dz = np.zeros(K)
        dz[a] += self.eta * self.gate(a, p) * (1 + self.noise * self.rng.standard_normal())
        for b in self.neigh[a]:
            dz[b] += self.rho * self.eta * self.gate(b, p)
        self.z += dz - self.forget * (self.z - self.z0)
        return success


class ContextTracker:
    """Per-arm EMA of training success, refreshed by periodic evaluation.

    This mirrors the protocol agreed with the student side; keep the constants
    in sync with the real implementation.
    """

    def __init__(self, n_arms=K, ema=0.1, eval_every=25, eval_episodes=8,
                 eval_weight=0.5):
        self.ema = np.zeros(n_arms)
        self.beta, self.eval_every = ema, eval_every
        self.eval_episodes, self.eval_weight = eval_episodes, eval_weight
        self.t = 0

    def context(self):
        return self.ema.copy()

    def observe(self, arm, success):
        self.ema[arm] = (1 - self.beta) * self.ema[arm] + self.beta * success

    def maybe_evaluate(self, student, force=False):
        self.t += 1
        if force or self.t % self.eval_every == 0:
            ev = np.array([student.evaluate(a, self.eval_episodes)
                           for a in range(len(self.ema))])
            w = 1.0 if force else self.eval_weight
            self.ema = (1 - w) * self.ema + w * ev


# ----------------------------------------------------------------------------
# Teacher rewards
# ----------------------------------------------------------------------------
def teacher_reward(kind, success, ema_before):
    if kind == "lp":
        return success - ema_before
    if kind == "alp":
        return abs(success - ema_before)
    if kind == "success":
        return success
    raise ValueError(kind)


def _binom_pmf(n, p):
    from math import comb
    k = np.arange(n + 1)
    c = np.array([comb(n, int(i)) for i in k], dtype=float)
    return k / n, c * p ** k * (1 - p) ** (n - k)


def expected_rewards(kind, student, ema):
    """True E[reward | arm, current state] for every arm (simulator only)."""
    p = student.p
    if kind == "lp":
        return p - ema
    if kind == "success":
        return p.copy()
    out = np.zeros(K)
    for a in range(K):
        frac, pmf = _binom_pmf(student.n_eps[a], p[a])
        out[a] = np.sum(pmf * np.abs(frac - ema[a]))
    return out


# ----------------------------------------------------------------------------
# One training run
# ----------------------------------------------------------------------------
def run(teacher, T=2000, reward_kind="lp", student_kwargs=None,
        tracker_kwargs=None, seed=0):
    """Run teacher + fake student for T PPO updates. Returns a dict of arrays."""
    student = FakeStudent(seed=seed, **(student_kwargs or {}))
    tracker = ContextTracker(**(tracker_kwargs or {}))
    tracker.maybe_evaluate(student, force=True)  # initial context
    tracker.t = 0

    arms = np.zeros(T, dtype=int)
    rewards = np.zeros(T)
    contexts = np.zeros((T, K))
    true_p = np.zeros((T, K))
    mu = np.zeros((T, K))  # true expected reward of each arm at time t

    for t in range(T):
        x = tracker.context()
        contexts[t], true_p[t] = x, student.p
        mu[t] = expected_rewards(reward_kind, student, x)

        a = teacher.choose(x)
        success = student.train_batch(a)
        r = teacher_reward(reward_kind, success, x[a])
        teacher.update(a, x, r)

        tracker.observe(a, success)
        tracker.maybe_evaluate(student)
        arms[t], rewards[t] = a, r

    return dict(arms=arms, rewards=rewards, contexts=contexts,
                true_p=true_p, mu=mu)


def time_to_threshold(curve, thr):
    """First index at which curve >= thr (len(curve) if never)."""
    hit = np.flatnonzero(curve >= thr)
    return int(hit[0]) if len(hit) else len(curve)

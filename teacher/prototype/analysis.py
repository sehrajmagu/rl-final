"""Non-stationarity diagnostics (numpy only).

Two views of "how fast does the teacher's reward drift?":

1. Multi-armed view (what EXP3 / D-UCB face). Let mu_t(a) = E[r_t | A_t = a]
   at time t. Besbes et al. (2014) measure drift by the variation budget
       V_T = sum_t max_a |mu_{t+1}(a) - mu_t(a)|,
   and Garivier & Moulines (2011) by the number of changes of the best arm.

2. Contextual view (what D-LinUCB faces). If mu_t(a) = phi(x_t, a)^T theta_t,
   drift is the path length of theta, B_T = sum_t ||theta_{t+1} - theta_t||_2
   (Russac et al. 2019). The means mu_t(a) can move a lot while theta stays
   put, if the context x_t tracks the change. We check this by fitting a
   single fixed theta (R^2 of a fixed linear map) and windowed thetas.

The simulator gives the true mu_t(a) for every arm. For the real student only
the logged (arm, reward, context) triples exist: use empirical_mu() and
context_fit(..., arms=...) on those (they are noisier and only see the
chosen arm).
"""

import numpy as np


# --- multi-armed view --------------------------------------------------------
def variation_budget(mu):
    """Cumulative V_t = sum_{s<t} max_a |mu_{s+1}(a) - mu_s(a)|. mu: (T, K)."""
    step = np.abs(np.diff(mu, axis=0)).max(axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def best_arm_switches(mu, smooth=1):
    """Cumulative count of changes of argmax_a mu_t(a), after moving-average
    smoothing over `smooth` steps (reduces flicker between near-tied arms)."""
    if smooth > 1:
        ker = np.ones(smooth) / smooth
        mu = np.stack([np.convolve(mu[:, a], ker, mode="same")
                       for a in range(mu.shape[1])], axis=1)
    best = mu.argmax(axis=1)
    return np.concatenate([[0], np.cumsum(best[1:] != best[:-1])])


def empirical_mu(arms, rewards, n_arms, window=100):
    """Rolling per-arm mean of observed rewards (NaN if arm unseen in window).
    Works on real-student logs."""
    T = len(arms)
    out = np.full((T, n_arms), np.nan)
    for t in range(T):
        lo = max(0, t - window + 1)
        a_w, r_w = arms[lo:t + 1], rewards[lo:t + 1]
        for a in range(n_arms):
            m = a_w == a
            if m.any():
                out[t, a] = r_w[m].mean()
    return out


# --- contextual view ---------------------------------------------------------
def _design(contexts, targets, phi, arms=None):
    T, K = contexts.shape
    if arms is None:  # simulator: true mu for every arm at every t
        X = np.array([phi(contexts[t], a) for t in range(T) for a in range(K)])
        y = targets.reshape(-1)
        tidx = np.repeat(np.arange(T), K)
    else:             # logs: only the chosen arm's observed reward
        X = np.array([phi(contexts[t], arms[t]) for t in range(T)])
        y = np.asarray(targets, dtype=float)
        tidx = np.arange(T)
    return X, y, tidx


def _ridge(X, y, lam=1e-3):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def context_fit(contexts, targets, phi, arms=None, window=250, stride=50):
    """Fit mu ~ phi(x, a)^T theta globally and in sliding windows.

    Returns dict with
      r2_fixed  : R^2 of one fixed theta over the whole run (1 = the
                  reward is a fixed linear function of context: stationary
                  contextual problem; 0 = context explains nothing)
      r2_window : mean R^2 of per-window thetas (upper bound from tracking)
      thetas    : (n_windows, D) windowed estimates
      path      : cumulative ||theta_{w+1} - theta_w||_2 across windows
    """
    X, y, tidx = _design(contexts, targets, phi, arms)
    ok = np.isfinite(y)
    X, y, tidx = X[ok], y[ok], tidx[ok]
    theta = _ridge(X, y)
    r2_fixed = 1 - np.sum((y - X @ theta) ** 2) / np.sum((y - y.mean()) ** 2)

    thetas, r2s = [], []
    T = int(tidx.max()) + 1
    for start in range(0, T - window + 1, stride):
        m = (tidx >= start) & (tidx < start + window)
        th = _ridge(X[m], y[m])
        res = y[m] - X[m] @ th
        r2s.append(1 - np.sum(res ** 2) / max(np.sum((y[m] - y[m].mean()) ** 2), 1e-12))
        thetas.append(th)
    thetas = np.array(thetas)
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(thetas, axis=0), axis=1))])
    return dict(r2_fixed=float(r2_fixed), r2_window=float(np.mean(r2s)),
                thetas=thetas, path=path, theta_fixed=theta)

"""Tests for teacher/exp3.py and teacher/linucb.py (Person B)."""

import math

import numpy as np
import pytest

from teacher.exp3 import EXP3Teacher, theory_gamma
from teacher.linucb import (
    FEATURES,
    DLinUCBTeacher,
    disjoint_features,
    onehot_features,
    shared_features,
)


# --- EXP3 --------------------------------------------------------------------------
def test_exp3_probabilities_valid_and_seeded():
    t = EXP3Teacher(seed=0)
    p = t.probs()
    assert p.shape == (9,) and np.isclose(p.sum(), 1) and (p >= t.gamma / 9 - 1e-12).all()
    a = [EXP3Teacher(seed=3).choose(np.zeros(9)) for _ in range(3)]
    assert len(set(a)) == 1


def test_exp3_theory_gamma():
    assert 0.07 < theory_gamma() < 0.08          # ~1,950 decisions, K = 9
    assert theory_gamma(9, 1950, switches=5) > theory_gamma()


def test_exp3_learns_a_fixed_best_arm():
    t = EXP3Teacher(seed=0, gamma=0.1)
    for _ in range(3000):
        a = t.choose(np.zeros(9))
        t.update(a, np.zeros(9), 1.0 if a == 4 else -1.0)   # spec §9 rescales to [0, 1]
    assert t.probs().argmax() == 4 and t.probs()[4] > 0.5


def test_exp3s_keeps_every_arm_alive():
    t = EXP3Teacher(seed=0, gamma=0.05, share=0.01)
    for _ in range(3000):
        a = t.choose(np.zeros(9))
        t.update(a, np.zeros(9), 1.0 if a == 0 else -1.0)
    assert (t.w / t.w.sum()).min() > 1e-4  # fixed share: no weight collapses


# --- D-LinUCB ----------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(FEATURES))
def test_feature_maps_shape_and_norm(name):
    phi, dim, L = FEATURES[name]
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.random(9)
        for a in range(9):
            f = phi(x, a)
            assert f.shape == (dim,) and np.linalg.norm(f) <= L + 1e-9


def test_shared_features_readiness():
    x = np.zeros(9)
    x[0], x[3] = 0.8, 0.4  # 7x7 short learned a lot, 11x11 short a bit
    assert shared_features(x, 0)[3] == 1.0          # arm 0 has no prerequisites
    assert shared_features(x, 1)[3] == 0.8          # prereq: arm 0
    assert shared_features(x, 4)[3] == pytest.approx(0.0)  # prereqs arms 3 and 1 -> min = 0
    assert disjoint_features(x, 2)[20:30].tolist() == [*x, 1.0]


def test_dlinucb_gamma_one_matches_plain_ridge():
    """gamma = 1: V = lam I + sum phi phi^T and theta is the ridge estimate."""
    rng = np.random.default_rng(1)
    t = DLinUCBTeacher(seed=0, features="shared", gamma=1.0)
    rows, ys = [], []
    for _ in range(40):
        x = rng.random(9)
        a = t.choose(x)
        r = float(rng.uniform(-1, 1))
        t.update(a, x, r)
        rows.append(shared_features(x, a)); ys.append(r)
    X, y = np.array(rows), np.array(ys)
    np.testing.assert_allclose(t.V, np.eye(6) + X.T @ X, atol=1e-10)
    np.testing.assert_allclose(t.b, X.T @ y, atol=1e-10)


def test_dlinucb_discount_matches_definition_with_skipped_updates():
    """Rounds without update (NaN batch_success) still discount older data."""
    g, lam = 0.9, 1.0
    t = DLinUCBTeacher(seed=0, features="shared", gamma=g, lam=lam)
    rng = np.random.default_rng(2)
    obs = []  # (round, phi, r)
    for s in range(1, 30):
        x = rng.random(9)
        a = t.choose(x)
        if s % 3 != 0:  # every third round has no finished episodes
            r = float(rng.uniform(-1, 1))
            t.update(a, x, r)
            obs.append((s, shared_features(x, a), r))
    T = 29
    V = lam * np.eye(6) + sum(g ** (T - s) * np.outer(f, f) for s, f, _ in obs)
    Vt = lam * np.eye(6) + sum(g ** (2 * (T - s)) * np.outer(f, f) for s, f, _ in obs)
    b = sum(g ** (T - s) * r * f for s, f, r in obs)
    np.testing.assert_allclose(t.V, V, atol=1e-10)
    np.testing.assert_allclose(t.Vt, Vt, atol=1e-10)
    np.testing.assert_allclose(t.b, b, atol=1e-10)


def test_dlinucb_prefers_arm_with_higher_reward():
    t = DLinUCBTeacher(seed=0, features="disjoint", gamma=0.99, alpha=0.1)
    x = np.full(9, 0.3)
    for _ in range(600):
        a = t.choose(x)
        t.update(a, x, 0.5 if a == 7 else -0.2)
    picks = [t.choose(x) for _ in range(20)]
    assert picks.count(7) >= 18


def test_dlinucb_theoretical_beta_grows_then_saturates():
    t = DLinUCBTeacher(seed=0, gamma=0.99, alpha=None)
    b0 = t.beta()
    for _ in range(2000):
        t._decay()
    b1 = t.beta()
    for _ in range(2000):
        t._decay()
    assert b1 > b0 and math.isclose(t.beta(), b1, rel_tol=1e-3)


def test_onehot_features_dummy_code_the_grid_position():
    x = np.full(9, 0.5)
    assert onehot_features(x, 0)[4:].tolist() == [0, 0, 0, 0]  # 7x7 short: reference
    assert onehot_features(x, 4)[4:].tolist() == [1, 0, 1, 0]  # 11x11 medium
    assert onehot_features(x, 8)[4:].tolist() == [0, 1, 0, 1]  # 15x15 long
    np.testing.assert_array_equal(onehot_features(x, 5)[:4], shared_features(x, 5)[:4])


def _train_on_medium_rewards(features):
    # Medium-path arms pay, the rest don't, and the context is flat.
    t = DLinUCBTeacher(seed=0, features=features, gamma=0.99, alpha=0.1)
    x = np.full(9, 0.3)
    for _ in range(600):
        a = t.choose(x)
        t.update(a, x, 0.5 if a in (1, 4, 7) else -0.2)
    return t, x


def test_shared_features_never_rank_an_exact_midpoint_first():
    # On 11x11 and 15x15 a flat context makes every non-position feature equal, so the
    # medium arm's phi is the midpoint of short's and long's. The UCB index is convex in
    # phi, so the medium arm can't beat both ends, whatever was learned.
    t, x = _train_on_medium_rewards("shared")
    for short, medium, long_ in ((3, 4, 5), (6, 7, 8)):
        np.testing.assert_allclose(
            shared_features(x, medium), (shared_features(x, short) + shared_features(x, long_)) / 2)
        ucb = t.scores(x)
        assert ucb[medium] <= max(ucb[short], ucb[long_]) + 1e-12


def test_onehot_features_learn_to_prefer_medium_arms():
    t, x = _train_on_medium_rewards("onehot")
    ucb = t.scores(x)
    for short, medium, long_ in ((0, 1, 2), (3, 4, 5), (6, 7, 8)):
        assert ucb[medium] > max(ucb[short], ucb[long_])

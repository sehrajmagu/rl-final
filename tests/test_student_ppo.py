import math

import numpy as np
import pytest
import torch

import student.evaluate as evaluate_mod
from common.constants import EVAL_MAZES_PER_ARM, EVAL_SEED_OFFSET, N_ARMS
from common.interfaces import UPDATE_KEYS, Student
from student.env import MazeEnv
from student.ppo_student import PPOConfig, PPOStudent

SMALL = PPOConfig(num_steps=32)  # 256 steps per update, for tests that don't need full batches

DEBUG_KEYS = {
    "update", "arm", "lr", "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac",
    "explained_variance", "grad_norm", "mean_return", "mean_ep_len", "n_finished_all",
    "frac_timeout", "adv_mean", "adv_std", "value_mean", "sps",
}


def _same(a: dict, b: dict, skip=("sps",)) -> bool:
    return all(
        a[k] == b[k] or (isinstance(a[k], float) and math.isnan(a[k]) and math.isnan(b[k]))
        for k in a if k not in skip
    )


@pytest.fixture(scope="module")
def untrained():
    """An untrained student and one evaluation of it, shared by the eval tests."""
    s = PPOStudent(seed=0)
    return s, s.evaluate()


# 1. protocol

def test_satisfies_student_protocol():
    assert isinstance(PPOStudent(seed=0), Student)


# 2. one update

def test_one_update_contract():
    s = PPOStudent(seed=0)
    out = s.train_one_update(0)
    assert set(out) == set(UPDATE_KEYS)
    assert out["env_steps"] == 1024
    for k, v in out.items():
        assert type(v) in (int, float), (k, type(v))
    assert type(out["env_steps"]) is int and type(out["n_finished"]) is int
    assert math.isnan(out["batch_success"]) == (out["n_finished"] == 0)
    assert DEBUG_KEYS <= set(s.debug[-1]) and len(s.debug) == 1
    assert s.debug[-1]["lr"] == pytest.approx(2.5e-4)


def test_lr_anneal_is_clamped_at_zero():
    s = PPOStudent(seed=0, config=SMALL)
    s.update = 10 * s.config.anneal_updates  # far past the 2M-step horizon
    s.train_one_update(0)
    assert s.debug[-1]["lr"] == 0.0


# 3. start-arm accounting

def _check_accounting(s, arm, out):
    eps = s.last_episodes
    own = [e for e in eps if e["arm"] == arm]
    assert out["n_finished"] == len(own)
    assert s.debug[-1]["n_finished_other"] == len(eps) - len(own)
    if own:
        assert out["batch_success"] == pytest.approx(np.mean([e["success"] for e in own]))
    else:
        assert math.isnan(out["batch_success"])


def test_long_episodes_from_old_arm_are_not_counted():
    s = PPOStudent(seed=0)
    for _ in range(2):
        s.train_one_update(8)  # 15x15 long: episodes of up to 900 steps keep running
    out = s.train_one_update(0)
    _check_accounting(s, 0, out)
    # Every env was still busy with an arm-8 episode, so no arm-0 episode could start and finish.
    assert out["n_finished"] == 0 and math.isnan(out["batch_success"])


def test_mixed_arms_in_one_update_are_split_by_start_arm():
    s = PPOStudent(seed=0)
    for _ in range(2):
        s.train_one_update(2)  # 7x7 long: episodes end within 196 steps
    out = s.train_one_update(0)
    _check_accounting(s, 0, out)
    arms = {e["arm"] for e in s.last_episodes}
    assert arms == {0, 2}  # both kinds finished in this update, only arm 0 counted
    assert out["n_finished"] > 0 and s.debug[-1]["n_finished_other"] > 0


# 4. determinism

def test_same_seed_same_results_different_seed_differs():
    a, b, c = (PPOStudent(seed=sd, config=SMALL) for sd in (0, 0, 1))
    for arm in (0, 4, 8):
        oa, ob, oc = a.train_one_update(arm), b.train_one_update(arm), c.train_one_update(arm)
        assert _same(oa, ob) and _same(a.debug[-1], b.debug[-1])
    for pa, pb in zip(a.agent.parameters(), b.agent.parameters()):
        assert torch.equal(pa, pb)
    assert not _same(a.debug[-1], c.debug[-1])


# 5. + 7. evaluation

def test_evaluate_output(untrained):
    _, result = untrained
    assert result.shape == (N_ARMS,) and result.dtype == np.float64
    assert ((result >= 0) & (result <= 1)).all()
    np.testing.assert_allclose(result * 20, np.round(result * 20))  # multiples of 0.05


def test_evaluate_uses_only_held_out_seeds(monkeypatch):
    seen = []

    class RecordingEnv(MazeEnv):
        def reset(self, *, seed=None, options=None):
            seen.append((self.arm, options["maze_seed"]))
            return super().reset(seed=seed, options=options)

    class FixedPolicy:  # cheap stand-in: always "down", so most episodes time out quickly enough
        def act(self, obs, generator):
            return np.full(len(obs), 1)

    monkeypatch.setattr(evaluate_mod, "MazeEnv", RecordingEnv)
    evaluate_mod.evaluate(FixedPolicy(), n_mazes=3)
    assert sorted(seen) == [(arm, EVAL_SEED_OFFSET + j) for arm in range(N_ARMS) for j in range(3)]
    assert evaluate_mod.eval_maze_seeds() == list(range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + EVAL_MAZES_PER_ARM))


def test_evaluate_is_repeatable(untrained):
    s, first = untrained
    np.testing.assert_array_equal(s.evaluate(), first)


# 6. evaluation has no side effects on training

def test_evaluate_does_not_disturb_training():
    a, b = PPOStudent(seed=3, config=SMALL), PPOStudent(seed=3, config=SMALL)
    a.train_one_update(1)
    b.train_one_update(1)
    evaluate_mod.evaluate(a, n_mazes=2)
    out_a, out_b = a.train_one_update(1), b.train_one_update(1)
    assert _same(out_a, out_b) and _same(a.debug[-1], b.debug[-1])


# 8. learns something (arm 0: a random policy already succeeds ~98%, so check return)

# ~22 s on MPS. Skip with `pytest -m "not slow"`. pytest only accepts marker registrations from
# config or conftest.py (shared files), so "slow" is unregistered until it's added on main.
@pytest.mark.slow
def test_learns_on_arm_0():
    s = PPOStudent(seed=0)
    for _ in range(40):
        s.train_one_update(0)
    returns = [d["mean_return"] for d in s.debug]
    assert np.mean(returns[-10:]) > np.mean(returns[:10])

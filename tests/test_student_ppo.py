import math
from pathlib import Path

import numpy as np
import pytest
import torch

import student.evaluate as evaluate_mod
from common.constants import AGENT_CH, EVAL_MAZES_PER_ARM, EVAL_SEED_OFFSET, GOAL_CH, N_ARMS, WALL_CH
from common.interfaces import UPDATE_KEYS, Student
from student.env import MazeEnv
from student.maze import bfs_distances
from student.ppo_student import EGO_SIZE, PPOConfig, PPOStudent, egocentric_view

SMALL = PPOConfig(num_steps=32)  # 256 steps per update, for tests that don't need full batches
SWITCHES_OFF = dict(reset_each_update=False, shaping_coef=0.0, egocentric=False)  # before spec §12's fixes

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


# 3. start-arm accounting (with reset_each_update off, where episodes span updates)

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
    s = PPOStudent(seed=0, config=PPOConfig(**SWITCHES_OFF))
    for _ in range(2):
        s.train_one_update(8)  # 15x15 long: episodes of up to 900 steps keep running
    out = s.train_one_update(0)
    _check_accounting(s, 0, out)
    # Every env was still busy with an arm-8 episode, so no arm-0 episode could start and finish.
    assert out["n_finished"] == 0 and math.isnan(out["batch_success"])


def test_mixed_arms_in_one_update_are_split_by_start_arm():
    s = PPOStudent(seed=0, config=PPOConfig(**SWITCHES_OFF))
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


# 9. big-maze fixes from docs/struggles.md (2026-12-13): on by default, as in spec §12

# Recorded from commit a93d6b3 (before the switches existed): PPOStudent(seed=3, num_steps=32, CPU),
# updates on arms 0, 1, 0. (batch_success, n_finished, approx_kl, value_loss) per update.
REFERENCE_A93D6B3 = [
    (1.0, 7, 3.875582478940487e-05, 0.09515160322189331),
    (float("nan"), 0, 7.205945439636707e-05, 0.018608085112646222),
    (1.0, 3, 0.002091355388984084, 0.016976274782791734),
]
REFERENCE_PARAM_SUM = -993.5796680556615


def test_switch_defaults_match_spec():
    cfg = PPOConfig()
    assert cfg.reset_each_update is True and cfg.shaping_coef == 0.01 and cfg.egocentric is True
    spec = (Path(__file__).resolve().parents[1] / "docs" / "shared-spec.md").read_text(encoding="utf-8")
    section_12 = spec.split("\n## 12.")[1].split("\n## 13.")[0]
    for name in SWITCHES_OFF:
        assert f"`{name}={getattr(cfg, name)}`" in section_12


def test_switches_off_match_previous_results():
    s = PPOStudent(seed=3, config=PPOConfig(num_steps=32, **SWITCHES_OFF), device="cpu")
    for arm, (bs, n, kl, vl) in zip((0, 1, 0), REFERENCE_A93D6B3):
        out = s.train_one_update(arm)
        assert out["n_finished"] == n
        assert (math.isnan(bs) and math.isnan(out["batch_success"])) or out["batch_success"] == bs
        assert out["approx_kl"] == pytest.approx(kl, rel=1e-5)
        assert out["value_loss"] == pytest.approx(vl, rel=1e-5)
    assert sum(p.double().sum().item() for p in s.agent.parameters()) == pytest.approx(REFERENCE_PARAM_SUM, rel=1e-9)


RESET = PPOConfig(num_steps=32, **{**SWITCHES_OFF, "reset_each_update": True})


def _check_cut_rule(s, arm, out):
    eps = s.last_episodes
    assert all(e["arm"] == arm for e in eps)  # every episode in the update started on `arm`
    assert out["n_finished"] == len(eps) >= s.config.num_envs
    finished_envs = {e["env"] for e in eps if not e["cut"]}
    cut_envs = [e["env"] for e in eps if e["cut"]]
    # A cut failure exactly for each env that finished nothing; at most one per env.
    assert sorted(cut_envs) == sorted(set(range(s.config.num_envs)) - finished_envs)
    assert all(not e["success"] for e in eps if e["cut"])
    assert s.debug[-1]["n_cut"] == len(cut_envs)
    assert out["batch_success"] == pytest.approx(np.mean([e["success"] for e in eps]))


def test_reset_each_update_plays_only_the_chosen_arm():
    s = PPOStudent(seed=0, config=RESET)
    out = s.train_one_update(8)  # 900-step episodes: all 8 envs are cut, all count as failures
    _check_cut_rule(s, 8, out)
    assert out["n_finished"] == 8 and out["batch_success"] == 0.0 and s.debug[-1]["n_cut"] == 8
    out = s.train_one_update(0)  # without the reset, all 8 envs would still be on arm 8
    _check_cut_rule(s, 0, out)
    assert s.debug[-1]["n_finished_all"] > 0  # some arm-0 episodes really finish in 32 steps


def test_reset_each_update_bootstraps_from_the_cut_episode():
    s = PPOStudent(seed=0, config=RESET)
    seen = {}
    gae = s._gae

    def spy():
        seen["next_obs"] = s.next_obs.clone()
        seen["env_obs"] = np.stack([env._obs for env in s.envs])
        seen["episode"] = [(env._info["arm"], env._info["maze_seed"]) for env in s.envs]
        return gae()

    s._gae = spy
    s.train_one_update(8)
    # GAE's bootstrap state is the running (about to be cut) arm-8 episode's last observation...
    assert all(arm == 8 for arm, _ in seen["episode"])
    np.testing.assert_array_equal(seen["next_obs"].cpu().numpy(), seen["env_obs"])
    assert not s.next_done.any()
    cut_episodes = seen["episode"]
    s.train_one_update(0)
    # ...and the reset happens only at the start of the next rollout.
    assert all(arm == 0 for arm, _ in seen["episode"])
    assert seen["episode"] != cut_episodes


def test_reset_each_update_is_deterministic():
    a, b = PPOStudent(seed=1, config=RESET), PPOStudent(seed=1, config=RESET)
    for arm in (8, 0, 3):
        assert _same(a.train_one_update(arm), b.train_one_update(arm)) and _same(a.debug[-1], b.debug[-1])


def _walk(env, actions):
    """Step `env` through `actions` (stops at the end); returns the list of (reward, info)."""
    out = []
    for a in actions:
        _, reward, terminated, truncated, info = env.step(a)
        out.append((reward, info))
        if terminated or truncated:
            break
    return out


MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}


def _optimal_actions(env):
    grid, pos, goal = env._grid, env._agent, env._goal
    to_goal = bfs_distances(grid, goal)
    actions = []
    while pos != goal:
        for a, (dr, dc) in MOVES.items():
            nxt = (pos[0] + dr, pos[1] + dc)
            if not grid[nxt] and to_goal[nxt] == to_goal[pos] - 1:
                actions.append(a)
                pos = nxt
                break
    return actions


@pytest.mark.parametrize("arm", [2, 5, 8])
def test_shaping_positive_along_optimal_path_and_telescopes(arm):
    coef, gamma = 0.01, 0.99
    env = MazeEnv(arm=arm, shaping_coef=coef, shaping_gamma=gamma)
    env.reset(seed=7)
    d0 = env._info["optimal_len"]
    steps = _walk(env, _optimal_actions(env))
    assert len(steps) == d0 and steps[-1][1]["success"]
    shaping = [info["shaping"] for _, info in steps]
    assert all(f > 0 for f in shaping)
    # Unshaped reward is unchanged: 0 until the goal, then the §6 goal reward.
    raw = [r - info["shaping"] for r, info in steps]
    assert raw[:-1] == pytest.approx([0.0] * (d0 - 1)) and raw[-1] == pytest.approx(1 - 0.9 * d0 / env._t_max)
    # sum_t gamma^t F_t = gamma^T Phi(s_T) - Phi(s_0) = 0 - (-coef * d0) at the goal.
    assert sum(gamma ** t * f for t, f in enumerate(shaping)) == pytest.approx(coef * d0, rel=1e-9)


def test_shaping_negative_away_from_goal_and_telescopes_on_a_random_walk():
    coef, gamma = 0.01, 0.99
    env = MazeEnv(arm=4, shaping_coef=coef, shaping_gamma=gamma)
    env.reset(seed=3)
    to_goal = bfs_distances(env._grid, env._goal)
    # One step towards the goal, then back: the step back (away from the goal) is negative.
    toward = _optimal_actions(env)[0]
    back = {0: 1, 1: 0, 2: 3, 3: 2}[toward]
    start = env._agent
    (_, info_toward), (_, info_back) = _walk(env, [toward, back])
    assert env._agent == start and to_goal[start] > 1
    assert info_toward["shaping"] > 0 and info_back["shaping"] < 0
    # Telescoping over a whole random episode (with wall bumps, ending at the goal or T_max).
    env.reset(seed=11)  # a new maze: recompute the distances
    to_goal = bfs_distances(env._grid, env._goal)
    phi0 = -coef * to_goal[env._agent]
    rng = np.random.default_rng(0)
    steps = _walk(env, rng.integers(0, 4, size=10_000))
    phi_end = 0.0 if steps[-1][1]["success"] else -coef * to_goal[env._agent]
    total = sum(gamma ** t * info["shaping"] for t, (_, info) in enumerate(steps))
    assert total == pytest.approx(gamma ** len(steps) * phi_end - phi0, abs=1e-9)


def test_no_shaping_info_by_default():
    env = MazeEnv(arm=0)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(1)
    assert "shaping" not in info


def test_shaped_training_logs_raw_return_and_evaluation_is_unshaped():
    shaped = PPOStudent(seed=2, config=PPOConfig(num_steps=64, **{**SWITCHES_OFF, "shaping_coef": 0.01}))
    assert all(env.shaping_coef == 0.01 for env in shaped.envs)
    shaped.train_one_update(0)
    d = shaped.debug[-1]
    assert d["n_finished_all"] > 0
    eps = [e for e in shaped.last_episodes if not e["cut"]]
    for e in eps:  # raw return is the §6 goal reward or 0
        assert e["return"] == 0.0 or 0.1 <= e["return"] <= 1.0
    assert d["mean_shaped_return"] != d["mean_return"]
    # Same weights, with and without shaping: identical evaluation (it builds unshaped envs).
    plain = PPOStudent(seed=2, config=PPOConfig(num_steps=32, **SWITCHES_OFF))
    plain.agent.load_state_dict(shaped.agent.state_dict())
    np.testing.assert_array_equal(evaluate_mod.evaluate(shaped, n_mazes=2), evaluate_mod.evaluate(plain, n_mazes=2))


@pytest.mark.parametrize("arm", [0, 4, 8])
def test_egocentric_view(arm):
    env = MazeEnv(arm=arm)
    obs, _ = env.reset(seed=5)
    rng = np.random.default_rng(arm)
    for a in rng.integers(0, 4, size=15):  # move off the start
        obs, *_ = env.step(a)
    ego = egocentric_view(obs[None])[0]
    c = EGO_SIZE // 2
    assert ego.shape == (3, 29, 29) and ego.dtype == np.float32
    assert ego[AGENT_CH, c, c] == 1.0 and ego[AGENT_CH].sum() == 1.0
    ar, ac = env._agent
    gr, gc = env._goal
    assert ego[GOAL_CH, c + gr - ar, c + gc - ac] == 1.0 and ego[GOAL_CH].sum() == 1.0
    # The 15x15 grid lands at the right offset; everything else is wall.
    inside = np.zeros((29, 29), dtype=bool)
    inside[c - ar:c - ar + 15, c - ac:c - ac + 15] = True
    np.testing.assert_array_equal(ego[:, inside].reshape(3, 15, 15), obs)
    assert (ego[WALL_CH][~inside] == 1.0).all() and (ego[1:, ~inside] == 0.0).all()


def test_egocentric_student_trains_and_evaluates():
    s = PPOStudent(seed=0, config=PPOConfig(num_steps=32, egocentric=True))
    assert s.obs.shape[2:] == (3, 29, 29)
    out = s.train_one_update(1)
    assert set(out) == set(UPDATE_KEYS)
    result = evaluate_mod.evaluate(s, n_mazes=2)
    assert result.shape == (N_ARMS,)

import csv
import math
import typing

import numpy as np
import pytest

from common import constants as C
from common.context import ContextTracker
from common.interfaces import UPDATE_KEYS, Student, Teacher
from common.logging import COLUMNS, RunLogger, results_path
from student.env import MazeEnv, goal_reward
from teacher.fake_student import FakeStudent
from teacher.registry import TEACHERS, make_teacher
from teacher.uniform import UniformTeacher


# --- constants and arm mapping (spec §2, §4-6, §11) ---

def test_constants_match_spec():
    assert C.SIZES == (7, 11, 15)
    assert C.N_ARMS == 9
    assert C.OBS_SHAPE == (3, 15, 15)
    assert C.N_ACTIONS == 4
    assert C.EMA_ALPHA == 0.1
    assert C.EVAL_EVERY == 100
    assert C.EVAL_MAZES_PER_ARM == 20
    assert C.EVAL_SEED_OFFSET == 1_000_000
    assert C.STEPS_PER_UPDATE == 1024
    assert [C.t_max(n) for n in C.SIZES] == [196, 484, 900]


def test_arm_mapping():
    assert C.arm_to_size_path(0) == (0, 0)  # 7x7 short, easiest
    assert C.arm_to_size_path(5) == (1, 2)  # 11x11 long
    assert C.arm_to_size_path(8) == (2, 2)  # 15x15 long, hardest
    for arm in range(C.N_ARMS):
        assert C.size_path_to_arm(*C.arm_to_size_path(arm)) == arm
    assert C.HARD_ARMS == tuple(C.size_path_to_arm(2, p) for p in range(3))


@pytest.mark.parametrize("arm", [-1, 9])
def test_arm_mapping_rejects_bad_arms(arm):
    with pytest.raises(ValueError):
        C.arm_to_size_path(arm)
    with pytest.raises(ValueError):
        C.size_path_to_arm(3, 0)


# --- context and learning progress (spec §8, §9) ---

def test_context_starts_at_zero_and_vector_is_a_copy():
    ctx = ContextTracker()
    v = ctx.vector()
    assert v.shape == (9,) and not v.any()
    v[0] = 1.0
    assert ctx.vector()[0] == 0.0


def test_context_ema_and_progress():
    ctx = ContextTracker()
    assert ctx.learning_progress(2, 0.5) == pytest.approx(0.5)
    ctx.update(2, 0.5)
    assert ctx.vector()[2] == pytest.approx(0.05)
    assert ctx.learning_progress(2, 0.0) == pytest.approx(-0.05)
    ctx.update(2, 1.0)
    assert ctx.vector()[2] == pytest.approx(0.9 * 0.05 + 0.1)
    assert ctx.vector()[[0, 1, 3, 4, 5, 6, 7, 8]].sum() == 0.0


def test_context_ignores_nan_and_overwrites_from_eval():
    ctx = ContextTracker()
    ctx.update(0, float("nan"))
    assert ctx.vector()[0] == 0.0
    ctx.overwrite_from_eval(np.linspace(0, 1, 9))
    np.testing.assert_allclose(ctx.vector(), np.linspace(0, 1, 9))
    with pytest.raises(ValueError):
        ctx.overwrite_from_eval(np.zeros(8))


def test_eval_changes_context_but_not_learning_progress():
    ctx = ContextTracker()
    rng = np.random.default_rng(0)
    for _ in range(30):  # before any evaluation, the two EMAs are the same
        arm, bs = int(rng.integers(9)), float(rng.random())
        assert ctx.learning_progress(arm, bs) == pytest.approx(bs - ctx.vector()[arm])
        ctx.update(arm, bs)
    np.testing.assert_array_equal(ctx.vector(), ctx.train_ema)

    before = [ctx.learning_progress(a, 0.5) for a in range(9)]
    ctx.overwrite_from_eval(np.linspace(0, 1, 9))
    np.testing.assert_allclose(ctx.vector(), np.linspace(0, 1, 9))  # the context changes...
    assert [ctx.learning_progress(a, 0.5) for a in range(9)] == before  # ...the reward baseline doesn't

    ctx.update(3, 1.0)  # afterwards both EMAs keep stepping, from their own values
    assert ctx.vector()[3] == pytest.approx(0.9 * 0.375 + 0.1)
    assert ctx.learning_progress(3, 0.5) == pytest.approx(0.5 - (0.9 * (0.5 - before[3]) + 0.1))
    lp = ctx.learning_progress(3, 0.5)
    ctx.update(3, float("nan"))  # NaN changes neither
    assert ctx.vector()[3] == pytest.approx(0.9 * 0.375 + 0.1)
    assert ctx.learning_progress(3, 0.5) == lp


# --- logger (spec §13) ---

def test_logger_columns_match_spec():
    assert COLUMNS == (
        ["update", "env_steps", "arm", "teacher_reward"]
        + [f"ctx_{i}" for i in range(9)]
        + ["batch_success", "n_finished"]
        + [f"eval_success_{i}" for i in range(9)]
        + ["approx_kl", "clipfrac", "entropy", "explained_variance", "value_loss"]
    )


def test_results_path():
    assert str(results_path("results", "exp3", 1)) == "results/exp3_seed1.csv"
    assert str(results_path("results", "exp3", 1, "success")) == "results/exp3-success_seed1.csv"


def test_logger_writes_empty_cells_for_missing_values(tmp_path):
    path = tmp_path / "x_seed0.csv"
    with RunLogger(path) as log:
        log.log(update=1, env_steps=1024, arm=3, teacher_reward=float("nan"), context=np.zeros(9),
                batch_success=float("nan"), n_finished=0)
        log.log(update=2, env_steps=2048, arm=4, teacher_reward=0.25, context=np.zeros(9),
                batch_success=0.25, n_finished=4, eval_success=np.full(9, 0.5),
                diagnostics={"approx_kl": 0.01})
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0]) == COLUMNS
    assert rows[0]["batch_success"] == "" and rows[0]["eval_success_0"] == ""
    assert rows[1]["eval_success_8"] == "0.5" and rows[1]["approx_kl"] == "0.01"
    assert rows[1]["clipfrac"] == ""


# --- teachers and students (spec §10) ---

def test_registry_names_match_run_cli():
    import run
    cli_names = typing.get_args(typing.get_type_hints(run.Args)["teacher"])
    assert set(cli_names) == set(TEACHERS)
    with pytest.raises(ValueError):
        make_teacher("nope", seed=0)


@pytest.mark.parametrize("name", sorted(TEACHERS))
def test_every_teacher_constructs(name):
    assert isinstance(make_teacher(name, seed=0), Teacher)


def test_uniform_teacher_is_seeded_and_in_range():
    picks = [UniformTeacher(seed=0).choose(np.zeros(9)) for _ in range(3)]
    assert len(set(picks)) == 1
    t = UniformTeacher(seed=1)
    arms = [t.choose(np.zeros(9)) for _ in range(500)]
    assert set(arms) == set(range(9))
    t.update(0, np.zeros(9), 0.5)


def test_fake_student_contract():
    s = FakeStudent(seed=0)
    assert isinstance(s, Student)
    out = s.train_one_update(0)
    assert set(out) == set(UPDATE_KEYS)
    assert out["env_steps"] == C.STEPS_PER_UPDATE
    assert math.isnan(out["batch_success"]) == (out["n_finished"] == 0)
    assert s.evaluate().shape == (9,)


def test_fake_student_is_deterministic_and_has_prerequisites():
    def trace(seed):
        s = FakeStudent(seed=seed)
        return [s.train_one_update(a % 3)["batch_success"] for a in range(300)], s
    a, s = trace(0)
    b, _ = trace(0)
    np.testing.assert_array_equal(a, b)
    # Short 7x7 is learned; never-trained 15x15 long barely moves.
    assert s.skill[0] > 0.8 and s.skill[8] < 0.05
    # Training a long arm before its prerequisites barely helps.
    fresh = FakeStudent(seed=0)
    for _ in range(100):
        fresh.train_one_update(2)
    assert fresh.skill[2] < 0.1


def test_maze_env_spaces_and_reward():
    env = MazeEnv(arm=0)
    assert env.observation_space.shape == C.OBS_SHAPE
    assert env.action_space.n == 4
    assert goal_reward(0, 7) == 1.0
    assert goal_reward(196, 7) == pytest.approx(0.1)

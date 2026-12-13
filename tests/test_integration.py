"""run.py end to end with UniformTeacher + FakeStudent."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run
from common.logging import COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, updates, **kw):
    args = run.Args(teacher="uniform", student="fake", seed=0,
                    total_steps=updates * 1024, results_dir=tmp_path, **kw)
    return pd.read_csv(run.main(args))


def test_run_writes_valid_csv(tmp_path):
    df = _run(tmp_path, 150)
    assert list(df.columns) == COLUMNS
    assert df["update"].tolist() == list(range(1, 151))
    assert df["env_steps"].tolist() == [1024 * u for u in range(1, 151)]
    assert df["arm"].between(0, 8).all()

    # §11: eval on multiples of 100 and on the final update only.
    eval_rows = df.loc[df["eval_success_0"].notna(), "update"].tolist()
    assert eval_rows == [100, 150]

    # ctx columns hold the context the teacher saw; it starts at 0.
    ctx = df[[f"ctx_{i}" for i in range(9)]].to_numpy()
    assert (ctx[0] == 0).all() and ((ctx >= 0) & (ctx <= 1)).all()

    # NaN batch_success <=> no finished episodes <=> no teacher reward.
    nan_bs = df["batch_success"].isna()
    assert (nan_bs == (df["n_finished"] == 0)).all()
    assert (nan_bs == df["teacher_reward"].isna()).all()


def test_ctx_follows_ema_and_eval_overwrite(tmp_path):
    df = _run(tmp_path, 120)
    ctx = df[[f"ctx_{i}" for i in range(9)]].to_numpy()
    evals = df[[f"eval_success_{i}" for i in range(9)]].to_numpy()
    # §9: the reward baseline is a training-only EMA that evaluations don't overwrite, so it is
    # rebuilt here from batch_success; it equals the ctx columns only until the first evaluation.
    train_ema = np.zeros(9)
    for i in range(len(df) - 1):
        expected = ctx[i].copy()
        arm, bs = df["arm"][i], df["batch_success"][i]
        if not np.isnan(bs):
            assert np.isclose(df["teacher_reward"][i], bs - train_ema[arm])
            if df["update"][i] <= 100:
                assert np.isclose(train_ema[arm], ctx[i][arm])
            train_ema[arm] = 0.9 * train_ema[arm] + 0.1 * bs
            expected[arm] = 0.9 * expected[arm] + 0.1 * bs
        if not np.isnan(evals[i]).any():
            expected = evals[i]
        np.testing.assert_allclose(ctx[i + 1], expected)


def test_success_ablation_writes_separate_file(tmp_path):
    df = _run(tmp_path, 5, teacher_reward="success")
    assert (tmp_path / "uniform-success_seed0.csv").exists()
    ok = df["batch_success"].notna()
    np.testing.assert_allclose(df.loc[ok, "teacher_reward"], df.loc[ok, "batch_success"])


def test_cli(tmp_path):
    cmd = [sys.executable, "run.py", "--teacher", "uniform", "--student", "fake",
           "--seed", "0", "--total-steps", "20000", "--results-dir", str(tmp_path)]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    df = pd.read_csv(tmp_path / "uniform_seed0.csv")
    assert len(df) == 20  # ceil(20000 / 1024)

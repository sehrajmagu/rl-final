"""Connects a student, a teacher, the context and the logger (spec §7-9, §11-13).

    python run.py --teacher uniform --student fake --seed 0 --total-steps 20000
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro

from common.constants import EVAL_EVERY, HARD_ARMS, N_ARMS, TOTAL_STEPS
from common.context import ContextTracker
from common.interfaces import UPDATE_KEYS, PPO_DIAGNOSTICS, Student
from common.logging import RunLogger, results_path
from teacher.registry import make_teacher


@dataclass
class Args:
    teacher: Literal["uniform", "exp3", "dlinucb"]
    """Which bandit chooses the arm each update."""
    seed: int = 0
    """Seeds numpy, torch, random, the teacher and the student."""
    student: Literal["ppo", "fake"] = "ppo"
    """'fake' is the cheap simulator in teacher/fake_student.py."""
    total_steps: int = TOTAL_STEPS
    """Training budget in environment steps (evaluation steps not counted)."""
    teacher_reward: Literal["progress", "success"] = "progress"
    """Spec §9: learning progress, or raw batch success for the ablation."""
    results_dir: Path | None = None
    """Defaults to results/ for the PPO student and results/fake/ for the fake one."""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_student(name: str, seed: int) -> Student:
    if name == "ppo":
        from student.ppo_student import PPOStudent
        return PPOStudent(seed=seed)
    if name == "fake":
        from teacher.fake_student import FakeStudent
        return FakeStudent(seed=seed)
    raise ValueError(f"unknown student {name!r}")


def compute_teacher_reward(mode: str, ctx: ContextTracker, arm: int, batch_success: float) -> float:
    if mode == "progress":
        return ctx.learning_progress(arm, batch_success)  # §9, uses ema_before
    return float(batch_success)


def main(args: Args) -> Path:
    seed_everything(args.seed)
    teacher = make_teacher(args.teacher, seed=args.seed)
    student = make_student(args.student, seed=args.seed)
    ctx = ContextTracker()

    results_dir = args.results_dir or Path("results" if args.student == "ppo" else "results/fake")
    tag = "success" if args.teacher_reward == "success" else None
    path = results_path(results_dir, args.teacher, args.seed, tag)

    env_steps, update = 0, 0
    with RunLogger(path) as logger:
        while env_steps < args.total_steps:
            update += 1
            ctx_before = ctx.vector()
            arm = int(teacher.choose(ctx_before.copy()))
            if not 0 <= arm < N_ARMS:
                raise ValueError(f"teacher chose invalid arm {arm}")

            out = student.train_one_update(arm)
            missing = set(UPDATE_KEYS) - out.keys()
            if missing:
                raise KeyError(f"train_one_update result is missing {sorted(missing)}")
            env_steps += int(out["env_steps"])
            batch_success = float(out["batch_success"])

            # No finished episodes on this arm: no reward, no EMA step (spec §7-9).
            reward = float("nan")
            if not math.isnan(batch_success):
                reward = compute_teacher_reward(args.teacher_reward, ctx, arm, batch_success)
                teacher.update(arm, ctx_before.copy(), reward)
                ctx.update(arm, batch_success)

            # §11: every EVAL_EVERY updates, plus the final update.
            eval_success = None
            if update % EVAL_EVERY == 0 or env_steps >= args.total_steps:
                eval_success = np.asarray(student.evaluate(), dtype=np.float64)
                ctx.overwrite_from_eval(eval_success)
                hard = eval_success[list(HARD_ARMS)].mean()
                print(f"update {update:5d}  steps {env_steps:9d}  15x15 success {hard:.3f}  "
                      f"per-arm {np.round(eval_success, 2).tolist()}")

            logger.log(
                update=update,
                env_steps=env_steps,
                arm=arm,
                teacher_reward=reward,
                context=ctx_before,
                batch_success=batch_success,
                n_finished=int(out["n_finished"]),
                eval_success=eval_success,
                diagnostics={k: out[k] for k in PPO_DIAGNOSTICS},
            )

    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main(tyro.cli(Args))

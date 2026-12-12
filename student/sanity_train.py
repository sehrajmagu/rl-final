"""Train a PPOStudent without a teacher, to check and document PPO on its own. Person A.

    python -m student.sanity_train --arms 0 --total-steps 200000 --name overfit_arm0
    python -m student.sanity_train --arms 0 1 2 3 4 5 6 7 8 --total-steps 2000000 --name uniform_all
    python -m student.sanity_train --arms 8 --total-steps 2000000 --name scratch_arm8

Each update picks one of --arms uniformly at random (seeded). Writes
results/student_debug/{name}.csv: one row per update with PPOStudent.debug, env_steps, and
eval_success_0..8 on evaluation updates (every --eval-every updates and the last one).
"""

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from common.constants import EVAL_EVERY, N_ARMS
from student.ppo_student import PPOStudent

EVAL_COLUMNS = [f"eval_success_{i}" for i in range(N_ARMS)]


@dataclass
class Args:
    arms: tuple[int, ...] = (0,)
    """Arms to train on; one is picked uniformly at random each update."""
    total_steps: int = 200_000
    name: str = "debug"
    """Output file name (without .csv)."""
    seed: int = 0
    eval_every: int = EVAL_EVERY
    device: str = "auto"
    out_dir: Path = Path("results/student_debug")


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return repr(x) if isinstance(x, float) else str(x)


def main(args: Args) -> Path:
    if not args.arms or not all(0 <= a < N_ARMS for a in args.arms):
        raise ValueError(f"--arms must be in [0, {N_ARMS}), got {args.arms}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    arm_rng = np.random.default_rng([args.seed, 999])  # separate from the student's RNGs
    student = PPOStudent(seed=args.seed, device=args.device)
    print(f"device {student.device}, arms {list(args.arms)}, {args.total_steps} steps -> {args.name}")

    path = args.out_dir / f"{args.name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    env_steps, writer = 0, None
    with open(path, "w", newline="") as f:
        while env_steps < args.total_steps:
            arm = int(arm_rng.choice(args.arms))
            out = student.train_one_update(arm)
            env_steps += out["env_steps"]
            row = {"env_steps": env_steps, **student.debug[-1]}
            u = row["update"]

            evals = None
            if u % args.eval_every == 0 or env_steps >= args.total_steps:
                evals = student.evaluate()
            row.update({c: (float(evals[i]) if evals is not None else None) for i, c in enumerate(EVAL_COLUMNS)})

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow({k: _fmt(v) for k, v in row.items()})
            f.flush()

            if u % 10 == 0:
                print(f"update {u:5d}  steps {env_steps:8d}  sps {row['sps']:6.0f}  arm {arm}  "
                      f"batch_success {row['batch_success']:.2f}  return {row['mean_return']:.3f}  "
                      f"ep_len {row['mean_ep_len']:6.1f}  entropy {row['entropy']:.3f}  "
                      f"kl {row['approx_kl']:.4f}  ev {row['explained_variance']:.3f}")
            if evals is not None:
                print(f"  eval @ update {u}: {np.round(evals, 2).tolist()}")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main(tyro.cli(Args))

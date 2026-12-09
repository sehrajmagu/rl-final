"""One CSV per run with one row per update (spec §13)."""

import csv
import math
from pathlib import Path

import numpy as np

from common.constants import N_ARMS
from common.interfaces import PPO_DIAGNOSTICS

CTX_COLUMNS = [f"ctx_{i}" for i in range(N_ARMS)]
EVAL_COLUMNS = [f"eval_success_{i}" for i in range(N_ARMS)]
COLUMNS = [
    "update",
    "env_steps",
    "arm",
    "teacher_reward",
    *CTX_COLUMNS,
    "batch_success",
    "n_finished",
    *EVAL_COLUMNS,
    *PPO_DIAGNOSTICS,
]


def results_path(results_dir: str | Path, teacher: str, seed: int, tag: str | None = None) -> Path:
    """results/{teacher}_seed{s}.csv, or results/{teacher}-{tag}_seed{s}.csv for ablations."""
    name = teacher if tag is None else f"{teacher}-{tag}"
    return Path(results_dir) / f"{name}_seed{seed}.csv"


def _fmt(value) -> str:
    """None and NaN become empty cells; numbers are written in full precision."""
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    return "" if math.isnan(value) else repr(value)


class RunLogger:
    """Writes the header on creation and flushes after every row, so partial runs are readable."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()

    def log(
        self,
        *,
        update: int,
        env_steps: int,
        arm: int,
        teacher_reward: float,
        context: np.ndarray,
        batch_success: float,
        n_finished: int,
        eval_success: np.ndarray | None = None,
        diagnostics: dict | None = None,
    ) -> None:
        """`context` is the vector the teacher saw at choose time. `eval_success` only on eval updates."""
        context = np.asarray(context)
        if context.shape != (N_ARMS,):
            raise ValueError(f"context must have shape ({N_ARMS},), got {context.shape}")
        evals = [None] * N_ARMS if eval_success is None else list(np.asarray(eval_success))
        if len(evals) != N_ARMS:
            raise ValueError(f"eval_success must have {N_ARMS} entries")
        diagnostics = diagnostics or {}
        row = [
            update,
            env_steps,
            arm,
            teacher_reward,
            *context,
            batch_success,
            n_finished,
            *evals,
            *(diagnostics.get(k) for k in PPO_DIAGNOSTICS),
        ]
        self._writer.writerow([_fmt(v) for v in row])
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

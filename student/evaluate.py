"""Held-out evaluation (spec §11). Person A."""

import numpy as np

from common.constants import EVAL_MAZES_PER_ARM


def evaluate(student, n_mazes: int = EVAL_MAZES_PER_ARM) -> np.ndarray:
    """Success rate on `n_mazes` fixed held-out mazes per arm. Returns shape (9,).

    Spec §11:
    - 20 fixed mazes per arm (180 in total), from seeds EVAL_SEED_OFFSET (1,000,000) and up,
      never used in training. The same seeds must be used in every run.
    - Actions are sampled from the policy, as in training (not greedy).
    - Episodes end at the goal or at T_max = 4N^2, exactly as in training.
    - Evaluation steps do not count towards the training budget.
    """
    raise NotImplementedError("Person A: run the policy on the held-out mazes")

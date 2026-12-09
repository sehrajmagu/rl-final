"""The two interfaces between the halves of the project (spec §10).

Neither side needs to know anything else about the other.
"""

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import numpy as np

PPO_DIAGNOSTICS = ("approx_kl", "clipfrac", "entropy", "explained_variance", "value_loss")
UPDATE_KEYS = ("env_steps", "batch_success", "n_finished", *PPO_DIAGNOSTICS)


class Teacher(ABC):
    """A bandit that picks one of the 9 arms once per PPO update."""

    @abstractmethod
    def choose(self, context: np.ndarray) -> int:
        """Return the arm (0..8) for the next update, given the 9-dim context (spec §8)."""

    @abstractmethod
    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        """Learn from the reward for `arm`.

        `context` is the same vector that was passed to `choose` for this update.
        `reward` is learning progress in [-1, 1] (spec §9), or raw batch success
        in [0, 1] when run.py uses `--teacher-reward success`. Only called when
        the update produced a batch_success (see Student.train_one_update).
        """


@runtime_checkable
class Student(Protocol):
    """Anything run.py can train: PPOStudent (student/) or FakeStudent (teacher/)."""

    def train_one_update(self, arm: int) -> dict:
        """Run one PPO rollout + update where every new episode uses `arm`.

        Episodes already in progress finish their current maze (spec §7).

        Returns a dict with exactly the keys in UPDATE_KEYS:
        - 'env_steps': int, environment steps taken in this update (1024 for PPO).
        - 'n_finished': int, episodes that finished during this update and were
          started on `arm`, whether they started in this update or an earlier one.
        - 'batch_success': float, fraction of those n_finished episodes that reached
          the goal (timeouts count as failures); NaN when n_finished == 0.
        - 'approx_kl', 'clipfrac', 'entropy', 'explained_variance', 'value_loss':
          floats, PPO diagnostics (NaN if not applicable).
        """
        ...

    def evaluate(self) -> np.ndarray:
        """Held-out success rate per arm, shape (9,), as in spec §11."""
        ...

"""PPO student (spec §5, §7, §12). Person A."""

from dataclasses import dataclass

import numpy as np

from common.constants import NUM_ENVS, NUM_STEPS


@dataclass
class PPOConfig:
    # Fixed by spec §12, identical for every teacher.
    num_envs: int = NUM_ENVS
    num_steps: int = NUM_STEPS
    learning_rate: float = 2.5e-4
    update_epochs: int = 4
    num_minibatches: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    # Not listed in the spec: CleanRL ppo.py defaults. Person A to confirm,
    # then record the final values in docs/shared-spec.md §12.
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    clip_vloss: bool = True
    anneal_lr: bool = True


class PPOStudent:
    """Implements common.interfaces.Student with CleanRL-style PPO and a small CNN.

    One network for every maze size (spec §5): input (3, 15, 15), 4 action logits + value.
    """

    def __init__(self, seed: int = 0, config: PPOConfig | None = None, device: str = "cpu"):
        self.seed = seed
        self.config = config or PPOConfig()
        self.device = device

    def train_one_update(self, arm: int) -> dict:
        """See common.interfaces.Student.train_one_update for the exact contract."""
        raise NotImplementedError("Person A: rollout of num_envs x num_steps, then PPO update")

    def evaluate(self) -> np.ndarray:
        """Held-out success per arm, shape (9,). Delegate to student.evaluate.evaluate."""
        raise NotImplementedError("Person A: return student.evaluate.evaluate(self)")

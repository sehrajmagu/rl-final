"""PPO student (spec §5, §7, §12). Person A.

CleanRL's ppo.py, restructured so that one call to `train_one_update(arm)` is one rollout
of num_envs x num_steps plus one PPO update. Everything that CleanRL keeps in local variables
between iterations (envs, next_obs, next_done, optimizer, iteration counter) lives on the object.
"""

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from common.constants import N_ACTIONS, NUM_ENVS, NUM_STEPS, OBS_SHAPE, STEPS_PER_UPDATE, TOTAL_STEPS
from student import evaluate as evaluate_mod
from student.env import MazeEnv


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
    # Not listed in spec §12: CleanRL ppo.py defaults. To be recorded in the spec.
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    clip_vloss: bool = True
    anneal_lr: bool = True
    # LR annealing horizon in updates: the spec's 2M-step budget (run.py doesn't pass total_steps).
    anneal_updates: int = TOTAL_STEPS // STEPS_PER_UPDATE  # 1953


def resolve_device(device: str = "auto") -> torch.device:
    """'auto' = Apple GPU (MPS) if available, else CPU. MPS is ~3x faster here (docs/struggles.md)."""
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(device)


def layer_init(layer: nn.Module, std: float = math.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """One CNN for every maze size; no pooling, because the agent's exact position matters."""

    def __init__(self):
        super().__init__()
        c, h, w = OBS_SHAPE
        self.trunk = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 3, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, padding=1)), nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * h * w, 256)), nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(256, N_ACTIONS), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.trunk(x))

    def get_action_and_value(self, x, action=None, generator: torch.Generator | None = None):
        hidden = self.trunk(x)
        dist = Categorical(logits=self.actor(hidden))
        if action is None:
            # torch.multinomial takes a generator, Categorical.sample() doesn't. Sampling always
            # happens on the CPU generator, so seeding behaves the same on any device.
            action = torch.multinomial(dist.probs.cpu(), 1, generator=generator).squeeze(1).to(x.device)
        return action, dist.log_prob(action), dist.entropy(), self.critic(hidden)


def step_envs(envs: list[MazeEnv], actions: np.ndarray):
    """Step every env. An env whose episode ends is reset straight away ("same-step" autoreset,
    as in old CleanRL), so the returned obs is the new episode's first observation and there are
    no fake reset transitions to mask (gymnasium 1.x's vector envs reset on the *next* step).

    Returns (next_obs, rewards, dones, finished), with finished = [(env_index, final_info, reward)].
    """
    obs, rewards, dones, finished = [], [], [], []
    for i, (env, action) in enumerate(zip(envs, actions)):
        o, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if done:
            finished.append((i, info, reward))
            o, _ = env.reset()
        obs.append(o)
        rewards.append(reward)
        dones.append(done)
    return np.stack(obs), np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=np.float32), finished


class PPOStudent:
    """Implements common.interfaces.Student with CleanRL-style PPO and a small CNN."""

    def __init__(self, seed: int = 0, config: PPOConfig | None = None, device: str = "auto"):
        self.seed = seed
        self.config = cfg = config or PPOConfig()
        self.device = resolve_device(device)
        # 4 threads beat 1 (462 -> 658 SPS on CPU) and speed up evaluation on MPS (docs/struggles.md).
        torch.set_num_threads(min(4, os.cpu_count() or 1))

        torch.manual_seed(seed)  # network init
        self.rng = np.random.default_rng(seed)  # minibatch shuffling
        self.gen = torch.Generator().manual_seed(seed)  # action sampling in training rollouts
        self.agent = Agent().to(self.device)
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

        self.envs = [MazeEnv() for _ in range(cfg.num_envs)]
        self.next_obs = None  # envs are reset on the first update, so first episodes use its arm
        self.next_done = torch.zeros(cfg.num_envs, device=self.device)
        self.ep_len = np.zeros(cfg.num_envs, dtype=np.int64)
        self.update = 0
        self.debug: list[dict] = []
        self.last_episodes: list[dict] = []  # every episode that finished in the last update

        n, s = cfg.num_steps, cfg.num_envs
        self.batch_size = n * s
        self.minibatch_size = self.batch_size // cfg.num_minibatches
        self.obs = torch.zeros((n, s, *OBS_SHAPE), device=self.device)
        self.actions = torch.zeros((n, s), dtype=torch.long, device=self.device)
        self.logprobs = torch.zeros((n, s), device=self.device)
        self.rewards = torch.zeros((n, s), device=self.device)
        self.dones = torch.zeros((n, s), device=self.device)
        self.values = torch.zeros((n, s), device=self.device)

    # --- acting -------------------------------------------------------------------------

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, generator: torch.Generator) -> np.ndarray:
        """Sampled actions for a batch of observations (used by evaluate)."""
        x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        action, _, _, _ = self.agent.get_action_and_value(x, generator=generator)
        return action.cpu().numpy()

    def evaluate(self) -> np.ndarray:
        """Held-out success per arm, shape (9,)."""
        return evaluate_mod.evaluate(self)

    # --- training -----------------------------------------------------------------------

    def _rollout(self, arm: int) -> None:
        cfg = self.config
        for env in self.envs:
            env.set_arm(arm)  # running episodes keep their maze (spec §7)
        if self.next_obs is None:
            obs = [env.reset(seed=self.seed * 1000 + i)[0] for i, env in enumerate(self.envs)]
            self.next_obs = torch.as_tensor(np.stack(obs), device=self.device)

        self.last_episodes = []
        for step in range(cfg.num_steps):
            self.obs[step] = self.next_obs
            self.dones[step] = self.next_done
            with torch.no_grad():
                action, logprob, _, value = self.agent.get_action_and_value(self.next_obs, generator=self.gen)
            self.values[step] = value.flatten()
            self.actions[step] = action
            self.logprobs[step] = logprob

            next_obs, reward, done, finished = step_envs(self.envs, action.cpu().numpy())
            self.ep_len += 1
            for i, info, final_reward in finished:
                self.last_episodes.append({
                    "arm": info["arm"],  # the arm the episode *started* on
                    "success": bool(info["success"]),
                    "return": float(final_reward),  # the only non-zero reward is at the goal
                    "length": int(self.ep_len[i]),
                })
                self.ep_len[i] = 0
            self.rewards[step] = torch.as_tensor(reward, device=self.device)
            self.next_obs = torch.as_tensor(next_obs, device=self.device)
            # Timeouts count as done with no bootstrapping, as in CleanRL. Known simplification:
            # the observation has no time feature, so the value can't anticipate the cut-off.
            self.next_done = torch.as_tensor(done, device=self.device)

    def _gae(self) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        with torch.no_grad():
            next_value = self.agent.get_value(self.next_obs).reshape(1, -1)
            advantages = torch.zeros_like(self.rewards)
            lastgaelam = 0
            for t in reversed(range(cfg.num_steps)):
                if t == cfg.num_steps - 1:
                    nextnonterminal = 1.0 - self.next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - self.dones[t + 1]
                    nextvalues = self.values[t + 1]
                delta = self.rewards[t] + cfg.gamma * nextvalues * nextnonterminal - self.values[t]
                advantages[t] = lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + self.values
        return advantages, returns

    def _ppo_update(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict:
        cfg = self.config
        b_obs = self.obs.reshape((-1, *OBS_SHAPE))
        b_logprobs = self.logprobs.reshape(-1)
        b_actions = self.actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = self.values.reshape(-1)

        b_inds = np.arange(self.batch_size)
        for epoch in range(cfg.update_epochs):
            last_epoch = epoch == cfg.update_epochs - 1
            stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "grad_norm")}
            self.rng.shuffle(b_inds)
            for start in range(0, self.batch_size, self.minibatch_size):
                mb = b_inds[start:start + self.minibatch_size]
                _, newlogprob, entropy, newvalue = self.agent.get_action_and_value(b_obs[mb], b_actions[mb])
                logratio = newlogprob - b_logprobs[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

                mb_adv = b_advantages[mb]
                if cfg.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()

                newvalue = newvalue.view(-1)
                if cfg.clip_vloss:
                    v_unclipped = (newvalue - b_returns[mb]) ** 2
                    v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - b_returns[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.agent.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                if last_epoch:
                    for k, v in (("policy_loss", pg_loss), ("value_loss", v_loss), ("entropy", entropy_loss),
                                 ("approx_kl", approx_kl), ("clipfrac", clipfrac), ("grad_norm", grad_norm)):
                        stats[k].append(float(v.detach()))

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)
        out = {k: float(np.mean(v)) for k, v in stats.items()}  # means over the last epoch's minibatches
        out["explained_variance"] = explained_var
        return out

    def train_one_update(self, arm: int) -> dict:
        """One rollout of num_envs x num_steps on `arm`, then one PPO update.

        Returns the keys in common.interfaces.UPDATE_KEYS (contract in common/interfaces.py).
        """
        cfg = self.config
        t0 = time.perf_counter()
        self.update += 1
        if cfg.anneal_lr:
            # Linear decay over the spec's 2M-step budget, clamped at 0. Shorter (debug) runs
            # therefore never reach a learning rate of 0.
            frac = max(0.0, 1.0 - (self.update - 1.0) / cfg.anneal_updates)
            self.optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate
        lr = self.optimizer.param_groups[0]["lr"]

        self._rollout(arm)
        advantages, returns = self._gae()
        stats = self._ppo_update(advantages, returns)

        # Spec §7/§15: count only episodes that *started* on `arm`; the rest go to the debug tally.
        own = [e for e in self.last_episodes if e["arm"] == arm]
        n_finished = len(own)
        batch_success = float(np.mean([e["success"] for e in own])) if own else float("nan")

        eps = self.last_episodes
        self.debug.append({
            "update": self.update,
            "arm": arm,
            "lr": lr,
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            "entropy": stats["entropy"],
            "approx_kl": stats["approx_kl"],
            "clipfrac": stats["clipfrac"],
            "explained_variance": stats["explained_variance"],
            "grad_norm": stats["grad_norm"],
            "batch_success": batch_success,
            "n_finished": n_finished,
            "n_finished_all": len(eps),
            "n_finished_other": len(eps) - n_finished,
            "mean_return": float(np.mean([e["return"] for e in eps])) if eps else float("nan"),
            "mean_ep_len": float(np.mean([e["length"] for e in eps])) if eps else float("nan"),
            "frac_timeout": float(np.mean([not e["success"] for e in eps])) if eps else float("nan"),
            "adv_mean": float(advantages.mean()),
            "adv_std": float(advantages.std()),
            "value_mean": float(self.values.mean()),
            "sps": self.batch_size / (time.perf_counter() - t0),
        })

        return {
            "env_steps": int(self.batch_size),
            "batch_success": batch_success,
            "n_finished": int(n_finished),
            "approx_kl": stats["approx_kl"],
            "clipfrac": stats["clipfrac"],
            "entropy": stats["entropy"],
            "explained_variance": stats["explained_variance"],
            "value_loss": stats["value_loss"],
        }

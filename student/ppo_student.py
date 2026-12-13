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

from common.constants import (
    AGENT_CH,
    MAX_SIZE,
    N_ACTIONS,
    NUM_ENVS,
    NUM_STEPS,
    OBS_SHAPE,
    STEPS_PER_UPDATE,
    TOTAL_STEPS,
    WALL_CH,
)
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
    # Fixes for the sanity-run problems (docs/struggles.md, 2026-12-13). All off by default;
    # switching any on for the real runs needs a spec change on main (same for every teacher).
    reset_each_update: bool = False
    """Reset all envs at the start of every rollout, so each update plays only the chosen arm."""
    shaping_coef: float = 0.0
    """Potential-based shaping on BFS distance to the goal (training envs only; 0 = off)."""
    egocentric: bool = False
    """Re-centre each observation on the agent: (3, 15, 15) -> (3, 29, 29), padding = wall."""


EGO_SIZE = 2 * MAX_SIZE - 1  # 29: the agent sits at (14, 14) and can see the whole 15x15 grid


def egocentric_view(obs: np.ndarray) -> np.ndarray:
    """(B, 3, 15, 15) env observations -> (B, 3, 29, 29), centred on the agent.

    Each grid cell (r, c) goes to (r - ar + 14, c - ac + 14) for agent position (ar, ac).
    Everything outside the 15x15 grid is wall (it is unreachable anyway, like the padding
    the env already adds around small mazes).
    """
    b, _, h, w = obs.shape
    c0 = EGO_SIZE // 2
    out = np.zeros((b, obs.shape[1], EGO_SIZE, EGO_SIZE), dtype=np.float32)
    out[:, WALL_CH] = 1.0
    flat = obs[:, AGENT_CH].reshape(b, -1).argmax(axis=1)
    for i, (ar, ac) in enumerate(zip(flat // w, flat % w)):
        out[i, :, c0 - ar:c0 - ar + h, c0 - ac:c0 - ac + w] = obs[i]
    return out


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
    """One CNN for every maze size.

    Default (15x15 grid view): no pooling, because the agent's exact position matters.
    Egocentric (29x29, agent at the centre): the second conv has stride 2 (29 -> 15), so the
    last conv and the Linear layer are the same size as the default network and speed stays
    about the same. Position is implicit in the centring, so the downsampling loses less.
    """

    def __init__(self, egocentric: bool = False):
        super().__init__()
        c = OBS_SHAPE[0]
        if egocentric:
            convs = [
                layer_init(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
                layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)), nn.ReLU(),  # 29 -> 15
                layer_init(nn.Conv2d(64, 64, 3, padding=1)), nn.ReLU(),
            ]
            h = w = (EGO_SIZE + 1) // 2
        else:
            convs = [
                layer_init(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
                layer_init(nn.Conv2d(32, 64, 3, padding=1)), nn.ReLU(),
                layer_init(nn.Conv2d(64, 64, 3, padding=1)), nn.ReLU(),
            ]
            _, h, w = OBS_SHAPE
        self.trunk = nn.Sequential(
            *convs,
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
        self.agent = Agent(egocentric=cfg.egocentric).to(self.device)
        self.obs_shape = (OBS_SHAPE[0], EGO_SIZE, EGO_SIZE) if cfg.egocentric else OBS_SHAPE
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

        # Shaping only in the training envs; evaluation builds its own unshaped envs.
        self.envs = [MazeEnv(shaping_coef=cfg.shaping_coef, shaping_gamma=cfg.gamma) for _ in range(cfg.num_envs)]
        self.next_obs = None  # envs are reset on the first update, so first episodes use its arm
        self.next_done = torch.zeros(cfg.num_envs, device=self.device)
        self.ep_len = np.zeros(cfg.num_envs, dtype=np.int64)
        self.ep_shaped_ret = np.zeros(cfg.num_envs, dtype=np.float64)  # sum of shaped rewards
        self.update = 0
        self.debug: list[dict] = []
        self.last_episodes: list[dict] = []  # every episode that finished in the last update

        n, s = cfg.num_steps, cfg.num_envs
        self.batch_size = n * s
        self.minibatch_size = self.batch_size // cfg.num_minibatches
        self.obs = torch.zeros((n, s, *self.obs_shape), device=self.device)
        self.actions = torch.zeros((n, s), dtype=torch.long, device=self.device)
        self.logprobs = torch.zeros((n, s), device=self.device)
        self.rewards = torch.zeros((n, s), device=self.device)
        self.dones = torch.zeros((n, s), device=self.device)
        self.values = torch.zeros((n, s), device=self.device)

    # --- acting -------------------------------------------------------------------------

    def _prep(self, obs_batch: np.ndarray) -> torch.Tensor:
        """Env observations (B, 3, 15, 15) -> network input on the device."""
        if self.config.egocentric:
            obs_batch = egocentric_view(obs_batch)
        return torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, generator: torch.Generator) -> np.ndarray:
        """Sampled actions for a batch of env observations (used by evaluate)."""
        x = self._prep(obs_batch)
        action, _, _, _ = self.agent.get_action_and_value(x, generator=generator)
        return action.cpu().numpy()

    def evaluate(self) -> np.ndarray:
        """Held-out success per arm, shape (9,)."""
        return evaluate_mod.evaluate(self)

    # --- training -----------------------------------------------------------------------

    def _rollout(self, arm: int) -> None:
        cfg = self.config
        for env in self.envs:
            env.set_arm(arm)  # running episodes keep their maze (spec §7), unless reset below
        if self.next_obs is None or cfg.reset_each_update:
            # Seeds only on the first update; later resets draw from each env's own RNG.
            first = self.next_obs is None
            obs = [env.reset(seed=self.seed * 1000 + i if first else None)[0] for i, env in enumerate(self.envs)]
            self.next_obs = self._prep(np.stack(obs))
            # reset_each_update cuts the previous update's running episodes *here*, at the start
            # of the new rollout, not at the end of the old one: the old rollout's GAE has already
            # bootstrapped from V(next_obs) of the cut episode's last state, as for any episode
            # still running at a rollout boundary. The cut is not a terminal state.
            self.next_done = torch.zeros(cfg.num_envs, device=self.device)
            self.ep_len[:] = 0
            self.ep_shaped_ret[:] = 0.0

        self.last_episodes = []
        finished_any = np.zeros(cfg.num_envs, dtype=bool)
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
            self.ep_shaped_ret += reward
            for i, info, final_reward in finished:
                self.last_episodes.append({
                    "env": i,
                    "arm": info["arm"],  # the arm the episode *started* on
                    "success": bool(info["success"]),
                    # Unshaped return: the only non-zero unshaped reward is at the goal.
                    "return": float(final_reward - info.get("shaping", 0.0)),
                    "shaped_return": float(self.ep_shaped_ret[i]),
                    "length": int(self.ep_len[i]),
                    "cut": False,
                })
                self.ep_len[i] = 0
                self.ep_shaped_ret[i] = 0.0
                finished_any[i] = True
            self.rewards[step] = torch.as_tensor(reward, device=self.device)
            self.next_obs = self._prep(next_obs)
            # Timeouts count as done with no bootstrapping, as in CleanRL. Known simplification:
            # the observation has no time feature, so the value can't anticipate the cut-off.
            self.next_done = torch.as_tensor(done, device=self.device)

        if cfg.reset_each_update:
            # An env that spent the whole rollout on one unfinished episode is counted as a
            # failure, since the episode is about to be cut. An env that finished at least one
            # episode this update has its unfinished last episode ignored (it may have started
            # a few steps before the cut). So every env contributes, and n_finished >= num_envs.
            for i in np.flatnonzero(~finished_any):
                self.last_episodes.append({
                    "env": int(i), "arm": self.envs[i].arm, "success": False, "return": 0.0,
                    "shaped_return": float(self.ep_shaped_ret[i]), "length": int(self.ep_len[i]),
                    "cut": True,
                })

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
        b_obs = self.obs.reshape((-1, *self.obs_shape))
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

        # Debug stats over episodes that really ended (goal or T_max); cut ones are counted apart.
        eps = [e for e in self.last_episodes if not e["cut"]]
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
            "n_finished_other": len(eps) - sum(1 for e in eps if e["arm"] == arm),
            "n_cut": sum(e["cut"] for e in self.last_episodes),
            "mean_return": float(np.mean([e["return"] for e in eps])) if eps else float("nan"),
            "mean_shaped_return": float(np.mean([e["shaped_return"] for e in eps])) if eps else float("nan"),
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

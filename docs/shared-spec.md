# Shared spec: PPO student + bandit teacher for maze curricula

The decisions both halves of the project must agree on, each with the reason behind it. Hand this file to Claude Code as the brief for each part.

## 1. Maze generator
**Decision:** randomised depth-first search (recursive backtracker) on a grid of size N × N, with N odd. Cells sit at odd coordinates and walls between them. The agent always starts at the top-left cell (1, 1).
**Why:** DFS gives a "perfect" maze, with exactly one path between any two cells. That makes difficulty easy to control: the length of the one path to the goal *is* the difficulty, with no shortcuts or loops muddying it. It's also about 20 lines of code.

## 2. Sizes
**Decision:** N ∈ {7, 11, 15}.
**Why:**
- The DFS layout needs odd sizes.
- 7×7 is small enough for PPO to learn from scratch quickly. The teacher needs some arm where the student can make progress early on.
- 15×15 is big enough that PPO from scratch will probably fail. That failure is the reason a curriculum is needed, and it's a good "struggles" plot.
- It trains in about 20 minutes per run on this laptop; see the device rule in section 12.
- 11 sits evenly in between.

## 3. Path-length bins (difficulty within a size)
**Decision:**
- Run BFS from the start to get the distance to every open cell.
- Short = goal sampled from cells in the bottom third of distances, medium = the middle third, long = the top third.
- Among cells in the chosen bin, the goal is picked uniformly at random using the maze seed.
**Why:** absolute path lengths can't be compared across sizes. "Long" on a 7×7 is shorter than "short" on a 15×15. Percentile bins mean every size has all three difficulties, and the 9 arms form a clean 3 × 3 grid for the heatmap.

## 4. Arms
**Decision:** arm = 3 × size_idx + path_idx, where size_idx is 0, 1, 2 for N = 7, 11, 15 and path_idx is 0, 1, 2 for short, medium, long. This gives arms 0 to 8, with 0 the easiest and 8 the hardest. `make_maze(arm, seed)` is deterministic.
**Why:**
- A bandit's exploration cost grows with the number of arms. Nine arms can be explored within about 2,000 decisions, while still giving the teacher a real choice.
- Determinism makes every run reproducible and keeps the evaluation set fixed.

## 5. Observation and action
**Decision:**
- Env observation (unchanged): the full grid, with the N × N maze at the top-left of a 15×15 grid and the padding counted as wall. It has 3 binary channels: wall, agent, goal. Shape (3, 15, 15).
- Student view (`PPOConfig.egocentric = True`): the PPO student converts each env observation into a (3, 29, 29) view centred on the agent. Grid cell (r, c) goes to (r − r_agent + 14, c − c_agent + 14), so the agent is always at (14, 14); everything outside the 15×15 grid is wall. The env, the evaluation envs and `FakeStudent` are not affected.
- Network: a small CNN, the same one for every size: conv 3→32 (3×3, padding 1), conv 32→64 (3×3, **stride 2**, padding 1; 29 → 15), conv 64→64 (3×3, padding 1), each followed by ReLU, then Linear(64·15·15 → 256) + ReLU, an actor head Linear(256 → 4) and a critic head Linear(256 → 1).
- Actions: 4 absolute moves (up, down, left, right). Walking into a wall is a no-op.
- *Replaces:* the student fed the top-left-anchored (3, 15, 15) grid straight into the CNN, with stride 1 in every conv.
**Why:**
- Full observation makes the task a true MDP, so plain PPO works without memory (an LSTM). With MiniGrid's partial view, the agent would need memory, which is too much for this timeline.
- Padding lets one network play every size. That's essential, since the point of a curriculum is that skills from small mazes transfer to big ones.
- With the top-left-anchored grid, skills learned on 7×7 didn't transfer to bigger mazes: in the uniform sanity run the student solved 7×7 but stayed at or below a random policy on 11×11 and 15×15. Centring on the agent makes "the corridor next to me" look the same at every position and every maze size. See `docs/struggles.md`, 2026-12-13 "Sanity runs" and "Three fixes together".
- The stride-2 conv brings the 29×29 view back to 15×15, so the last conv and the Linear layer keep their old size and training speed stays about the same (~1,570 against ~1,910 steps per second on MPS).
- Absolute moves avoid MiniGrid's turn-then-forward controls, which roughly triple the episode length.

## 6. Reward and episode length
**Decision:**
- Reaching the goal at step t gives reward 1 − 0.9 · (t / T_max), and the episode ends.
- Every other step gives 0.
- T_max = 4N² (196, 484 and 900 steps).
- This is the env's reward, and it is unchanged. **During training only**, the PPO student's envs add potential-based shaping (`PPOConfig.shaping_coef = 0.01`) to every step's reward: F = γ · Φ(s′) − Φ(s), with Φ(s) = −0.01 · d(s), where d(s) is the BFS distance from the agent's cell to the goal along the maze, Φ = 0 at the goal, and γ = 0.99 (PPO's γ). The distance map is computed once per episode, from the goal.
- Evaluation, success, `batch_success`, `n_finished` and the teacher reward are all unshaped. Evaluation builds its own unshaped envs.
- *Replaces:* the sparse goal reward alone during training.
**Why:**
- This is MiniGrid's reward scheme. Returns stay in [0, 1], success is always worth more than failure, and faster solutions still score higher.
- A per-step penalty, which I suggested earlier, would give a failed 15×15 episode a return of about −9. That would swamp the +1 for success and distort the value function across sizes, so I've dropped it.
- 4N² gives early exploration a fair chance without letting episodes run forever.
- Shaping: with only the sparse goal reward, the student rarely reached the goal on the long-path 11×11 and 15×15 mazes (a random policy succeeds on 0–13% of them), so PPO had almost nothing to learn from there. Potential-based shaping (Ng, Harada & Russell 1999) gives a dense signal without changing the optimal policy.
- Shaping uses the true BFS distance to the goal, computed by the env from the maze. The agent sees the whole maze, so this isn't hidden information, but the shaping hands it the distance directly instead of leaving the agent to learn it from the goal reward. The results are therefore "PPO with the goal distance given during training", and the report should say so. Keeping evaluation and every teacher statistic unshaped means the teacher comparison is still on success. See `docs/struggles.md`, 2026-12-13 "Three fixes together".
- With γ < 1, bumping into a wall (no move) earns a small positive F = 0.01 · d · (1 − γ). It is harmless here, but worth knowing.

## 7. When the teacher acts
**Decision:**
- Once per PPO update. With 8 parallel environments × 128 steps, that's 1,024 environment steps per update.
- At the start of every update, all 8 envs are reset onto the chosen arm (`PPOConfig.reset_each_update = True`), so every episode in the update is on that arm. The first update seeds the envs with seed · 1000 + i; later resets draw from each env's own RNG.
- The reset happens at the start of the *next* rollout, not the end of the current one. The current update's GAE therefore still bootstraps from the value of the cut episode's last state, as for any episode still running at a rollout boundary; the cut is not a terminal state.
- **batch_success(a)** is the success rate over this update's counted episodes on arm a:
  - every episode that finished during the update (reached the goal; T_max can't be reached within one 128-step rollout);
  - plus one failed episode for each env that spent the whole rollout on one unfinished episode (a "cut" episode);
  - an env that finished at least one episode has its unfinished last episode ignored.
- **n_finished** is the number of counted episodes. Every env contributes at least one, so n_finished ≥ 8 and batch_success is never NaN for the PPO student.
- *Replaces:* "Any episode that starts during the update uses the chosen arm. Episodes already in progress finish their current maze." batch_success then counted episodes that finished during the update and were started on arm a, possibly in an earlier update, and was NaN when there were none.
**Why:**
- Choosing per update gives clean credit: "we trained on arm a, then measured the change on arm a".
- Choosing per episode would mix arms inside one batch and make the reward signal much noisier.
- About 2,000 decisions per run is plenty for a bandit to learn from.
- Under the old rule, about 65% of updates in the uniform sanity run gave the teacher no reward (n_finished = 0), steady for the whole run, and 86% when training only on arm 8. One pick of a big arm kept all 8 envs on that arm for several updates, because an untrained policy needs up to 900 steps for a 15×15 maze. So the teacher's later picks often weren't played. See `docs/struggles.md`, 2026-12-12 "Most updates give no batch_success" and 2026-12-13 "Three fixes together".
- Counting a whole-rollout failure gives the teacher evidence on every update. Ignoring an unfinished last episode avoids penalising a good agent for a maze it started a few steps before the cut.

## 8. Context
**Decision:**
- The context is a 9-dimensional vector of per-arm success rates.
- After each update, the chosen arm's entry is updated as an exponential moving average: ema ← 0.9 · ema + 0.1 · batch_success. When batch_success is NaN, the entry is left unchanged.
- Every 100 updates, the held-out evaluation (section 11) overwrites all 9 entries with fresh measurements.
- All entries start at 0. The teacher may append a bias term of 1.
- This context EMA is only what the teacher sees. The teacher reward uses a second, training-only EMA (section 9), which evaluations never overwrite. Both are in `ContextTracker` (`common/context.py`).
**Why:**
- Training success costs no extra environment steps.
- α = 0.1 averages over roughly the last 10 batches. That smooths noise while still following real improvement.
- Arms that aren't chosen go stale. The periodic evaluation fixes that, and reuses evaluation we were running anyway.
- The staleness itself is worth discussing in the report: the teacher only sees what it measures.

## 9. Teacher reward (learning progress)
**Decision:**
- reward = batch_success(a) − train_ema_before(a). This is signed and lies in [−1, 1].
- train_ema is a second per-arm EMA with the same α = 0.1: it starts at 0, steps with the context EMA on every non-NaN batch_success, and is **not** overwritten by evaluations. Before the first evaluation it equals the context.
- *Replaces:* reward = batch_success(a) − ema_before(a), with the context EMA (section 8) as the baseline.
- EXP3 needs rewards in [0, 1], so it uses (reward + 1) / 2.
- When batch_success is NaN (no finished episodes on the arm), the teacher gets no update for that step and teacher_reward is logged as empty.
- Optional ablation: raw batch_success as the reward, selected with `run.py --teacher-reward success` (default `progress`). Ablation runs write `results/{teacher}-success_seed{s}.csv`.
**Why:**
- Rewarding raw success teaches the teacher to serve easy mazes forever.
- Rewarding *improvement* steers it toward the edge of the student's ability, which is the point of a curriculum. This idea comes from Graves 2017 and Matiisen 2017.
- Signed progress is the simplest version to explain. Absolute progress (Portelas 2019) is the natural follow-up and can go in the discussion.
- A separate baseline, because evaluation success and batch_success measure different things. Evaluation allows T_max steps on 20 fixed held-out mazes. batch_success allows one 128-step rollout on random training mazes (section 15). With the context EMA as the baseline, every evaluation replaced it with the higher, non-comparable evaluation number, so the next rewards on hard arms were biased downward until the EMA drifted back. A training-only EMA compares like with like.

## 10. Interface
**Decision:**
```python
class Teacher:
    def choose(self, context: np.ndarray) -> int: ...
    def update(self, arm: int, context: np.ndarray, reward: float) -> None: ...

class Student(Protocol):
    def train_one_update(self, arm: int) -> dict: ...
        # keys: env_steps, batch_success, n_finished,
        #       approx_kl, clipfrac, entropy, explained_variance, value_loss
    def evaluate(self) -> np.ndarray: ...  # shape (9,), held-out success per arm
```
The teachers are uniform random, EXP3 and D-LinUCB (discounted LinUCB). The students are `PPOStudent` and `FakeStudent`, a cheap simulator for developing the teachers. Both interfaces live in `common/interfaces.py`.
**Why:**
- This is the smallest interface that works for all three teachers.
- `update` receives the context that was used at `choose` time, because LinUCB needs it to update its statistics.
- Neither side needs to know anything else about the other.

## 11. Evaluation
**Decision:**
- 20 fixed mazes per arm (180 in total), from seeds 1,000,000 and up, never used in training.
- Run every 100 updates, with actions sampled from the policy as in training. Updates are numbered from 1; evaluation runs on updates 100, 200, … and also on the final update, so every learning curve has an end point.
- Evaluation steps do not count towards the training budget.
- **Headline metric:** mean success on arms 6 to 8 (the 15×15 mazes), plotted against environment steps.
**Why:**
- Held-out seeds measure generalisation rather than memorising specific mazes.
- 20 mazes per arm keeps the evaluation cheap enough to run about 20 times per run.
- Sampled actions avoid the infinite loops that greedy policies often get stuck in inside mazes.
- The hard mazes are the target, so success on them is the honest headline.

## 12. Budget and seeds
**Decision:**
- 2M environment steps per run (about 1,950 updates).
- The same PPO settings for every teacher, the complete `PPOConfig` in `student/ppo_student.py`:
  - From CleanRL's PPO: 8 environments, 128 steps, learning rate 2.5e-4, 4 epochs, 4 minibatches, clip 0.2, entropy coefficient 0.01.
  - Also CleanRL defaults: `gamma=0.99`, `gae_lambda=0.95`, `vf_coef=0.5`, `max_grad_norm=0.5`, `norm_adv=True`, `clip_vloss=True`.
  - `anneal_lr=True`: linear decay over 1,953 updates (2M / 1,024), clamped at 0. A run takes 1,954 updates, because `run.py` stops only once 2M steps are passed, so the last update has learning rate 0.
  - Adam with `eps=1e-5`; orthogonal initialisation (std √2 for the hidden layers, 0.01 for the actor head, 1 for the critic head; biases 0).
  - `reset_each_update=True` (section 7), `shaping_coef=0.01` (section 6), `egocentric=True` (section 5).
- Device: Apple GPU (MPS) when available, else CPU, with `torch.set_num_threads(4)`. All 9 runs use the same device.
- Seeds 0, 1 and 2.
- 3 teachers × 3 seeds = 9 runs.
**Why:**
- A fixed, shared budget is the only fair comparison.
- 2M steps take about 21 minutes on MPS with these settings (about 1,570 steps per second). On this laptop's CPU, PPO ran at only about 660 steps per second, so MPS is used when available.
- One device for all 9 runs, because results can differ slightly between devices.
- The last three switches were added after the sanity runs (2026-12-13) and were tested together, so their separate effects aren't known. See `docs/struggles.md`.
- **Checkpoint:** the student side should first confirm that uniform random training learns the 7×7 arms within 2M steps. If it doesn't, adjust the PPO settings for *every* teacher before running experiments, and document it as a struggle.

## 13. Logging
**Decision:** one CSV per run, at `results/{teacher}_seed{s}.csv`, with one row per update:
`update, env_steps, arm, teacher_reward, ctx_0..ctx_8, batch_success, n_finished, eval_success_0..eval_success_8, approx_kl, clipfrac, entropy, explained_variance, value_loss`
- ctx_0..ctx_8 are the context the teacher saw when choosing this row's arm (before this update's EMA step or evaluation).
- teacher_reward is the value passed to `Teacher.update` (signed learning progress, or batch success for the ablation). Learning progress uses the training-only EMA (section 9), which isn't logged. So after the first evaluation, teacher_reward can't be recomputed from the ctx columns; it can be recomputed by replaying the EMA over the batch_success column.
- The eval columns are empty except on evaluation updates. Missing and NaN values are written as empty cells.
- PPO diagnostics go in the same row (NaN, so empty, for the fake student).
- Runs with the fake student go to `results/fake/` so they never overwrite real runs.
**Why:**
- One file format means both of you can plot from it.
- The heatmap, the drift plot, the learning curves and the PPO failure plots all come from these columns.

## 14. Folder layout
`common/` (constants, interfaces, context, CSV logger) · `student/` (maze, environment, PPO, evaluation) · `teacher/` (teachers, fake student, registry) · `run.py` (connects them, takes `--teacher`, `--seed`, `--student`, `--total-steps`, `--teacher-reward`) · `results/` · `plots/` · `docs/` · `tests/`

## 15. Clarifications (added during repository setup)
**batch_success:**
- It means "solved within this update's 128-step rollout": the success rate over this update's counted episodes on the chosen arm, with cut episodes counted as failures (section 7).
- Also log n_finished, the number of counted episodes (at least 8 for the PPO student).
- **Caveat:** batch_success measures speed-limited success, not success within T_max. An episode can last at most 128 steps in training, against T_max = 196 to 900 in evaluation, so on hard arms batch_success sits below the evaluation success rate. In the uniform sanity run, arm 8 had 8% training success against 25% in evaluation. Document this in the report.
- *Replaces:* the "known bias" note: on 15×15 mazes, episodes finishing within one rollout were disproportionately quick successes, so batch_success was biased upward early in training. With every episode starting at the update and cut failures counted, that bias is much smaller, but not gone: an env that finished at least one episode has its unfinished last episode ignored, and that episode is more likely to be a failure, so a small upward bias remains.
- NaN handling stays: if batch_success is NaN, `run.py` skips both teacher.update and the EMA update for that step, and logs NaN. The PPO student no longer produces NaN, but `FakeStudent` and edge cases still can.
- **For Person B:** `FakeStudent._sample_batch` should now return at least 8 episodes per update, with long-episode failures counted as cut failures, to match the real student.

**ctx_0..ctx_8 in the CSV:** the context the teacher saw, meaning the one passed to `choose()` and `update()` on that row.

**Eval timing:** at updates 100, 200, … and also at the final update.

**Teacher-reward ablation:** run.py takes `--teacher-reward {progress,success}`, with `progress` as the default. Ablation runs write to `results/{teacher}-success_seed{s}.csv`.

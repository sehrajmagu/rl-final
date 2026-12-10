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
- It still trains on a CPU.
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
- Observation: the full grid, padded to 15×15 with the padding counted as wall. It has 3 binary channels: wall, agent, goal. Shape (3, 15, 15).
- Network: a small CNN, the same one for every size.
- Actions: 4 absolute moves (up, down, left, right). Walking into a wall is a no-op.
**Why:**
- Full observation makes the task a true MDP, so plain PPO works without memory (an LSTM). With MiniGrid's partial view, the agent would need memory, which is too much for this timeline.
- Padding lets one network play every size. That's essential, since the point of a curriculum is that skills from small mazes transfer to big ones.
- Absolute moves avoid MiniGrid's turn-then-forward controls, which roughly triple the episode length.

## 6. Reward and episode length
**Decision:**
- Reaching the goal at step t gives reward 1 − 0.9 · (t / T_max), and the episode ends.
- Every other step gives 0.
- T_max = 4N² (196, 484 and 900 steps).
**Why:**
- This is MiniGrid's reward scheme. Returns stay in [0, 1], success is always worth more than failure, and faster solutions still score higher.
- A per-step penalty, which I suggested earlier, would give a failed 15×15 episode a return of about −9. That would swamp the +1 for success and distort the value function across sizes, so I've dropped it.
- 4N² gives early exploration a fair chance without letting episodes run forever.

## 7. When the teacher acts
**Decision:**
- Once per PPO update. With 8 parallel environments × 128 steps, that's 1,024 environment steps per update.
- Any episode that starts during the update uses the chosen arm. Episodes already in progress finish their current maze.
- **batch_success(a)** is the success rate over the episodes that *finished* during this update and were *started on arm a*, whether they started in this update or an earlier one. Timeouts at T_max count as failures. **n_finished** is the number of such episodes. If n_finished = 0, batch_success is NaN.
**Why:**
- Choosing per update gives clean credit: "we trained on arm a, then measured the change on arm a".
- Choosing per episode would mix arms inside one batch and make the reward signal much noisier.
- About 2,000 decisions per run is plenty for a bandit to learn from.
- A 15×15 episode can last up to 900 steps, far longer than the 128 steps each environment takes per update. Counting episodes by the arm they started on keeps the credit with the arm that produced them; logging n_finished shows how much evidence each reward rests on.

## 8. Context
**Decision:**
- The context is a 9-dimensional vector of per-arm success rates.
- After each update, the chosen arm's entry is updated as an exponential moving average: ema ← 0.9 · ema + 0.1 · batch_success. When batch_success is NaN, the entry is left unchanged.
- Every 100 updates, the held-out evaluation (section 11) overwrites all 9 entries with fresh measurements.
- All entries start at 0. The teacher may append a bias term of 1.
**Why:**
- Training success costs no extra environment steps.
- α = 0.1 averages over roughly the last 10 batches. That smooths noise while still following real improvement.
- Arms that aren't chosen go stale. The periodic evaluation fixes that, and reuses evaluation we were running anyway.
- The staleness itself is worth discussing in the report: the teacher only sees what it measures.

## 9. Teacher reward (learning progress)
**Decision:**
- reward = batch_success(a) − ema_before(a). This is signed and lies in [−1, 1].
- EXP3 needs rewards in [0, 1], so it uses (reward + 1) / 2.
- When batch_success is NaN (no finished episodes on the arm), the teacher gets no update for that step and teacher_reward is logged as empty.
- Optional ablation: raw batch_success as the reward, selected with `run.py --teacher-reward success` (default `progress`). Ablation runs write `results/{teacher}-success_seed{s}.csv`.
**Why:**
- Rewarding raw success teaches the teacher to serve easy mazes forever.
- Rewarding *improvement* steers it toward the edge of the student's ability, which is the point of a curriculum. This idea comes from Graves 2017 and Matiisen 2017.
- Signed progress is the simplest version to explain. Absolute progress (Portelas 2019) is the natural follow-up and can go in the discussion.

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
- The same CleanRL PPO hyperparameters for every teacher: 8 environments, 128 steps, learning rate 2.5e-4, 4 epochs, 4 minibatches, clip 0.2, entropy coefficient 0.01.
- Seeds 0, 1 and 2.
- 3 teachers × 3 seeds = 9 runs.
**Why:**
- A fixed, shared budget is the only fair comparison.
- 2M steps should take roughly 20 to 40 minutes on a laptop CPU.
- **Checkpoint:** the student side should first confirm that uniform random training learns the 7×7 arms within 2M steps. If it doesn't, adjust the PPO settings for *every* teacher before running experiments, and document it as a struggle.

## 13. Logging
**Decision:** one CSV per run, at `results/{teacher}_seed{s}.csv`, with one row per update:
`update, env_steps, arm, teacher_reward, ctx_0..ctx_8, batch_success, n_finished, eval_success_0..eval_success_8, approx_kl, clipfrac, entropy, explained_variance, value_loss`
- ctx_0..ctx_8 are the context the teacher saw when choosing this row's arm (before this update's EMA step or evaluation).
- teacher_reward is the value passed to `Teacher.update` (signed learning progress, or batch success for the ablation).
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
- The success rate over episodes that finished during this update and were started on the chosen arm. This includes episodes on that arm that began in an earlier update.
- Timeouts count as failures.
- If no such episode finished, batch_success is NaN. run.py then skips both teacher.update and the EMA update for that step, and logs NaN.
- Also log n_finished, the number of counted episodes.
- **Known bias:** on 15×15 mazes, the episodes that finish within one 128-step rollout are disproportionately quick successes, so batch_success on hard arms is biased upward early in training. Document this in the report rather than hiding it.

**ctx_0..ctx_8 in the CSV:** the context the teacher saw, meaning the one passed to `choose()` and `update()` on that row.

**Eval timing:** at updates 100, 200, … and also at the final update.

**Teacher-reward ablation:** run.py takes `--teacher-reward {progress,success}`, with `progress` as the default. Ablation runs write to `results/{teacher}-success_seed{s}.csv`.

# Training struggles

Every run that didn't behave as expected goes here, newest first. These entries feed the
report's discussion section, so write down what you saw even if the fix was quick.

## Template

```markdown
### YYYY-MM-DD: short title
**Who:** Person A / Person B
**Run config:** teacher, student, seed, total steps, any non-default settings, commit hash
**Expected:** what should have happened, and why
**What happened:** what actually happened (attach or name the plot / CSV)
**Diagnostics:** the numbers that show it, e.g. approx_kl, clipfrac, entropy,
explained_variance, value_loss, batch_success, n_finished, eval success per arm
**Explanation:** the most likely cause, and how sure you are
**Change made:** what was changed (for PPO settings: changed for every teacher, spec §12),
or "none, kept as a finding"
```

## Entries

### 2026-12-10: Milestone 1 (maze + MazeEnv): no training struggles yet, three things to remember
**Who:** Person A
**Run config:** no training; `python -m student.maze_stats` (500 mazes per arm, seeds 0-499) and the env tests.
**Expected:** mean optimal path roughly 4 / 9.5 / 14 (7x7), 9 / 22 / 34 (11x11), 16 / 41 / 62 (15x15).
**What happened:** matches: 4.0 / 9.5 / 13.7, 8.7 / 22.1 / 33.7, 16.6 / 41.6 / 61.5 (`docs/maze_stats.md`).
One env step takes about 1-2 us; a reset takes about 50 us (7x7) to 200 us (15x15).
**Diagnostics / findings:**
- Bins are ordered *within* each maze but overlap *across* mazes: 15x15 "short" ranges from 2 to 32 steps,
  so some "short" 15x15 goals are 2 steps from the start. The size still adds exploration difficulty.
- Optimal paths use under 7% of T_max on every arm, so T_max = 4N^2 is generous; failures will be
  exploration failures, not time-limit failures.
- Gymnasium 1.x `SyncVectorEnv` uses autoreset mode NEXT_STEP: the step *after* an episode ends is a
  reset step (action ignored, reward 0, terminated/truncated False). `info["success"]` arrives only on
  the final step, with an `_success` mask. The PPO rollout must mask out those reset transitions
  (milestone 2).
**Explanation:** n/a
**Change made:** none.

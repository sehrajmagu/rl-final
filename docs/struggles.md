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

### 2026-12-13: Three fixes together (reset each update, BFS shaping, egocentric view): big mazes now learned
**Who:** Person A
**Run config:** `python -m student.sanity_train --arms 0 1 2 3 4 5 6 7 8 --total-steps 2000000 --name
uniform_all_fixed --reset-each-update --shaping-coef 0.01 --egocentric` and the same with `--arms 8 --name
scratch_arm8_fixed` (seed 0, MPS, 1,954 updates each, run under `caffeinate -i`), commit a93d6b3 + uncommitted
switches. All other PPOConfig values unchanged (§12). CSVs: `results/student_debug/{uniform_all,scratch_arm8}_fixed.csv`.
**Expected:** with the envs no longer locked into old arms, a dense (shaped) training signal, and an
observation that looks the same wherever the agent is, `uniform_all` gets clearly above random on 11x11 and
15x15; `scratch_arm8` improves too but stays weaker than the curriculum.
**What happened:** final eval success (20 held-out mazes per arm, unshaped envs, T_max = 4N^2):

| arm (size / bin) | random | uniform_all | uniform_all_fixed | scratch_arm8 | scratch_arm8_fixed |
|---|---|---|---|---|---|
| 0 (7 short) | 0.98 | 1.00 | 1.00 | 0.45 | 1.00 |
| 1 (7 mid) | 0.56 | 1.00 | 1.00 | 0.00 | 0.65 |
| 2 (7 long) | 0.34 | 0.90 | 1.00 | 0.00 | 0.45 |
| 3 (11 short) | 0.90 | 1.00 | 1.00 | 0.20 | 0.75 |
| 4 (11 mid) | 0.32 | 0.30 | 0.90 | 0.00 | 0.35 |
| 5 (11 long) | 0.04 | 0.00 | 0.65 | 0.00 | 0.05 |
| 6 (15 short) | 0.77 | 0.65 | 1.00 | 0.15 | 0.35 |
| 7 (15 mid) | 0.13 | 0.00 | 0.65 | 0.00 | 0.05 |
| 8 (15 long) | 0.00 | 0.00 | 0.25 | 0.00 | 0.00 |

`uniform_all_fixed` is well above random on every hard arm by update 500 (arms 4-8: 0.75 / 0.45 / 0.90 /
0.45 / 0.15) and keeps improving slowly. `scratch_arm8_fixed` never finishes a single arm-8 training
episode (all 8 envs cut in every one of the 1,954 updates), so it never sees the goal reward, but the shaping
alone teaches it to head towards goals: it ends above random on arms 2 and 4, about level on arms 0, 1 and
5, below on arms 3, 6 and 7, and still 0 on arm 8. (Corrected 2026-12-15: this said "above random on arms
0-2 and 4", but the table's random column was measured on different mazes. On the same 20 held-out mazes,
averaged over 20 tries, random gets 0.97 / 0.68 / 0.28 / 0.91 / 0.24 / 0.05 / 0.74 / 0.09 / 0.01 on arms
0-8, so arm 1 is 0.65 vs 0.68. See `plots/plot_results.py`, `sanity_runs.png`.)
**Diagnostics:**
- Teacher signal: updates with n_finished = 0: 64.9% -> 0.0% (`uniform_all`), 85.8% -> 0.0% (`scratch_arm8`);
  n_finished >= 8 by construction.
- Timeouts: 21.3% of finished episodes (2,796 / 13,097, pooled) -> 0% (0 / 118,672). Not a fair comparison:
  with reset_each_update no episode can last longer than one rollout (128 steps), and T_max = 4N^2 is at
  least 196, so T_max never binds in training; failures show up as cuts instead (4,966). A pooled failure
  share over all arms isn't fair either: easy arms finish far more episodes and dominate it, and the old
  run allowed up to T_max steps while the fixed run allows 128.
- Training success by arm instead, last quarter of each run (updates 1,466-1,954; per arm, successes /
  episodes counted in n_finished, pooled over the quarter; in the fixed run cuts count as failures):

  | arm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|---|
  | `uniform_all` (up to T_max steps) | 1.00 | 1.00 | 0.97 | 0.98 | 0.44 | 0.00 | 0.95 | 0.00 | 0.00 |
  | episodes counted | 2,130 | 623 | 220 | 242 | 16 | 17 | 60 | 20 | 11 |
  | `uniform_all_fixed` (128 steps) | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.63 | 0.99 | 0.60 | 0.08 |
  | episodes counted | 12,469 | 5,383 | 3,662 | 5,633 | 2,071 | 553 | 2,263 | 606 | 480 |

  The fixed run succeeds more on every hard arm despite the much shorter limit (60% on 15x15 mid and 8%
  on 15x15 long, vs 0% and 0% with up to 900 steps), and gets 20-40x more counted episodes on them. The old
  run's hard-arm figures rest on 11-20 episodes each. Eval on arm 8 (0.25) is higher than training (0.08)
  because eval allows 900 steps, not 128. Episodes are also much shorter (mean length 364 -> 30 in the first
  quarter, 316 -> 25 in the last), hence 9x more finished episodes overall.
- PPO health, `uniform_all_fixed` by quarter: entropy 0.67 / 0.26 / 0.21 / 0.19 (old run: 1.19 -> 0.95);
  approx_kl mean 0.012 / 0.011 / 0.007 / 0.003, max 0.077; clipfrac 0.13 -> 0.03; value_loss 0.002-0.003.
  Explained variance -0.7 / -1.4 / -1.4 / -1.4 on average, but by arm it is +0.52 to +0.70 on arms 4-8 and
  -2.7 to -5.5 on arms 0-3: those arms are solved near-optimally, the returns barely vary, and the ratio is
  dominated by noise (same artefact as the arm-0 overfit check). `scratch_arm8_fixed`: entropy 0.84 / 0.68 /
  1.01 / 0.99 (it collapses, then recovers: no goal reward ever, only shaping), approx_kl <= 0.036,
  explained variance 0.32-0.60.
- SPS with all three on: ~1,570 median (`uniform_all_fixed`), ~1,520 (`scratch_arm8_fixed`), vs ~1,910 before.
**Explanation:** (sure the combination works; not sure which part does what)
- All three changes were switched on together, so their individual effects are **not separated**. An
  ablation (one switch at a time) would be needed to say which one matters.
- reset_each_update also changes the task: training episodes are capped at 128 steps (one rollout), far
  below T_max, and a "cut" counts as a failure. batch_success, and so the teacher's reward, now means
  "solved within 128 steps on this update", not "solved within T_max".
- Shaping hands the agent the true BFS distance to the goal, directly, at every training step. The agent
  sees the whole maze, so the distance could in principle be worked out from the observation, but the
  shaping gives it for free instead of the agent having to learn it from the sparse goal reward. It's
  potential-based, so the optimal policy is unchanged (Ng et al. 1999), but it is a strong hint, and the
  results are "PPO with the goal distance given during training", not plain sparse-reward PPO. Evaluation and every success / teacher statistic stay unshaped. With gamma < 1, a wall bump
  (no move) earns a small positive F = coef * d * (1 - gamma); harmless here but worth knowing.
- The egocentric view (29x29, agent at the centre) uses a stride-2 second conv (29 -> 15) so the last conv
  and the Linear layer keep the default network's size.
**Change made:** three PPOConfig switches, all **off by default**: `reset_each_update`, `shaping_coef`,
`egocentric` (and `--reset-each-update`, `--shaping-coef`, `--egocentric` in sanity_train). With them off,
results are bit-identical to a93d6b3 (tested). Using them in the real runs needs a spec change on `main`
agreed with Person B (§5 observation, §6 reward, §7 episode boundaries, §12 config, §15 batch_success).

### 2026-12-13: Sanity runs: PPO learns 7x7 but not 11x11 / 15x15; from-scratch arm 8 never succeeds
**Who:** Person A
**Run config:** `python -m student.sanity_train --arms 0 1 2 3 4 5 6 7 8 --total-steps 2000000 --name uniform_all`
and `python -m student.sanity_train --arms 8 --total-steps 2000000 --name scratch_arm8` (seed 0, PPOConfig
defaults, MPS, 1,954 updates each), commit a93d6b3. CSVs: `results/student_debug/{uniform_all,scratch_arm8}.csv`.
**Expected:** `uniform_all` climbs on every arm, clearly above the random policy on the hard ones.
`scratch_arm8` learns slowly or not at all (sparse reward), which is the case for a curriculum.
**What happened:** eval success (20 held-out mazes per arm), against the random policy from the
milestone 2 entry:

| arm (size / bin) | random | uniform_all @100 | @1000 | @1954 | scratch_arm8 @1954 |
|---|---|---|---|---|---|
| 0 (7 short) | 0.98 | 1.00 | 1.00 | 1.00 | 0.45 |
| 1 (7 mid) | 0.56 | 0.75 | 0.95 | 1.00 | 0.00 |
| 2 (7 long) | 0.34 | 0.40 | 0.65 | 0.90 | 0.00 |
| 3 (11 short) | 0.90 | 1.00 | 0.75 | 1.00 | 0.20 |
| 4 (11 mid) | 0.32 | 0.30 | 0.15 | 0.30 | 0.00 |
| 5 (11 long) | 0.04 | 0.05 | 0.00 | 0.00 | 0.00 |
| 6 (15 short) | 0.77 | 0.60 | 0.65 | 0.65 | 0.15 |
| 7 (15 mid) | 0.13 | 0.05 | 0.00 | 0.00 | 0.00 |
| 8 (15 long) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

`uniform_all` solves 7x7 but on 11x11 and 15x15 ends at or *below* random. `scratch_arm8` never finishes a
single arm-8 training episode (frac_timeout 1.00, mean_return 0.000 in all four quarters) and ends worse
than random everywhere.
**Diagnostics:** `uniform_all` by quarter of training: batch_success NaN 0.67 / 0.62 / 0.66 / 0.64,
timeout share of finished episodes (pooled: timeouts / finished episodes in the quarter, all arms)
0.36 / 0.23 / 0.19 / 0.16; 21% over the whole run (2,796 of 13,097 finished episodes, where each update's
timeouts are frac_timeout x n_finished_all). The unweighted mean of the per-update frac_timeout, 0.51 /
0.47 / 0.43 / 0.43, is much higher because updates that finish only one or two (timed-out) episodes count
as much as updates that finish fifty; mean_ep_len 364 / 305 / 300 / 316, mean_return 0.37 / 0.44 /
0.49 / 0.51, entropy 1.19 / 1.02 / 0.97 / 0.95. approx_kl stays under ~0.035 throughout and SPS ~1,900, so
the PPO updates are stable; the problem is what the agent learns, not divergence. `scratch_arm8`: batch_success
NaN 0.86 in every quarter, entropy 1.14 -> 0.95 with zero reward (the entropy drop comes from the
value/advantage noise alone).
**Explanation:** (fairly sure about the first two, less about the third)
1. Big mazes are a sparse-reward exploration problem: random success is 0.00-0.13 on arms 5, 7, 8, so PPO
   rarely sees a reward there, and 2M steps shared across 9 arms isn't enough to bootstrap from 7x7.
2. The locked-arm problem (entry below) did *not* fade: NaN stays ~0.65 for the whole run, and 21% of
   all finished episodes (pooled, see above) are timeouts. These are the longest episodes (484 or 900
   steps), so their share of training steps is much larger than 21%: envs locked in timing-out big-maze
   episodes eat a large share of the training data with zero reward.
3. The policy may not transfer from 7x7 to bigger mazes: the CNN has no pooling and a 15x15-specific
   Linear layer, and small mazes sit in the top-left corner of the padded 15x15 observation.
**Change made:** none yet. This blocks the 9 real runs: if no teacher can get the student past random on
11x11/15x15, the teacher comparison has nothing to show on the hard arms. Options to decide with Person B
before changing anything (all apply to every teacher; §12 or §7 changes go through `main`): fix the
locked-arm problem first (reset at update boundaries), then re-run `uniform_all`; a shaped or less sparse
reward; more steps; or a different network (to be discussed with numbers first, per the milestone 2 brief).

### 2026-12-12: Most updates give no batch_success: the chosen arm often isn't what gets played
**Who:** Person A (affects Person B and spec §7/§15; needs a joint decision on `main`)
**Run config:** `python run.py --teacher uniform --student ppo --seed 0 --total-steps 20000`, and
`python -m student.sanity_train --arms 0 1 2 3 4 5 6 7 8 --total-steps 153600` (150 updates, uniform arms),
commit c3ef1e0 + uncommitted milestone 2.
**Expected:** most updates finish some episodes on the chosen arm, giving the teacher a reward.
**What happened:** in the run.py check, 18 of 20 updates had n_finished = 0 (batch_success NaN, no
teacher update). Over 150 uniform updates, 70% were NaN, with no downward trend (0.70 / 0.64 / 0.80 per
50-update block). By chosen arm: 0.33 (arm 0) ... 0.94 / 0.90 (arms 7 / 8).
**Diagnostics:** mean n_finished (chosen arm) 1.49 vs n_finished_other 2.14 per update: more finished
episodes come from *earlier* choices than from the current one. In the run.py check, update 1 picked
arm 7 and all 8 envs stayed in arm-7 episodes until update 8.
**Explanation:** (sure) spec §7 lets running episodes finish. An untrained policy runs a 15x15 episode for
up to 900 steps = 7 updates, so one pick of a big arm locks the envs into that arm for several updates.
The teacher's later choices are then mostly not played, and the arm it gets credit for finishing isn't the one
the student was trained on. This should shrink as the policy gets faster, but at 150 updates it hasn't.
**Change made:** none, kept as a finding. Possible fixes (spec change on `main`, agree with Person B):
reset all envs at each update boundary (cut running episodes as truncations); or give the teacher credit per
finished episode, by start arm, whenever it finishes. Re-check the rate in the `uniform_all` sanity run.

### 2026-12-12: Milestone 2 overfit check (arm 0 only): passes, near-optimal by ~50 updates
**Who:** Person A
**Run config:** `python -m student.sanity_train --arms 0 --total-steps 200000 --name overfit_arm0`
(seed 0, PPOConfig defaults, MPS device, 196 updates), commit c3ef1e0 + uncommitted milestone 2.
CSV: `results/student_debug/overfit_arm0.csv`.
**Expected:** arm-0 success climbs above about 0.9.
**What happened:** passes, but success is not the evidence: a random policy already succeeds 98% on
arm 0 (milestone 2 random-policy check: arm 0 success 0.98, mean length 43 vs optimal ~4). The real
evidence is return and episode length, which reach optimal:

| updates | batch_success | mean_return | mean_ep_len | entropy | approx_kl | clipfrac | expl. var. | value_loss |
|---|---|---|---|---|---|---|---|---|
| 1-10 | 0.981 | 0.897 | 22.0 | 1.177 | 0.0086 | 0.119 | 0.30 | 0.024 |
| 41-50 | 1.000 | 0.980 | 4.27 | 0.188 | 0.0075 | 0.057 | -0.31 | 0.0015 |
| 187-196 | 1.000 | 0.981 | 4.17 | 0.048 | 0.0049 | 0.024 | 0.03 | 0.0008 |

Optimal on arm 0 is about 4.0 steps / return 0.982. frac_timeout 0 after update ~20. SPS 1,874.
Eval at update 196: [1.0, 0.30, 0.0, 0.70, 0.10, 0.0, 0.50, 0.0, 0.0].
**Diagnostics:** approx_kl stays under 0.025 and clipfrac falls steadily: stable updates. Explained
variance drops to around 0 once solved: returns all sit near 0.98, so there is almost no variance left to
explain (value_loss ~1e-3). That's an artefact of a solved task, not a broken critic.
**Explanation:** PPO + CNN works end to end. Side finding for the report: specialising on arm 0 makes
the policy *worse than random* on other arms (arm 3: 0.70 vs random 0.90; arm 6: 0.50 vs 0.77;
arm 1: 0.30 vs 0.56), because entropy collapses to ~0.05 on one maze type.
**Change made:** none.

### 2026-12-12: Milestone 2 surprises and changes
**Who:** Person A
**Run config:** benchmarks on an Apple M5 (10 cores), torch 2.15, PPOConfig defaults.
**Expected:** >= 1,000 SPS on CPU with `torch.set_num_threads(1)`.
**What happened:**
- CPU is too slow: 462 SPS with 1 thread, 658 with 4 (about 50 min per 2M-step run). The PPO update
  takes ~90% of the time; env stepping ~3 ms per 1,024-step rollout. The two 64-channel 3x3 convs take
  ~85% of each minibatch step (25 + 45 ms of 83 ms). channels_last and torch.compile gave no gain.
- The Apple GPU (MPS) gives 1,918 SPS (~17 min per run) with the same network and hyperparameters, and
  one evaluate() takes 2.5 s (vs 6.9 s CPU). Same-seed runs gave identical numbers on MPS.
- A random policy already solves arm 0 98% of the time, and random-policy difficulty is not monotonic in
  arm number: success 0.98 / 0.56 / 0.34 (7x7), 0.90 / 0.32 / 0.04 (11x11), 0.77 / 0.13 / 0.00 (15x15).
  "Short" on a bigger maze is easier than "medium" on a smaller one for an untrained agent.
**Diagnostics:** see the numbers above.
**Explanation:** convolution backward passes on 15x15x64 maps dominate, and the CPU can't keep up.
**Change made:** the student defaults to `device="auto"` (MPS if available, else CPU), with
`torch.set_num_threads(4)` (fastest on CPU, and faster evaluation on MPS). This departs from the spec's
"trains on a CPU" (§2, §12); network and §12 hyperparameters unchanged. The learning test (test 8) and the
overfit check use mean return, not success, because arm-0 success is saturated at initialisation.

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

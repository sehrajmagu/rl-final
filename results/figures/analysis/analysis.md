# Why the teachers differ: analysis of the 18 runs

Made by `plots/analyse_results.py` from `results/{uniform,exp3,dlinucb}_seed{0..5}.csv`. Values are mean ± std over 6 seeds unless stated.

## Short answers

1. **Does D-LinUCB move to harder arms?** Yes, but only at the start: its difficulty index climbs from 1.41 in the first 100 updates to 2.13 after update 300, in every seed. After that there is no steady trend, and from the early to the late third the change isn't reliable (p = 0.14). The clearer pattern is that it cuts back on two solved arms (7x7 medium, 11x11 short) in favour of unsolved ones. EXP3 and uniform don't move.
2. **Why does EXP3 stay near uniform?** The rewards it sees barely differ between arms, so its weights move no more than sampling noise alone would move them. A small gamma / K isn't the root cause.
3. **How strong is the D-LinUCB result?** Suggestive, not conclusive: +0.058 on 15x15, p = 0.044 before correction, 0.089 after Holm.
4. **Is learning progress a useful reward?** Only weakly: its correlation with the next change in eval success is +0.10.

## 1. Arm choice over time

Figures: `arm_choice_thirds.png`, `difficulty_index.png`. Thirds are equal by update (651 or 652 updates each).

**Share of updates per arm** (mean over seeds)

| teacher | third | 0 (7x7 short) | 1 (7x7 medium) | 2 (7x7 long) | 3 (11x11 short) | 4 (11x11 medium) | 5 (11x11 long) | 6 (15x15 short) | 7 (15x15 medium) | 8 (15x15 long) |
|---|---|---|---|---|---|---|---|---|---|---|
| Uniform | early | 11.3% | 10.5% | 11.1% | 10.9% | 11.3% | 10.6% | 11.2% | 11.1% | 11.9% |
| Uniform | middle | 11.0% | 11.9% | 10.5% | 11.5% | 11.2% | 11.3% | 10.5% | 11.5% | 10.5% |
| Uniform | late | 10.2% | 11.4% | 10.7% | 11.6% | 10.1% | 11.4% | 10.4% | 11.3% | 12.8% |
| EXP3 | early | 11.5% | 12.0% | 10.2% | 13.3% | 10.3% | 9.8% | 13.1% | 9.7% | 10.0% |
| EXP3 | middle | 10.7% | 12.7% | 10.2% | 12.9% | 8.9% | 10.0% | 13.1% | 12.0% | 9.4% |
| EXP3 | late | 13.9% | 11.9% | 9.8% | 13.2% | 10.0% | 8.1% | 11.0% | 12.2% | 9.9% |
| D-LinUCB | early | 12.1% | 10.3% | 10.7% | 10.5% | 9.6% | 15.5% | 10.2% | 15.3% | 5.7% |
| D-LinUCB | middle | 12.3% | 7.0% | 10.0% | 7.5% | 9.8% | 17.0% | 10.7% | 13.7% | 12.0% |
| D-LinUCB | late | 12.3% | 6.2% | 11.9% | 6.6% | 13.5% | 13.3% | 11.5% | 12.7% | 12.0% |

**Difficulty index** (size index + path index, 0 to 4; a uniform choice averages 2)

| teacher | early | middle | late | late - early | t-test p (change = 0) |
|---|---|---|---|---|---|
| Uniform | 2.02 ± 0.05 | 1.98 ± 0.07 | 2.05 ± 0.05 | 0.03 ± 0.08 | 0.340 |
| EXP3 | 1.91 ± 0.15 | 1.94 ± 0.17 | 1.87 ± 0.13 | -0.04 ± 0.15 | 0.528 |
| D-LinUCB | 1.97 ± 0.02 | 2.16 ± 0.09 | 2.13 ± 0.21 | 0.15 ± 0.22 | 0.143 |

**Share of updates on the four unsolved arms** (4, 5, 7, 8: uniform training ends at 0.85 or less; a uniform choice gives 44.4%)

| teacher | early | middle | late |
|---|---|---|---|
| Uniform | 0.449 ± 0.016 | 0.445 ± 0.026 | 0.456 ± 0.016 |
| EXP3 | 0.399 ± 0.048 | 0.403 ± 0.059 | 0.402 ± 0.062 |
| D-LinUCB | 0.462 ± 0.009 | 0.525 ± 0.029 | 0.516 ± 0.083 |

**Difficulty index at the start, by update** (the thirds above hide this)

| teacher | 1-100 | 101-200 | 201-300 | 301 on |
|---|---|---|---|---|
| Uniform | 2.04 ± 0.10 | 2.05 ± 0.07 | 2.00 ± 0.10 | 2.01 ± 0.04 |
| EXP3 | 2.01 ± 0.13 | 1.96 ± 0.14 | 1.92 ± 0.24 | 1.90 ± 0.14 |
| D-LinUCB | 1.41 ± 0.03 | 1.95 ± 0.08 | 2.16 ± 0.05 | 2.13 ± 0.06 |

- **D-LinUCB starts easy and climbs fast**: 1.41 in the first 100 updates, 2.13 after update 300. 6 of 6 seeds rise (paired t p = 6e-07). This comparison was chosen after seeing the plot.
- After that it only swings up and down, differently in each seed. From the early to the late third it rises by 0.15 on the 0-4 scale, and 5 of 6 seeds rise. With this much spread between seeds, that isn't a reliable trend.
- The index hides what it does do. Its share on 7x7 medium falls from 10.3% to 6.2%, and on 11x11 short from 10.5% to 6.6%. 15x15 long goes from 5.7% to 12.0%. It favours 11x11 long and 15x15 medium throughout.
- It isn't efficient, though: 7x7 short and 7x7 long are solved too, and still get 12.3% and 11.9% of the late updates.
- In the late third it spends 52% of updates on the unsolved arms, against 46% for uniform and 40% for EXP3.
- It doesn't practise 15x15 more overall: arms 6-8 get 34.6% of its updates, against 33.7% for uniform. A possible reading is that its 15x15 gain comes from a better mix (long paths on 11x11), but these runs can't prove the cause.
- **EXP3 and uniform** show no trend.

## 2. Why EXP3 stays near uniform

Figure: `exp3_probabilities.png`. EXP3's probabilities aren't logged, so they are replayed from the logged arms and rewards with the default settings.

**Replay check:** with the run's seed, the replayed teacher picks the logged arm in 11,724 of 11,724 updates, so the replay is exact. The lowest probability of any logged arm is 0.031.

| arm | sampled share | mean replayed probability | z | mean x on this arm | mean x, middle and late thirds |
|---|---|---|---|---|---|
| 0 (7x7 short) | 0.120 | 0.117 | +1.11 | 0.5213 | 0.5000 |
| 1 (7x7 medium) | 0.122 | 0.122 | -0.00 | 0.5210 | 0.5000 |
| 2 (7x7 long) | 0.101 | 0.104 | -0.99 | 0.5253 | 0.5008 |
| 3 (11x11 short) | 0.132 | 0.129 | +0.81 | 0.5194 | 0.5000 |
| 4 (11x11 medium) | 0.097 | 0.100 | -0.95 | 0.5255 | 0.5032 |
| 5 (11x11 long) | 0.093 | 0.095 | -0.81 | 0.5152 | 0.5145 |
| 6 (15x15 short) | 0.124 | 0.125 | -0.28 | 0.5205 | 0.5004 |
| 7 (15x15 medium) | 0.113 | 0.111 | +0.61 | 0.5129 | 0.5083 |
| 8 (15x15 long) | 0.098 | 0.097 | +0.33 | 0.5017 | 0.5021 |

**Probabilities at the last update** (uniform: 0.111)

| quantity | mean ± std |
|---|---|
| highest arm probability | 0.204 ± 0.035 |
| lowest arm probability | 0.056 ± 0.011 |
| KL from uniform (nats; the maximum possible is 2.197) | 0.075 ± 0.024 |
| KL from uniform if every reward were 0 (200 simulated runs) | 0.104 ± 0.052 |

**Rescaled reward x = (r + 1) / 2**

| updates | mean | std | 5th percentile | 95th percentile |
|---|---|---|---|---|
| all | 0.518 | 0.067 | 0.451 | 0.649 |
| early | 0.549 | 0.087 | 0.470 | 0.735 |
| middle | 0.505 | 0.047 | 0.436 | 0.594 |
| late | 0.501 | 0.047 | 0.439 | 0.587 |

Theory gamma = 0.0767, so gamma / K = 0.00853.

- **The weights do move, but no more than noise would move them.** EXP3 ends 0.075 nats from uniform. With identical rewards on every arm, sampling noise alone gives 0.104. So the learned preferences can't be told apart from noise.
- **x sits in a narrow band around 0.5: yes, and this is the main cause.** The 5-95% range is 0.45 to 0.65. What matters is the difference between arms, and the best and worst arm differ by only 0.024 in mean x.
- **gamma / K limits the total movement, but isn't the root cause.** Over 1,954 updates, a gap of 0.024 builds a log-weight difference of about 0.40. The sampling noise in that difference is about 0.83 (both at p = 1/9). A larger gamma would scale both by roughly the same factor, so EXP3 would move further from uniform without choosing better.
- A reward of 0 still becomes x = 0.5, so every pick raises that arm's weight even when nothing was learned. That is where the noise comes from.

## 3. Statistics on final eval success

**Seeds 3-5 were added after looking at the results for seeds 0-2.** The p-values assume the number of seeds was fixed in advance, so the 6-seed p-values are somewhat too optimistic.

**D-LinUCB - Uniform, final evaluation**

| arm | mean difference | 95% bootstrap CI | paired t p | Wilcoxon p | seeds with positive difference |
|---|---|---|---|---|---|
| 0 (7x7 short) | +0.000 | [+0.000, +0.000] | n/a | n/a | 0 of 6 |
| 1 (7x7 medium) | +0.000 | [+0.000, +0.000] | n/a | n/a | 0 of 6 |
| 2 (7x7 long) | +0.008 | [+0.000, +0.025] | 0.363 | 1.000 | 1 of 6 |
| 3 (11x11 short) | +0.000 | [+0.000, +0.000] | n/a | n/a | 0 of 6 |
| 4 (11x11 medium) | +0.067 | [+0.033, +0.092] | 0.010 | 0.062 | 5 of 6 |
| 5 (11x11 long) | +0.067 | [+0.008, +0.133] | 0.121 | 0.250 | 3 of 6 |
| 6 (15x15 short) | +0.033 | [+0.017, +0.050] | 0.025 | 0.125 | 4 of 6 |
| 7 (15x15 medium) | +0.067 | [+0.017, +0.117] | 0.062 | 0.125 | 4 of 6 |
| 8 (15x15 long) | +0.075 | [+0.008, +0.133] | 0.091 | 0.125 | 4 of 6 |
| **15x15 mean** | +0.058 | [+0.019, +0.097] | 0.044 | 0.125 | 4 of 6 |

**EXP3 - Uniform, final evaluation**

| arm | mean difference | 95% bootstrap CI | paired t p | Wilcoxon p | seeds with positive difference |
|---|---|---|---|---|---|
| 0 (7x7 short) | +0.000 | [+0.000, +0.000] | n/a | n/a | 0 of 6 |
| 1 (7x7 medium) | +0.000 | [+0.000, +0.000] | n/a | n/a | 0 of 6 |
| 2 (7x7 long) | +0.000 | [-0.025, +0.025] | 1.000 | 1.000 | 1 of 6 |
| 3 (11x11 short) | +0.000 | [+0.000, +0.000] | n/a | n/a | 0 of 6 |
| 4 (11x11 medium) | +0.000 | [-0.025, +0.025] | 1.000 | 1.000 | 1 of 6 |
| 5 (11x11 long) | -0.050 | [-0.117, -0.008] | 0.175 | 0.250 | 0 of 6 |
| 6 (15x15 short) | +0.008 | [-0.025, +0.042] | 0.695 | 1.000 | 3 of 6 |
| 7 (15x15 medium) | -0.008 | [-0.050, +0.033] | 0.741 | 1.000 | 2 of 6 |
| 8 (15x15 long) | -0.025 | [-0.075, +0.025] | 0.415 | 0.438 | 2 of 6 |
| **15x15 mean** | -0.008 | [-0.042, +0.025] | 0.681 | 0.812 | 2 of 6 |

n/a: every seed gives the same result for both teachers. Per-arm p-values are not corrected for the number of arms. Zero differences are dropped in the Wilcoxon test, and with 6 seeds its smallest possible p is 0.031.

**Holm correction for the two 15x15 comparisons**

| comparison | t-test p | Holm-adjusted | Wilcoxon p | Holm-adjusted  |
|---|---|---|---|---|
| D-LinUCB vs Uniform | 0.044 | 0.089 | 0.125 | 0.250 |
| EXP3 vs Uniform | 0.681 | 0.681 | 0.812 | 0.812 |

**15x15 result by seed group**

| comparison | seeds | mean difference | 95% bootstrap CI | paired t p | Wilcoxon p | seeds with positive difference |
|---|---|---|---|---|---|---|
| D-LinUCB - Uniform | 0-2 | +0.039 | [+0.000, +0.067] | 0.192 | 0.500 | 2 of 3 |
| D-LinUCB - Uniform | 3-5 | +0.078 | [+0.000, +0.133] | 0.192 | 0.500 | 2 of 3 |
| D-LinUCB - Uniform | 0-5 | +0.058 | [+0.019, +0.097] | 0.044 | 0.125 | 4 of 6 |
| EXP3 - Uniform | 0-2 | -0.011 | [-0.050, +0.050] | 0.754 | 1.000 | 1 of 3 |
| EXP3 - Uniform | 3-5 | -0.006 | [-0.050, +0.050] | 0.868 | 1.000 | 1 of 3 |
| EXP3 - Uniform | 0-5 | -0.008 | [-0.042, +0.025] | 0.681 | 0.812 | 2 of 6 |

With 3 seeds the CI and tests say very little; those rows only show the direction. The two D-LinUCB groups have the same p by coincidence: the differences for seeds 3-5 are exactly twice those for seeds 0-2.

**Area under the 15x15 learning curve** (trapezoid over evaluations, divided by the step range, so it is the average success over training)

| teacher | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | mean ± std |
|---|---|---|---|---|---|---|---|
| Uniform | 0.501 | 0.535 | 0.492 | 0.499 | 0.503 | 0.493 | 0.504 ± 0.016 |
| EXP3 | 0.477 | 0.495 | 0.474 | 0.522 | 0.498 | 0.507 | 0.496 ± 0.018 |
| D-LinUCB | 0.521 | 0.525 | 0.512 | 0.539 | 0.536 | 0.533 | 0.527 ± 0.010 |

| comparison | mean difference | 95% bootstrap CI | paired t p | Wilcoxon p | seeds with positive difference |
|---|---|---|---|---|---|
| D-LinUCB - Uniform | +0.024 | [+0.008, +0.036] | 0.029 | 0.062 | 5 of 6 |
| EXP3 - Uniform | -0.008 | [-0.026, +0.009] | 0.438 | 0.438 | 2 of 6 |

- **D-LinUCB is probably better than uniform, but the evidence is modest.** It is never worse on final 15x15 success: better on 4 seeds and tied on the other 2. The gain shows up in both seed groups and in the area under the curve.
- Against that, the t-test p is 0.089 after Holm, the Wilcoxon p is 0.125 (the lowest it can be with two tied seeds), and half the seeds were added later. The bootstrap CI excludes 0, but with only 6 pairs it is too narrow.
- **EXP3 is not different from uniform** on any measure here.

## 4. Is learning progress a useful reward?

Figure: `reward_vs_eval_change.png`. Each point is one run, one interval between evaluations (100 updates; the last is 54) and one arm. The reward is the sum of teacher_reward on that arm in the interval. *Next change* is eval success at the following evaluation minus this one. *Same-interval change* is an extra check: this evaluation minus the previous one.

**Spearman correlation with the summed reward**

| runs | next change | points | per run | runs with positive rho | same-interval change | per run  |
|---|---|---|---|---|---|---|
| all runs | +0.101 | 3,078 | 0.10 ± 0.08 | 16 of 18 | +0.209 | 0.21 ± 0.10 |
| Uniform | +0.130 | 1,026 | 0.13 ± 0.06 | 6 of 6 | +0.193 | 0.19 ± 0.14 |
| EXP3 | +0.140 | 1,026 | 0.14 ± 0.06 | 6 of 6 | +0.173 | 0.17 ± 0.04 |
| D-LinUCB | +0.040 | 1,026 | 0.04 ± 0.10 | 4 of 6 | +0.264 | 0.27 ± 0.08 |
| all runs, arms 4-8 only | +0.067 | 1,710 | 0.07 ± 0.08 | 15 of 18 | +0.199 | 0.20 ± 0.13 |
| all runs, after the first third | +0.025 | 2,106 | 0.03 ± 0.09 | 13 of 18 | +0.119 | 0.12 ± 0.12 |

No p-values: points from the same run aren't independent.

**Share of updates with teacher_reward <= 0**

| teacher | early | middle | late |
|---|---|---|---|
| Uniform | 0.29 ± 0.02 | 0.29 ± 0.03 | 0.28 ± 0.02 |
| EXP3 | 0.26 ± 0.05 | 0.27 ± 0.04 | 0.24 ± 0.04 |
| D-LinUCB | 0.25 ± 0.01 | 0.30 ± 0.02 | 0.25 ± 0.04 |

**Share of updates with |teacher_reward| < 0.01**

| teacher | early | middle | late |
|---|---|---|---|
| Uniform | 0.32 ± 0.02 | 0.49 ± 0.04 | 0.50 ± 0.03 |
| EXP3 | 0.32 ± 0.04 | 0.51 ± 0.07 | 0.55 ± 0.08 |
| D-LinUCB | 0.21 ± 0.03 | 0.43 ± 0.02 | 0.49 ± 0.06 |

- **The reward barely predicts the next eval gain** (+0.10), and after the first third the link is almost gone (+0.03). It fits the gain in the same interval a little better (+0.21): it describes progress already made more than progress to come.
- Part of the weakness is measurement noise: each eval point rests on 20 mazes, so one maze is 0.05.
- The summed reward on an arm is exactly 10 times the change in that arm's training EMA (checked against the CSVs to 5e-15). So it really does measure training progress; the weak part is the link from there to eval success.
- The share of rewards <= 0 understates how often the signal is empty. On a solved arm the EMA creeps towards 1 without reaching it, so the reward stays just above 0. The second table shows this.

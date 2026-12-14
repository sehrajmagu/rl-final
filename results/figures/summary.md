# Results: Uniform (6 seeds), EXP3 (6 seeds), D-LinUCB (6 seeds)

Held-out evaluation success, mean ± std over seeds. *Final* is the last evaluation; *last 5* is the mean of the last 5 evaluations.

| arm | Uniform final | Uniform last 5 | EXP3 final | EXP3 last 5 | D-LinUCB final | D-LinUCB last 5 |
|---|---|---|---|---|---|---|
| 0 (7x7 short) | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 (7x7 medium) | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 2 (7x7 long) | 0.99 ± 0.02 | 0.99 ± 0.02 | 0.99 ± 0.02 | 0.99 ± 0.02 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 3 (11x11 short) | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 4 (11x11 medium) | 0.85 ± 0.00 | 0.83 ± 0.02 | 0.85 ± 0.03 | 0.84 ± 0.03 | 0.92 ± 0.04 | 0.91 ± 0.04 |
| 5 (11x11 long) | 0.67 ± 0.05 | 0.63 ± 0.03 | 0.62 ± 0.05 | 0.63 ± 0.01 | 0.73 ± 0.06 | 0.71 ± 0.07 |
| 6 (15x15 short) | 0.94 ± 0.04 | 0.93 ± 0.03 | 0.95 ± 0.03 | 0.94 ± 0.03 | 0.97 ± 0.03 | 0.97 ± 0.02 |
| 7 (15x15 medium) | 0.62 ± 0.03 | 0.61 ± 0.03 | 0.62 ± 0.04 | 0.60 ± 0.02 | 0.69 ± 0.05 | 0.68 ± 0.05 |
| 8 (15x15 long) | 0.22 ± 0.04 | 0.20 ± 0.03 | 0.19 ± 0.04 | 0.19 ± 0.03 | 0.29 ± 0.07 | 0.27 ± 0.03 |
| **15x15 mean (6-8)** | 0.59 ± 0.03 | 0.58 ± 0.03 | 0.59 ± 0.03 | 0.57 ± 0.02 | 0.65 ± 0.04 | 0.64 ± 0.03 |

## Paired t-tests on final 15x15 success

Two-sided, paired by seed, not corrected for making two comparisons.

| comparison | seeds | mean difference | std of differences | t | p |
|---|---|---|---|---|---|
| D-LinUCB vs Uniform | 6 | +0.058 | 0.053 | 2.67 | 0.044 |
| EXP3 vs Uniform | 6 | -0.008 | 0.047 | -0.44 | 0.681 |

# Teacher prototype (before the shared spec)

These scripts are the first, standalone version of the teachers. They produced the
numbers marked [SIM] in `teacher/report/theory_section.tex`. They are **superseded** by
`teacher/exp3.py`, `teacher/linucb.py` and the shared `teacher/fake_student.py`, and
nothing in the project imports them.

The prototype differs from the spec in a few ways:
- it has its own simulator (logistic learning curves, no NaN batches);
- the evaluation blends into the context every 25 updates, rather than overwriting it every 100;
- EXP3 has an optional quantile reward scaling.

Run from this folder (needs numpy and matplotlib):

```bash
cd teacher/prototype
python experiments.py   # rewrites results/*.npz and results/summary.txt (about 1 min)
python plots.py         # writes figures/
```

`results/main.npz` is 22 MB. Regenerate it rather than committing it.

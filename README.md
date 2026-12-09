# PPO student + bandit teacher for maze curricula

A PPO **student** learns to solve grid mazes. A bandit **teacher** chooses which of 9 maze
difficulty arms the student trains on, once per PPO update. The teacher sees a 9-dim context
(the student's per-arm success rates) and is rewarded for learning progress. We compare three
teachers (uniform random, EXP3, D-LinUCB) over 3 seeds each, on a fixed budget of 2M
environment steps per run.

The full design, with the reason behind every decision, is in
[docs/shared-spec.md](docs/shared-spec.md).

| Arm | Maze size | Path length |
|-----|-----------|-------------|
| 0, 1, 2 | 7 x 7 | short, medium, long |
| 3, 4, 5 | 11 x 11 | short, medium, long |
| 6, 7, 8 | 15 x 15 | short, medium, long |

Headline metric: mean held-out success on arms 6 to 8 against environment steps.

## Layout

```
common/      shared constants, Teacher/Student interfaces, context tracker, CSV logger
student/     Person A: maze generator, gymnasium env, PPO student, evaluation
teacher/     Person B: uniform / EXP3 / D-LinUCB teachers, fake student, registry
run.py       the training loop connecting student, teacher, context and logger
plots/       plot_results.py: learning curves, arm-choice heatmap, reward drift
results/     one CSV per run (git-ignored)
docs/        shared-spec.md (the contract), struggles.md (training problems log)
tests/       interface and integration tests
```

## Setup

Python 3.10 or newer.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest
```

On Linux, install the CPU build of PyTorch first to avoid the large CUDA download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Running

```bash
# Smoke test with the fake student (seconds). Writes results/fake/uniform_seed0.csv
python run.py --teacher uniform --student fake --seed 0 --total-steps 20000

# A real run (once student/ is implemented). Writes results/exp3_seed0.csv
python run.py --teacher exp3 --student ppo --seed 0

# Spec §9 ablation: raw batch success as the teacher reward. Writes results/exp3-success_seed0.csv
python run.py --teacher exp3 --student ppo --seed 0 --teacher-reward success

# All 9 runs
for t in uniform exp3 dlinucb; do for s in 0 1 2; do
  python run.py --teacher $t --student ppo --seed $s
done; done

# Figures
python plots/plot_results.py --results-dir results --out-dir plots
```

`python run.py --help` lists every option.

## Branch workflow

- `main` holds the skeleton. It only receives merges from the two branches, or agreed
  changes to shared code (`common/`, `run.py`, `plots/`, `tests/`, `docs/shared-spec.md`)
  in a small separate PR.
- **Person A** works on the `student` branch and edits only `student/`.
  **Person B** works on the `teacher` branch and edits only `teacher/`.
- Each person opens a PR into `main` when their part passes the integration test
  (`pytest`; Person A also with `--student ppo` on a short run).
- Pull `main` into your branch often (`git pull origin main`). Because the folders are
  separate, merges should be conflict-free.
- Any change to an interface, constant or CSV column updates `docs/shared-spec.md`
  in the same commit.
- Log training problems in [docs/struggles.md](docs/struggles.md).

## What is implemented

| Part | State |
|------|-------|
| `common/` constants, interfaces, context tracker, CSV logger | done |
| `run.py` training loop and CLI | done |
| `teacher/uniform.py`, `teacher/fake_student.py`, `teacher/registry.py` | done |
| `teacher/exp3.py`, `teacher/linucb.py` | stubs (Person B) |
| `student/maze.py`, `env.py`, `ppo_student.py`, `evaluate.py` | stubs (Person A) |
| `plots/plot_results.py` | `load_runs` done, plots are stubs |

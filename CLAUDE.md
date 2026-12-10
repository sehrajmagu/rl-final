# CLAUDE.md

## Project
A PPO "student" learns to solve grid mazes. A bandit "teacher" chooses which of 9 maze
difficulty arms (3 sizes x 3 path-length bins) the student trains on, once per PPO update,
using a 9-dim context (the student's per-arm success rates) and a learning-progress reward.
We compare three teachers (uniform, EXP3, D-LinUCB) x 3 seeds.

`docs/shared-spec.md` is the source of truth for every interface, constant and CSV column.
Read it before changing anything.

## Ownership
- Person A edits only `student/` (maze, environment, PPO, evaluation), on the `student` branch.
- Person B edits only `teacher/` (teachers, fake student, registry), on the `teacher` branch.
- `common/`, `run.py`, `plots/`, `tests/` and `docs/shared-spec.md` change only on `main`,
  by agreement, in a small separate PR. If a task seems to need a change there, stop and
  say so instead of editing it on a person's branch.
- Exception: either person may add entries to `docs/struggles.md` and tests for their own
  folder (`tests/test_student_*.py` or `tests/test_teacher_*.py`).

## Rules
- Never commit yourself. The user makes every commit. When work is ready, say so and
  suggest a commit message instead.
- Never change an interface, constant or CSV column without updating
  `docs/shared-spec.md` in the same commit.
- Keep the code simple and readable: numpy plus PyTorch, and no extra frameworks
  (no Stable-Baselines, no RLlib, no Lightning, no Hydra). `tyro` is used for CLIs.
- Run `pytest` before every commit. It must pass.
- PPO hyperparameters are identical for every teacher (spec §12). If they change, they
  change for all teachers, and the change is logged in `docs/struggles.md`.
- Training struggles must be logged in `docs/struggles.md` using its template: run config,
  what was expected, what happened, diagnostics, and the explanation.

## Layout
- `common/`: constants, `Teacher` and `Student` interfaces, `ContextTracker`, `RunLogger`.
- `student/`: `make_maze`, `MazeEnv`, `PPOStudent`, `evaluate`.
- `teacher/`: `UniformTeacher`, `EXP3Teacher`, `DLinUCBTeacher`, `FakeStudent`, `make_teacher`.
- `run.py`: the training loop. `python run.py --teacher uniform --student fake --seed 0`.
- `results/{teacher}_seed{s}.csv`: one row per update. Fake-student runs go to `results/fake/`.
- `plots/plot_results.py`: figures from the CSVs.

## Commands
- Setup: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -e .`
- Tests: `pytest`
- Smoke run: `python run.py --teacher uniform --student fake --seed 0 --total-steps 20000`

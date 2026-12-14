"""Figures and summary table from results/*.csv (spec §11, §13). Shared: agree on changes on `main`.

    python plots/plot_results.py

Reads {teacher}_seed{s}.csv for the three main teachers (ablation runs such as
uniform-success_seed0.csv are skipped) and writes to results/figures/:
- learning_curves.png: 15x15 evaluation success (the headline metric) against env steps.
- arm_heatmap.png:     how often each teacher picked each arm.
- teacher_reward.png:  the teacher reward over time.
- summary.md:          success per arm per teacher, and paired t-tests against uniform.
- sanity_runs.png:     the student-only sanity runs before and after the big-maze fixes
                       (results/student_debug/, docs/struggles.md 2026-12-13), against a random policy.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from common.constants import HARD_ARMS, N_ACTIONS, N_ARMS, PATH_BINS, SIZES, arm_to_size_path
from student.evaluate import evaluate

# Fixed order and colour per teacher, the same as in teacher/plot_runs.py.
TEACHERS = {"uniform": "Uniform", "exp3": "EXP3", "dlinucb": "D-LinUCB"}
COLOURS = {"uniform": "#257de0", "exp3": "#f47230", "dlinucb": "#00b894"}
TEXT, TEXT_2 = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#0e3d7e"])

EVAL_COLUMNS = [f"eval_success_{a}" for a in range(N_ARMS)]
LAST_EVALS = 5
REWARD_BIN = 50  # updates averaged per point in the reward plot

# (panel title, run before the fixes, run with the fixes) in results/student_debug/
SANITY_PAIRS = (("Trained on all 9 arms, picked at random", "uniform_all", "uniform_all_fixed"),
                ("Trained on arm 8 only (15x15 long)", "scratch_arm8", "scratch_arm8_fixed"))
BEFORE, AFTER = "#b9a3ea", "#5b3cc4"  # not a teacher colour: these runs have no teacher
RANDOM_REPEATS = 20


def load_runs(results_dir: Path) -> pd.DataFrame:
    """The main teachers' run CSVs in one frame, with `teacher`, `seed` and `hard` columns.

    `hard` is the headline metric: mean evaluation success on the 15x15 arms.
    """
    frames = []
    for path in sorted(Path(results_dir).glob("*_seed*.csv")):
        name, seed = path.stem.rsplit("_seed", 1)
        if name in TEACHERS:
            frames.append(pd.read_csv(path).assign(teacher=name, seed=int(seed)))
    if not frames:
        raise FileNotFoundError(f"no {{teacher}}_seed*.csv files in {results_dir}")
    runs = pd.concat(frames, ignore_index=True)
    runs["hard"] = runs[[f"eval_success_{a}" for a in HARD_ARMS]].mean(axis=1)
    return runs


def teachers_in(runs: pd.DataFrame) -> list[str]:
    return [t for t in TEACHERS if t in set(runs["teacher"])]


# --- figures ----------------------------------------------------------------------------

def _style(ax) -> None:
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=8)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def _mean_std(ax, per_seed: pd.DataFrame, teacher: str) -> None:
    """Mean line and ±1 std band over seeds. per_seed: index = env steps (millions), one column per seed."""
    mean, std = per_seed.mean(axis=1), per_seed.std(axis=1, ddof=1)
    ax.fill_between(mean.index, mean - std, mean + std, color=COLOURS[teacher], alpha=0.15, linewidth=0)
    ax.plot(mean.index, mean, color=COLOURS[teacher], linewidth=2, label=TEACHERS[teacher])


def plot_learning_curves(runs: pd.DataFrame, out_dir: Path) -> None:
    """Headline (§11): mean eval success on arms 6-8 vs env_steps, mean ± std over seeds."""
    evals = runs.dropna(subset=EVAL_COLUMNS)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for teacher in teachers_in(runs):
        g = evals[evals["teacher"] == teacher]
        _mean_std(ax, g.assign(m=g["env_steps"] / 1e6).pivot(index="m", columns="seed", values="hard"), teacher)
    _style(ax)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, None)
    ax.set_xlabel("Environment steps (millions)", color=TEXT_2)
    ax.set_ylabel("Evaluation success, 15x15 arms", color=TEXT_2)
    ax.set_title(f"15x15 success over training (mean ± std, {runs['seed'].nunique()} seeds)",
                 color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    _save(fig, out_dir / "learning_curves.png")


def plot_arm_heatmap(runs: pd.DataFrame, out_dir: Path) -> None:
    """Share of updates each teacher spent on each arm (mean over seeds), as the 3 x 3 size x path grid."""
    teachers = teachers_in(runs)
    share = {t: np.bincount(runs.loc[runs["teacher"] == t, "arm"], minlength=N_ARMS)
             / (runs["teacher"] == t).sum() for t in teachers}
    vmax = max(s.max() for s in share.values())
    fig, axes = plt.subplots(1, len(teachers), figsize=(3.4 * len(teachers) + 1, 3.6),
                             squeeze=False, layout="constrained")
    for ax, teacher in zip(axes[0], teachers):
        grid = share[teacher].reshape(len(SIZES), len(PATH_BINS))  # arm = 3 * size_idx + path_idx
        image = ax.imshow(grid, cmap=BLUES, vmin=0, vmax=vmax)
        for arm in range(N_ARMS):
            s, p = arm_to_size_path(arm)
            ax.text(p, s, f"{grid[s, p]:.1%}", ha="center", va="center", fontsize=10,
                    color="white" if grid[s, p] > 0.7 * vmax else TEXT)
        ax.set_xticks(range(len(PATH_BINS)), PATH_BINS)
        ax.set_yticks(range(len(SIZES)), [f"{n}x{n}" for n in SIZES])
        ax.set_xticks(np.arange(0.5, len(PATH_BINS) - 1), minor=True)
        ax.set_yticks(np.arange(0.5, len(SIZES) - 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, colors=TEXT_2)
        ax.spines[:].set_visible(False)
        ax.set_title(TEACHERS[teacher], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Path length", color=TEXT_2)
    axes[0, 0].set_ylabel("Maze size", color=TEXT_2)
    bar = fig.colorbar(image, ax=axes[0].tolist(), format=PercentFormatter(1, decimals=0), shrink=0.85)
    bar.set_label("Share of updates", color=TEXT_2)
    bar.ax.tick_params(colors=TEXT_2, labelsize=8)
    bar.outline.set_visible(False)
    _save(fig, out_dir / "arm_heatmap.png")


def plot_reward_drift(runs: pd.DataFrame, out_dir: Path) -> None:
    """Teacher reward (signed learning progress, §9) over time, averaged over REWARD_BIN updates."""
    teachers = teachers_in(runs)
    fig, axes = plt.subplots(1, len(teachers), figsize=(3.6 * len(teachers), 3.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, teacher in zip(axes[0], teachers):
        g = runs[runs["teacher"] == teacher]
        # The few updates left over at the end join the last full bin: alone they'd be a noisy point.
        last_bin = max(g["update"].max() // REWARD_BIN - 1, 0)
        bins = ((g["update"] - 1) // REWARD_BIN).clip(upper=last_bin)
        g = g.assign(m=g["env_steps"].groupby(bins).transform("mean") / 1e6)
        ax.axhline(0, color="#8c8c8c", linewidth=1)
        _mean_std(ax, g.pivot_table(index="m", columns="seed", values="teacher_reward"), teacher)
        _style(ax)
        ax.set_xlim(0, None)
        ax.set_title(TEACHERS[teacher], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Environment steps (millions)", color=TEXT_2)
    axes[0, 0].set_ylabel("Teacher reward", color=TEXT_2)
    fig.suptitle(f"Teacher reward (learning progress), {REWARD_BIN}-update means, "
                 f"mean ± std over {runs['seed'].nunique()} seeds", color=TEXT, fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir / "teacher_reward.png")


class RandomPolicy:
    """Uniform random actions, with the `act` method that evaluate() needs."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def act(self, obs_batch: np.ndarray, generator) -> np.ndarray:
        return self.rng.integers(N_ACTIONS, size=len(obs_batch))


def plot_sanity_runs(debug_dir: Path, out_dir: Path) -> None:
    """Final eval success per arm, before and after the fixes, with the random policy as a baseline.

    The baseline plays the same held-out mazes as the runs, averaged over RANDOM_REPEATS attempts.
    """
    paths = [debug_dir / f"{name}.csv" for _, *names in SANITY_PAIRS for name in names]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        print(f"skipped sanity_runs.png: {', '.join(missing)} not in {debug_dir}")
        return
    baseline = np.mean([evaluate(RandomPolicy(seed)) for seed in range(RANDOM_REPEATS)], axis=0)
    print("random policy per arm:", baseline.round(2).tolist())

    x, width = np.arange(N_ARMS), 0.38
    fig, axes = plt.subplots(len(SANITY_PAIRS), 1, figsize=(9, 6.5), sharex=True, sharey=True)
    for ax, (title, *names) in zip(axes, SANITY_PAIRS):
        for name, side, colour, label in zip(names, (-1, 1), (BEFORE, AFTER), ("Before fixes", "With fixes")):
            final = pd.read_csv(debug_dir / f"{name}.csv").dropna(subset=EVAL_COLUMNS)[EVAL_COLUMNS].iloc[-1]
            centres = x + side * (width + 0.02) / 2
            ax.bar(centres, final, width, color=colour, label=label)
            for c, v, base in zip(centres, final, baseline):
                y = base + 0.02 if v <= base < v + 0.09 else v + 0.02  # keep clear of the baseline
                ax.text(c, y, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
        ax.hlines(baseline, x - 0.44, x + 0.44, color=TEXT, linewidth=1.5, linestyle=(0, (3, 1.5)),
                  label="Random policy", zorder=3)
        _style(ax)
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("Final eval success", color=TEXT_2)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    axes[-1].set_xticks(x, [f"{a}\n{SIZES[s]}x{SIZES[s]}\n{PATH_BINS[p]}"
                            for a in range(N_ARMS) for s, p in [arm_to_size_path(a)]])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Student sanity runs, 2M steps (1 seed, 20 held-out mazes per arm)", color=TEXT, fontsize=11)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_dir / "sanity_runs.png")


# --- summary table ----------------------------------------------------------------------

def t_two_sided_p(t: float, df: int) -> float:
    """Two-sided p-value of Student's t, by integrating the density from 0 to |t| (no scipy here)."""
    x = np.linspace(0.0, abs(t), 100_001)
    log_c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    y = np.exp(log_c - (df + 1) / 2 * np.log1p(x ** 2 / df))
    return max(0.0, 1.0 - 2.0 * float(np.sum((y[1:] + y[:-1]) / 2) * (x[1] - x[0])))


def paired_t_test(a: pd.Series, b: pd.Series) -> dict:
    """Paired t-test of a - b, matched on the index (seed)."""
    diff = (a - b).dropna()
    n, mean, sd = len(diff), float(diff.mean()), float(diff.std(ddof=1))
    if n < 2 or sd == 0:
        return {"n": n, "diff": mean, "sd": sd, "t": float("nan"), "p": float("nan")}
    t = mean / (sd / math.sqrt(n))
    return {"n": n, "diff": mean, "sd": sd, "t": t, "p": t_two_sided_p(t, n - 1)}


def write_summary(runs: pd.DataFrame, out_dir: Path) -> str:
    teachers = teachers_in(runs)
    columns = [*EVAL_COLUMNS, "hard"]
    evals = runs.dropna(subset=EVAL_COLUMNS).sort_values("update").groupby(["teacher", "seed"])
    final = evals[columns].last()
    last = evals[[*columns]].apply(lambda g: g.tail(LAST_EVALS).mean())

    labels = [f"{a} ({SIZES[s]}x{SIZES[s]} {PATH_BINS[p]})"
              for a in range(N_ARMS) for s, p in [arm_to_size_path(a)]] + ["**15x15 mean (6-8)**"]
    lines = [
        f"# Results: {', '.join(f'{TEACHERS[t]} ({len(final.loc[t])} seeds)' for t in teachers)}",
        "",
        "Held-out evaluation success, mean ± std over seeds. *Final* is the last evaluation; "
        f"*last {LAST_EVALS}* is the mean of the last {LAST_EVALS} evaluations.",
        "",
        "| arm | " + " | ".join(f"{TEACHERS[t]} final | {TEACHERS[t]} last {LAST_EVALS}" for t in teachers) + " |",
        "|---" * (1 + 2 * len(teachers)) + "|",
    ]
    for label, column in zip(labels, columns):
        cells = [f"{x.loc[t, column].mean():.2f} ± {x.loc[t, column].std(ddof=1):.2f}"
                 for t in teachers for x in (final, last)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += ["", "## Paired t-tests on final 15x15 success", "",
              "Two-sided, paired by seed, not corrected for making two comparisons.", "",
              "| comparison | seeds | mean difference | std of differences | t | p |", "|---|---|---|---|---|---|"]
    for teacher in ("dlinucb", "exp3"):
        if teacher in teachers and "uniform" in teachers:
            r = paired_t_test(final.loc[teacher, "hard"], final.loc["uniform", "hard"])
            lines.append(f"| {TEACHERS[teacher]} vs Uniform | {r['n']} | {r['diff']:+.3f} | {r['sd']:.3f} "
                         f"| {r['t']:.2f} | {r['p']:.3f} |")
    text = "\n".join(lines) + "\n"
    path = out_dir / "summary.md"
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}\n\n{text}")
    return text


@dataclass
class Args:
    results_dir: Path = Path("results")
    out_dir: Path = Path("results/figures")
    debug_dir: Path = Path("results/student_debug")


def main(args: Args) -> None:
    runs = load_runs(args.results_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(runs, args.out_dir)
    plot_arm_heatmap(runs, args.out_dir)
    plot_reward_drift(runs, args.out_dir)
    plot_sanity_runs(args.debug_dir, args.out_dir)
    write_summary(runs, args.out_dir)


if __name__ == "__main__":
    main(tyro.cli(Args))

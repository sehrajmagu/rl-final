"""Quick look at run CSVs: evaluation success over training, one line per teacher (Person B).

    python -m teacher.plot_runs                      # reads results/fake/
    python -m teacher.plot_runs --results-dir results

Writes two figures to <results-dir>/figures/:
- hard_arms.png: mean evaluation success on the 15x15 arms (the headline metric, spec §11).
- per_arm.png:   the same for each of the 9 arms, laid out as the 3 x 3 size x path grid.
Lines are the mean over seeds; the shaded band spans the lowest to highest seed.
This is a working tool for the teacher side; the report figures belong in plots/ (shared).
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tyro

from common.constants import HARD_ARMS, N_ARMS, PATH_BINS, SIZES, size_path_to_arm

# Fixed colour per teacher (categorical slots 1-3), so a teacher keeps its colour in every figure.
COLOURS = {"uniform": "#257de0", "exp3": "#f47230", "dlinucb": "#00b894"}
LABELS = {"uniform": "Uniform", "exp3": "EXP3", "dlinucb": "D-LinUCB"}
TEXT, TEXT_2 = "#191919", "#666666"


def load_evals(results_dir: Path) -> pd.DataFrame:
    """Evaluation rows of every *_seed*.csv, with `teacher` and `seed` columns."""
    frames = []
    for path in sorted(Path(results_dir).glob("*_seed*.csv")):
        teacher, seed = path.stem.rsplit("_seed", 1)
        df = pd.read_csv(path).dropna(subset=["eval_success_0"])
        frames.append(df.assign(teacher=teacher, seed=int(seed)))
    if not frames:
        raise FileNotFoundError(f"no *_seed*.csv files in {results_dir}")
    runs = pd.concat(frames, ignore_index=True)
    runs["hard"] = runs[[f"eval_success_{a}" for a in HARD_ARMS]].mean(axis=1)
    return runs


def _style(ax) -> None:
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=8)


def _draw(ax, runs: pd.DataFrame, column: str, label_ends: bool) -> None:
    """Mean over seeds per teacher, with a min-max band across seeds."""
    for teacher in [t for t in COLOURS if t in set(runs.teacher)]:
        g = runs[runs.teacher == teacher].groupby("update")[column]
        mean, lo, hi = g.mean(), g.min(), g.max()
        colour = COLOURS[teacher]
        ax.fill_between(mean.index, lo, hi, color=colour, alpha=0.15, linewidth=0)
        ax.plot(mean.index, mean, color=colour, linewidth=2, label=LABELS.get(teacher, teacher))
        if label_ends:
            ax.annotate(f"{LABELS.get(teacher, teacher)} {mean.iloc[-1]:.2f}",
                        (mean.index[-1], mean.iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)


def plot_hard_arms(runs: pd.DataFrame, out: Path) -> Path:
    n_seeds = runs.groupby("teacher").seed.nunique().max()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _draw(ax, runs, "hard", label_ends=True)
    _style(ax)
    ax.set_xlabel("PPO update", color=TEXT_2)
    ax.set_ylabel("Evaluation success, 15x15 arms", color=TEXT_2)
    ax.set_title(f"15x15 success over training (mean of {n_seeds} seeds, band = min to max)",
                 color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.margins(x=0)
    fig.tight_layout()
    fig.subplots_adjust(right=0.82)  # room for the end labels
    path = out / "hard_arms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_per_arm(runs: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(len(SIZES), len(PATH_BINS), figsize=(10, 8), sharex=True, sharey=True)
    for s, size in enumerate(SIZES):
        for p, path_bin in enumerate(PATH_BINS):
            arm = size_path_to_arm(s, p)
            ax = axes[s, p]
            _draw(ax, runs, f"eval_success_{arm}", label_ends=False)
            _style(ax)
            ax.set_title(f"arm {arm}: {size}x{size} {path_bin}", color=TEXT, fontsize=9, loc="left")
            if p == 0:
                ax.set_ylabel("Eval success", color=TEXT_2, fontsize=8)
            if s == len(SIZES) - 1:
                ax.set_xlabel("PPO update", color=TEXT_2, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out / "per_arm.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


@dataclass
class Args:
    results_dir: Path = Path("results/fake")
    """Folder with the run CSVs ({teacher}_seed{s}.csv)."""
    out_dir: Path | None = None
    """Where to write the figures. Defaults to <results-dir>/figures."""


def main(args: Args) -> list[Path]:
    runs = load_evals(args.results_dir)
    out = args.out_dir or args.results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_hard_arms(runs, out), plot_per_arm(runs, out)]
    for p in paths:
        print(f"wrote {p}")
    return paths


if __name__ == "__main__":
    main(tyro.cli(Args))

"""Plots from results/*.csv (spec §13). Shared: agree on changes on `main`.

    python plots/plot_results.py --results-dir results --out-dir plots
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import tyro


def load_runs(results_dir: Path) -> pd.DataFrame:
    """All run CSVs in one frame, with `teacher` and `seed` columns parsed from the file name."""
    frames = []
    for path in sorted(Path(results_dir).glob("*_seed*.csv")):
        name, seed = path.stem.rsplit("_seed", 1)
        frames.append(pd.read_csv(path).assign(teacher=name, seed=int(seed)))
    if not frames:
        raise FileNotFoundError(f"no *_seed*.csv files in {results_dir}")
    return pd.concat(frames, ignore_index=True)


def plot_learning_curves(runs: pd.DataFrame, out_dir: Path) -> None:
    """Headline (§11): mean eval success on arms 6-8 vs env_steps, mean and spread over seeds."""
    raise NotImplementedError


def plot_arm_heatmap(runs: pd.DataFrame, out_dir: Path) -> None:
    """Arm choices over time per teacher, arranged as the 3 x 3 size x path grid."""
    raise NotImplementedError


def plot_reward_drift(runs: pd.DataFrame, out_dir: Path) -> None:
    """Teacher reward and context entries over time, to show staleness and drift."""
    raise NotImplementedError


@dataclass
class Args:
    results_dir: Path = Path("results")
    out_dir: Path = Path("plots")


def main(args: Args) -> None:
    runs = load_runs(args.results_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(runs, args.out_dir)
    plot_arm_heatmap(runs, args.out_dir)
    plot_reward_drift(runs, args.out_dir)


if __name__ == "__main__":
    main(tyro.cli(Args))

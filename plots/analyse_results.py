"""Why the teachers differ: a deeper look at the 18 runs (6 seeds x 3 teachers). Analysis only.

    python plots/analyse_results.py

Reads results/{teacher}_seed{s}.csv and writes to results/figures/analysis/:
- arm_choice_thirds.png, difficulty_index.png: what each teacher picked, over time (section 1)
- exp3_probabilities.png:                      EXP3's arm probabilities, replayed (section 2)
- reward_vs_eval_change.png:                   does learning progress track eval gains (section 4)
- analysis.md:                                 every number, including the statistics (section 3)

The numbers in analysis.md are computed here. The sentences around them were written for these
18 runs, so reread them if the CSVs ever change.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro
from matplotlib.ticker import PercentFormatter
from scipy import stats

from common.constants import EMA_ALPHA, EVAL_EVERY, N_ARMS, PATH_BINS, SIZES, arm_to_size_path
from plot_results import BLUES, COLOURS, EVAL_COLUMNS, TEACHERS, TEXT, TEXT_2, _mean_std, _save, _style, load_runs
from teacher.exp3 import EXP3Teacher, theory_gamma

THIRDS = ("early", "middle", "late")
ROLLING = 100
START_WINDOWS = ("1-100", "101-200", "201-300", "301 on")
UNSOLVED = (4, 5, 7, 8)  # arms where uniform training ends at 0.85 eval success or less
COMPARISONS = (("dlinucb", "uniform"), ("exp3", "uniform"))
ARM_LABELS = [f"{a} ({SIZES[s]}x{SIZES[s]} {PATH_BINS[p]})" for a in range(N_ARMS) for s, p in [arm_to_size_path(a)]]


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def pm(values, digits: int = 2) -> str:
    """mean ± std over seeds."""
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def p_str(p: float) -> str:
    return "n/a" if np.isnan(p) else f"{p:.3f}"


def add_derived_columns(runs: pd.DataFrame) -> pd.DataFrame:
    last = runs.groupby(["teacher", "seed"])["update"].transform("max")
    return runs.assign(
        m=runs["env_steps"] / 1e6,
        third=np.minimum((runs["update"] - 1) * 3 // last, 2),
        difficulty=runs["arm"].map(lambda a: sum(arm_to_size_path(int(a)))),  # size_idx + path_idx, 0..4
    )


# --- 1. arm choice over time -------------------------------------------------------------

def arm_choice(runs: pd.DataFrame, out: Path) -> dict:
    # share[teacher][third, arm], mean over seeds
    share = {}
    for t in TEACHERS:
        g = runs[runs["teacher"] == t]
        share[t] = np.mean([[np.bincount(s.loc[s["third"] == k, "arm"], minlength=N_ARMS) / (s["third"] == k).sum()
                             for k in range(3)] for _, s in g.groupby("seed")], axis=0)
    vmax = max(s.max() for s in share.values())
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8.5), layout="constrained")
    for row, t in zip(axes, TEACHERS):
        for k, ax in enumerate(row):
            grid = share[t][k].reshape(3, 3)
            image = ax.imshow(grid, cmap=BLUES, vmin=0, vmax=vmax)
            for (s, p), v in np.ndenumerate(grid):
                ax.text(p, s, f"{v:.1%}", ha="center", va="center", fontsize=9,
                        color="white" if v > 0.7 * vmax else TEXT)
            ax.set_xticks(range(3), PATH_BINS)
            ax.set_yticks(range(3), [f"{n}x{n}" for n in SIZES])
            ax.set_xticks([0.5, 1.5], minor=True)
            ax.set_yticks([0.5, 1.5], minor=True)
            ax.grid(which="minor", color="white", linewidth=2)
            ax.tick_params(which="both", length=0, colors=TEXT_2, labelsize=8)
            ax.spines[:].set_visible(False)
            ax.set_title(f"{TEACHERS[t]}, {THIRDS[k]} third", color=TEXT, fontsize=10, loc="left")
    bar = fig.colorbar(image, ax=axes, format=PercentFormatter(1, decimals=0), shrink=0.6)
    bar.set_label("Share of updates (mean over seeds)", color=TEXT_2)
    bar.ax.tick_params(colors=TEXT_2, labelsize=8)
    bar.outline.set_visible(False)
    _save(fig, out / "arm_choice_thirds.png")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharex=True, sharey=True)
    for ax, t in zip(axes, TEACHERS):
        g = runs[runs["teacher"] == t].pivot(index="m", columns="seed", values="difficulty")
        ax.axhline(2, color="#8c8c8c", linewidth=1, linestyle="--")
        _mean_std(ax, g.rolling(ROLLING).mean().dropna(), t)
        _style(ax)
        ax.set_xlim(0, None)
        ax.set_title(TEACHERS[t], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Environment steps (millions)", color=TEXT_2)
    axes[0].set_ylabel("Difficulty index (0 to 4)", color=TEXT_2)
    fig.suptitle(f"Difficulty of the chosen arm (size index + path index), {ROLLING}-update rolling mean, "
                 "mean ± std over 6 seeds. Dashed: a uniform choice", color=TEXT, fontsize=10)
    fig.tight_layout()
    _save(fig, out / "difficulty_index.png")

    by_seed = runs.groupby(["teacher", "seed", "third"])["difficulty"].mean().unstack()
    change = by_seed[2] - by_seed[0]
    unsolved = runs.assign(u=runs["arm"].isin(UNSOLVED)).groupby(["teacher", "seed", "third"])["u"].mean().unstack()
    start = runs.assign(w=pd.cut(runs["update"], [0, 100, 200, 300, np.inf], labels=START_WINDOWS))
    start = start.groupby(["teacher", "seed", "w"], observed=True)["difficulty"].mean().unstack()
    return {"share": share, "unsolved": unsolved, "start": start, "by_seed": by_seed, "change": change,
            "p": {t: float(stats.ttest_1samp(change[t], 0).pvalue) for t in TEACHERS}}


# --- 2. EXP3 replay ----------------------------------------------------------------------

def replay_exp3(run: pd.DataFrame, seed: int) -> tuple[np.ndarray, int]:
    """probs() before every update, and how many logged arms the replayed choose() reproduces."""
    teacher = EXP3Teacher(seed=seed)  # run.py's defaults
    probs, matches = np.zeros((len(run), N_ARMS)), 0
    for i, (arm, reward) in enumerate(zip(run["arm"], run["teacher_reward"])):
        probs[i] = teacher.probs()
        matches += teacher.choose(None) == arm  # same seed, same draws: should be the logged arm
        if not np.isnan(reward):
            teacher.update(int(arm), None, float(reward))
    return probs, matches


def kl_from_uniform(p: np.ndarray) -> np.ndarray:
    return np.sum(p * np.log(p * N_ARMS), axis=-1)


def constant_reward_kl(n_updates: int, repeats: int) -> np.ndarray:
    """KL before every update if each arm always paid x = 0.5 (reward 0): the drift from sampling noise alone."""
    out = np.zeros((repeats, n_updates))
    for r in range(repeats):
        teacher = EXP3Teacher(seed=10_000 + r)
        for i in range(n_updates):
            out[r, i] = kl_from_uniform(teacher.probs())
            teacher.update(teacher.choose(None), None, 0.0)
    return out


def exp3(runs: pd.DataFrame, out: Path, repeats: int) -> dict:
    g = runs[runs["teacher"] == "exp3"]
    probs, matches, n = {}, 0, 0
    for seed, run in g.groupby("seed"):
        run = run.sort_values("update")
        probs[seed], k = replay_exp3(run, seed)
        matches, n = matches + k, n + len(run)
    steps = g[g["seed"] == g["seed"].min()]["m"].to_numpy()
    frame = lambda f: pd.DataFrame({s: f(p) for s, p in probs.items()}, index=steps)
    high, low, kl = frame(lambda p: p.max(1)), frame(lambda p: p.min(1)), frame(kl_from_uniform)
    null = constant_reward_kl(len(steps), repeats)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    _mean_std(axes[0], high, "exp3")
    _mean_std(axes[0], low, "exp3")
    axes[0].axhline(1 / N_ARMS, color="#8c8c8c", linewidth=1, linestyle="--")
    for series, name in ((high, "most likely arm"), (low, "least likely arm")):
        up = name.startswith("most")
        axes[0].annotate(name, (1.0, (series.mean(axis=1) + (1 if up else -1) * series.std(axis=1)).iloc[len(steps) // 2]),
                         xytext=(0, 8 if up else -8), textcoords="offset points", ha="center",
                         va="bottom" if up else "top", fontsize=9, color=TEXT)
    axes[0].set_ylim(0, 0.35)
    axes[0].set_ylabel("Arm probability", color=TEXT_2)
    axes[0].set_title("Highest and lowest arm probability (dashed: 1/9)", color=TEXT, fontsize=10, loc="left")
    _mean_std(axes[1], kl, "exp3")
    axes[1].plot(steps, null.mean(0), color=TEXT_2, linewidth=1.5, linestyle="--")
    axes[1].set_ylim(0, None)
    axes[1].set_ylabel("KL from uniform (nats)", color=TEXT_2)
    axes[1].set_title("KL from uniform (dashed: if every reward were 0)", color=TEXT, fontsize=10, loc="left")
    for ax in axes:
        _style(ax)
        ax.set_xlim(0, None)
        ax.set_xlabel("Environment steps (millions)", color=TEXT_2)
    fig.suptitle("EXP3 replayed from the logged arms and rewards, mean ± std over 6 seeds", color=TEXT, fontsize=10)
    fig.tight_layout()
    _save(fig, out / "exp3_probabilities.png")

    all_p = np.concatenate(list(probs.values()))
    arms = np.concatenate([g[g["seed"] == s].sort_values("update")["arm"] for s in probs])
    counts, expected = np.bincount(arms, minlength=N_ARMS), all_p.sum(0)
    x = (g["teacher_reward"] + 1) / 2
    return {
        "matches": matches, "n": n, "min_logged_p": all_p[np.arange(n), arms].min(),
        "sampled": counts / n, "replayed": expected / n,
        "z": (counts - expected) / np.sqrt((all_p * (1 - all_p)).sum(0)),
        "final_max": high.iloc[-1], "final_min": low.iloc[-1], "final_kl": kl.iloc[-1], "null_kl": null[:, -1],
        "x": x, "x_third": [x[g["third"] == k] for k in range(3)], "x_arm": x.groupby(g["arm"]).mean(),
        "x_arm_late": x[g["third"] > 0].groupby(g["arm"]).mean(), "updates": len(steps),
        "gamma": theory_gamma(),
    }


# --- 3. statistics -----------------------------------------------------------------------

def paired(a: pd.Series, b: pd.Series, n_boot: int = 10_000) -> dict:
    """Paired comparison a - b by seed. Tests that can't be computed (all differences equal) give NaN."""
    d = np.round((a - b).to_numpy(), 10)  # rounding makes tied differences exactly tied
    rng = np.random.default_rng(0)
    boot = d[rng.integers(len(d), size=(n_boot, len(d)))].mean(1)
    t = stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else np.nan
    # Exact signed-rank test over all 2^n sign flips; zero differences are dropped.
    w = stats.wilcoxon(d, method=stats.PermutationMethod()).pvalue if d.any() else np.nan
    return {"diff": d.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
            "t": float(t), "w": float(w), "positive": int((d > 0).sum()), "n": len(d)}


def holm(ps: list[float]) -> list[float]:
    order, out, worst = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = worst
    return out


def statistics(runs: pd.DataFrame) -> dict:
    evals = runs.dropna(subset=EVAL_COLUMNS).sort_values("update")
    groups = evals.groupby(["teacher", "seed"])
    final = groups[[*EVAL_COLUMNS, "hard"]].last()
    auc = groups[["env_steps", "hard"]].apply(
        lambda e: np.trapezoid(e["hard"], e["env_steps"]) / (e["env_steps"].max() - e["env_steps"].min()))
    hard = final["hard"]
    subsets = {"0-5": range(6), "0-2": range(3), "3-5": range(3, 6)}
    return {
        "final": final, "auc": auc,
        "arms": {(t, c): paired(final.loc[t, c], final.loc[u, c]) for t, u in COMPARISONS for c in final.columns},
        "subsets": {(t, name): paired(hard.loc[t].loc[list(s)], hard.loc[u].loc[list(s)])
                    for t, u in COMPARISONS for name, s in subsets.items()},
        "auc_tests": {t: paired(auc.loc[t], auc.loc[u]) for t, u in COMPARISONS},
    }


# --- 4. is learning progress a useful reward? ----------------------------------------------

def reward_vs_eval(runs: pd.DataFrame, out: Path) -> dict:
    rows = []
    for (t, seed), run in runs.groupby(["teacher", "seed"]):
        evals = run.dropna(subset=EVAL_COLUMNS).sort_values("update")
        ends, success = evals["update"].to_numpy(), evals[EVAL_COLUMNS].to_numpy()
        for k, end in enumerate(ends):
            start = ends[k - 1] if k else 0
            part = run[(run["update"] > start) & (run["update"] <= end)]
            reward = part.groupby("arm")["teacher_reward"].sum().reindex(range(N_ARMS), fill_value=0.0)
            picks = part["arm"].value_counts().reindex(range(N_ARMS), fill_value=0)
            for a in range(N_ARMS):
                rows.append({"teacher": t, "seed": seed, "interval": k, "arm": a, "reward": reward[a],
                             "picks": picks[a],
                             "next": success[k + 1, a] - success[k, a] if k + 1 < len(ends) else np.nan,
                             "same": success[k, a] - success[k - 1, a] if k else np.nan})
    data = pd.DataFrame(rows)

    def rho(d: pd.DataFrame, column: str) -> dict:
        d = d.dropna(subset=[column])
        per_run = [stats.spearmanr(r["reward"], r[column]).statistic for _, r in d.groupby(["teacher", "seed"])]
        return {"rho": stats.spearmanr(d["reward"], d[column]).statistic, "n": len(d), "per_run": per_run}

    unsolved = data[data["arm"].isin([4, 5, 6, 7, 8])]
    n_evals = data["interval"].max() + 1
    later = data[data["interval"] >= n_evals // 3]
    subsets = {"all runs": data, **{TEACHERS[t]: data[data["teacher"] == t] for t in TEACHERS},
               "all runs, arms 4-8 only": unsolved, "all runs, after the first third": later}
    result = {name: {c: rho(d, c) for c in ("next", "same")} for name, d in subsets.items()}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), sharex=True, sharey=True)
    for ax, t in zip(axes, TEACHERS):
        d = data[data["teacher"] == t].dropna(subset=["next"])
        ax.axhline(0, color="#8c8c8c", linewidth=1)
        ax.axvline(0, color="#8c8c8c", linewidth=1)
        ax.scatter(d["reward"], d["next"], s=12, color=COLOURS[t], alpha=0.3, linewidths=0)
        _style(ax)
        ax.set_title(f"{TEACHERS[t]}: Spearman {result[TEACHERS[t]]['next']['rho']:+.2f} (n = {len(d):,})",
                     color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Summed teacher reward in the interval", color=TEXT_2)
    axes[0].set_ylabel("Change in eval success, next interval", color=TEXT_2)
    fig.suptitle("Learning-progress reward on an arm against that arm's next change in eval success "
                 "(one dot per run, interval and arm)", color=TEXT, fontsize=10)
    fig.tight_layout()
    _save(fig, out / "reward_vs_eval_change.png")

    r = runs["teacher_reward"]
    flags = runs.assign(nonpositive=r <= 0, tiny=r.abs() < 0.01).groupby(["teacher", "seed", "third"])
    # ContextTracker steps train_ema by alpha * reward, so the rewards on an arm must add up to
    # train_ema / alpha (checked here by replaying the EMA).
    err = 0.0
    for _, run in runs.groupby(["teacher", "seed"]):
        ema = np.zeros(N_ARMS)
        for a, bs in zip(run["arm"], run["batch_success"]):
            ema[a] += EMA_ALPHA * (bs - ema[a])
        total = run.groupby("arm")["teacher_reward"].sum().reindex(range(N_ARMS), fill_value=0.0)
        err = max(err, np.abs(EMA_ALPHA * total.to_numpy() - ema).max())
    return {"rho": result, "nonpositive": flags["nonpositive"].mean().unstack(),
            "tiny": flags["tiny"].mean().unstack(), "identity_error": err}


# --- analysis.md ---------------------------------------------------------------------------

def report(c: dict, e: dict, s: dict, r: dict) -> str:
    def by_third(frame: pd.DataFrame, digits: int = 2) -> list[list]:
        return [[TEACHERS[t], *(pm(frame.loc[t][k], digits) for k in range(3))] for t in TEACHERS]

    def test_row(label: str, d: dict) -> list:
        return [label, f"{d['diff']:+.3f}", f"[{d['lo']:+.3f}, {d['hi']:+.3f}]", p_str(d["t"]), p_str(d["w"]),
                f"{d['positive']} of {d['n']}"]

    test_head = ["mean difference", "95% bootstrap CI", "paired t p", "Wilcoxon p", "seeds with positive difference"]
    hard = {t: s["subsets"][t, "0-5"] for t, _ in COMPARISONS}
    adjusted = {k: holm([hard[t][k] for t, _ in COMPARISONS]) for k in ("t", "w")}
    gap = e["x_arm"].max() - e["x_arm"].min()
    reach = e["gamma"] / N_ARMS * e["updates"]  # log-weight gained by an arm per unit of mean x
    x_mean = e["x"].mean()
    noise = e["gamma"] / N_ARMS * x_mean * np.sqrt(2 * N_ARMS * e["updates"])  # at p = 1/9
    null = e["null_kl"]
    rho = r["rho"]
    late_share = {t: c["unsolved"].loc[t][2].mean() for t in TEACHERS}

    first, later = c["start"].loc["dlinucb"]["1-100"], c["start"].loc["dlinucb"]["301 on"]

    out = ["# Why the teachers differ: analysis of the 18 runs", "",
           "Made by `plots/analyse_results.py` from `results/{uniform,exp3,dlinucb}_seed{0..5}.csv`. "
           "Values are mean ± std over 6 seeds unless stated.", "",
           "## Short answers", "",
           f"1. **Does D-LinUCB move to harder arms?** Yes, but only at the start: its difficulty index climbs from "
           f"{first.mean():.2f} in the first 100 updates to {later.mean():.2f} after update 300, in every seed. After that "
           f"there is no steady trend, and from the early to the late third the change isn't reliable (p = {c['p']['dlinucb']:.2f}). "
           f"The clearer pattern is that it cuts back on two solved arms (7x7 medium, 11x11 short) in favour of unsolved ones. "
           f"EXP3 and uniform don't move.",
           f"2. **Why does EXP3 stay near uniform?** The rewards it sees barely differ between arms, so its weights "
           f"move no more than sampling noise alone would move them. A small gamma / K isn't the root cause.",
           f"3. **How strong is the D-LinUCB result?** Suggestive, not conclusive: "
           f"{hard['dlinucb']['diff']:+.3f} on 15x15, p = {hard['dlinucb']['t']:.3f} before correction, "
           f"{adjusted['t'][0]:.3f} after Holm.",
           f"4. **Is learning progress a useful reward?** Only weakly: its correlation with the next change in eval "
           f"success is {rho['all runs']['next']['rho']:+.2f}.", "",

           "## 1. Arm choice over time", "",
           "Figures: `arm_choice_thirds.png`, `difficulty_index.png`. Thirds are equal by update "
           "(651 or 652 updates each).", "",
           "**Share of updates per arm** (mean over seeds)", "",
           table(["teacher", "third", *ARM_LABELS],
                 [[TEACHERS[t], THIRDS[k], *(f"{v:.1%}" for v in c["share"][t][k])] for t in TEACHERS for k in range(3)]), "",
           "**Difficulty index** (size index + path index, 0 to 4; a uniform choice averages 2)", "",
           table(["teacher", *THIRDS, "late - early", "t-test p (change = 0)"],
                 [[*row, pm(c["change"][row_t], 2), p_str(c["p"][row_t])]
                  for row, row_t in zip(by_third(c["by_seed"]), TEACHERS)]), "",
           "**Share of updates on the four unsolved arms** (4, 5, 7, 8: uniform training ends at 0.85 or less; "
           "a uniform choice gives 44.4%)", "",
           table(["teacher", *THIRDS], by_third(c["unsolved"], 3)), "",
           "**Difficulty index at the start, by update** (the thirds above hide this)", "",
           table(["teacher", *START_WINDOWS],
                 [[TEACHERS[t], *(pm(c["start"].loc[t][w]) for w in START_WINDOWS)] for t in TEACHERS]), "",
           f"- **D-LinUCB starts easy and climbs fast**: {first.mean():.2f} in the first 100 updates, "
           f"{later.mean():.2f} after update 300. {int((later > first).sum())} of 6 seeds rise "
           f"(paired t p = {stats.ttest_rel(later, first).pvalue:.1g}). This comparison was chosen after seeing the plot.",
           f"- After that it only swings up and down, differently in each seed. From the early to the late third it rises by {c['change']['dlinucb'].mean():.2f} on the 0-4 scale, "
           f"and {int((c['change']['dlinucb'] > 0).sum())} of 6 seeds rise. With this much spread "
           f"between seeds, that isn't a reliable trend.",
           f"- The index hides what it does do. Its share on 7x7 medium falls from {c['share']['dlinucb'][0][1]:.1%} to "
           f"{c['share']['dlinucb'][2][1]:.1%}, and on 11x11 short from {c['share']['dlinucb'][0][3]:.1%} to "
           f"{c['share']['dlinucb'][2][3]:.1%}. 15x15 long goes from {c['share']['dlinucb'][0][8]:.1%} to "
           f"{c['share']['dlinucb'][2][8]:.1%}. It favours 11x11 long and 15x15 medium throughout.",
           f"- It isn't efficient, though: 7x7 short and 7x7 long are solved too, and still get "
           f"{c['share']['dlinucb'][2][0]:.1%} and {c['share']['dlinucb'][2][2]:.1%} of the late updates.",
           f"- In the late third it spends {late_share['dlinucb']:.0%} of updates on the unsolved arms, against "
           f"{late_share['uniform']:.0%} for uniform and {late_share['exp3']:.0%} for EXP3.",
           f"- It doesn't practise 15x15 more overall: arms 6-8 get "
           f"{np.mean([c['share']['dlinucb'][k][6:].sum() for k in range(3)]):.1%} of its updates, against "
           f"{np.mean([c['share']['uniform'][k][6:].sum() for k in range(3)]):.1%} for uniform. A possible reading is "
           f"that its 15x15 gain comes from a better mix (long paths on 11x11), but these runs can't prove the cause.",
           "- **EXP3 and uniform** show no trend.", "",

           "## 2. Why EXP3 stays near uniform", "",
           "Figure: `exp3_probabilities.png`. EXP3's probabilities aren't logged, so they are replayed from the "
           "logged arms and rewards with the default settings.", "",
           f"**Replay check:** with the run's seed, the replayed teacher picks the logged arm in "
           f"{e['matches']:,} of {e['n']:,} updates, so the replay is exact. The lowest probability of any logged arm "
           f"is {e['min_logged_p']:.3f}.", "",
           table(["arm", "sampled share", "mean replayed probability", "z", "mean x on this arm", "mean x, middle and late thirds"],
                 [[ARM_LABELS[a], f"{e['sampled'][a]:.3f}", f"{e['replayed'][a]:.3f}", f"{e['z'][a]:+.2f}",
                   f"{e['x_arm'][a]:.4f}", f"{e['x_arm_late'][a]:.4f}"] for a in range(N_ARMS)]), "",
           "**Probabilities at the last update** (uniform: 0.111)", "",
           table(["quantity", "mean ± std"],
                 [["highest arm probability", pm(e["final_max"], 3)], ["lowest arm probability", pm(e["final_min"], 3)],
                  ["KL from uniform (nats; the maximum possible is 2.197)", pm(e["final_kl"], 3)],
                  [f"KL from uniform if every reward were 0 ({len(null)} simulated runs)", pm(null, 3)]]), "",
           "**Rescaled reward x = (r + 1) / 2**", "",
           table(["updates", "mean", "std", "5th percentile", "95th percentile"],
                 [[name, f"{x.mean():.3f}", f"{x.std():.3f}", f"{x.quantile(.05):.3f}", f"{x.quantile(.95):.3f}"]
                  for name, x in [("all", e["x"]), *zip(THIRDS, e["x_third"])]]), "",
           f"Theory gamma = {e['gamma']:.4f}, so gamma / K = {e['gamma'] / N_ARMS:.5f}.", "",
           f"- **The weights do move, but no more than noise would move them.** EXP3 ends {e['final_kl'].mean():.3f} nats from uniform. "
           f"With identical rewards on every arm, sampling noise alone gives {null.mean():.3f}. So the learned "
           f"preferences can't be told apart from noise.",
           f"- **x sits in a narrow band around 0.5: yes, and this is the main cause.** The 5-95% range is "
           f"{e['x'].quantile(.05):.2f} to {e['x'].quantile(.95):.2f}. What matters is the difference between arms, and the "
           f"best and worst arm differ by only {gap:.3f} in mean x.",
           f"- **gamma / K limits the total movement, but isn't the root cause.** Over {e['updates']:,} updates, a gap of "
           f"{gap:.3f} builds a log-weight difference of about {reach * gap:.2f}. The sampling noise in that difference is "
           f"about {noise:.2f} (both at p = 1/9). A larger gamma would scale both by roughly the same factor, so EXP3 would move further "
           f"from uniform without choosing better.",
           "- A reward of 0 still becomes x = 0.5, so every pick raises that arm's weight even when nothing was "
           "learned. That is where the noise comes from.", "",

           "## 3. Statistics on final eval success", "",
           "**Seeds 3-5 were added after looking at the results for seeds 0-2.** The p-values assume the number of "
           "seeds was fixed in advance, so the 6-seed p-values are somewhat too optimistic.", ""]
    for t, u in COMPARISONS:
        out += [f"**{TEACHERS[t]} - {TEACHERS[u]}, final evaluation**", "",
                table(["arm", *test_head], [test_row(label, s["arms"][t, col]) for label, col in
                                            zip([*ARM_LABELS, "**15x15 mean**"], [*EVAL_COLUMNS, "hard"])]), ""]
    out += ["n/a: every seed gives the same result for both teachers. Per-arm p-values are not corrected for the "
            "number of arms. Zero differences are dropped in the Wilcoxon test, and with 6 seeds its smallest "
            "possible p is 0.031.", "",
            "**Holm correction for the two 15x15 comparisons**", "",
            table(["comparison", "t-test p", "Holm-adjusted", "Wilcoxon p", "Holm-adjusted "],
                  [[f"{TEACHERS[t]} vs {TEACHERS[u]}", p_str(hard[t]["t"]), p_str(adjusted["t"][i]), p_str(hard[t]["w"]),
                    p_str(adjusted["w"][i])] for i, (t, u) in enumerate(COMPARISONS)]), "",
            "**15x15 result by seed group**", "",
            table(["comparison", "seeds", *test_head],
                  [[f"{TEACHERS[t]} - {TEACHERS[u]}", *test_row(name, s["subsets"][t, name])]
                   for t, u in COMPARISONS for name in ("0-2", "3-5", "0-5")]), "",
            "With 3 seeds the CI and tests say very little; those rows only show the direction. The two D-LinUCB groups "
            "have the same p by coincidence: the differences for seeds 3-5 are exactly twice those for seeds 0-2.", "",
            "**Area under the 15x15 learning curve** (trapezoid over evaluations, divided by the step range, so it "
            "is the average success over training)", "",
            table(["teacher", *(f"seed {i}" for i in range(6)), "mean ± std"],
                  [[TEACHERS[t], *(f"{v:.3f}" for v in s["auc"].loc[t]), pm(s["auc"].loc[t], 3)] for t in TEACHERS]), "",
            table(["comparison", *test_head],
                  [test_row(f"{TEACHERS[t]} - {TEACHERS[u]}", s["auc_tests"][t]) for t, u in COMPARISONS]), "",
            f"- **D-LinUCB is probably better than uniform, but the evidence is modest.** It is never worse on final "
            f"15x15 success: better on {hard['dlinucb']['positive']} seeds and tied on the other 2. The gain shows up in "
            f"both seed groups and in the area under the curve.",
            f"- Against that, the t-test p is {adjusted['t'][0]:.3f} after Holm, the Wilcoxon p is {hard['dlinucb']['w']:.3f} "
            f"(the lowest it can be with two tied seeds), and half the seeds were added later. The bootstrap CI excludes 0, but with only 6 pairs it is too narrow.",
            "- **EXP3 is not different from uniform** on any measure here.", "",

            "## 4. Is learning progress a useful reward?", "",
            f"Figure: `reward_vs_eval_change.png`. Each point is one run, one interval between evaluations "
            f"({EVAL_EVERY} updates; the last is 54) and one arm. The reward is the sum of teacher_reward on that arm in the "
            f"interval. *Next change* is eval success at the following evaluation minus this one. *Same-interval "
            f"change* is an extra check: this evaluation minus the previous one.", "",
            "**Spearman correlation with the summed reward**", "",
            table(["runs", "next change", "points", "per run", "runs with positive rho", "same-interval change", "per run "],
                  [[name, f"{v['next']['rho']:+.3f}", f"{v['next']['n']:,}", pm(v["next"]["per_run"]),
                    f"{sum(x > 0 for x in v['next']['per_run'])} of {len(v['next']['per_run'])}",
                    f"{v['same']['rho']:+.3f}", pm(v["same"]["per_run"])] for name, v in rho.items()]), "",
            "No p-values: points from the same run aren't independent.", "",
            "**Share of updates with teacher_reward <= 0**", "",
            table(["teacher", *THIRDS], by_third(r["nonpositive"])), "",
            "**Share of updates with |teacher_reward| < 0.01**", "",
            table(["teacher", *THIRDS], by_third(r["tiny"])), "",
            f"- **The reward barely predicts the next eval gain** ({rho['all runs']['next']['rho']:+.2f}), and after the first "
            f"third the link is almost gone ({rho['all runs, after the first third']['next']['rho']:+.2f}). It fits the gain "
            f"in the same interval a little better ({rho['all runs']['same']['rho']:+.2f}): it describes progress already "
            f"made more than progress to come.",
            "- Part of the weakness is measurement noise: each eval point rests on 20 mazes, so one maze is 0.05.",
            "- The summed reward on an arm is exactly 10 times the change in that arm's training EMA (checked against "
            f"the CSVs to {max(r['identity_error'], 1e-15):.0e}). So it really does measure training progress; the weak part is the "
            "link from there to eval success.",
            "- The share of rewards <= 0 understates how often the signal is empty. On a solved arm the EMA creeps "
            "towards 1 without reaching it, so the reward stays just above 0. The second table shows this.", ""]
    return "\n".join(out)


@dataclass
class Args:
    results_dir: Path = Path("results")
    out_dir: Path = Path("results/figures/analysis")
    null_repeats: int = 200
    """Simulated EXP3 runs with a constant reward, for the noise-only comparison in section 2."""


def main(args: Args) -> None:
    runs = add_derived_columns(load_runs(args.results_dir))
    seeds = runs.groupby("teacher")["seed"].unique()
    if not all(sorted(seeds.get(t, [])) == list(range(6)) for t in TEACHERS):
        raise ValueError(f"this analysis needs seeds 0-5 for {list(TEACHERS)}, found {seeds.to_dict()}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parts = (arm_choice(runs, args.out_dir), exp3(runs, args.out_dir, args.null_repeats),
             statistics(runs), reward_vs_eval(runs, args.out_dir))
    path = args.out_dir / "analysis.md"
    path.write_text(report(*parts), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(tyro.cli(Args))

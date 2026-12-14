"""Figures for the teacher experiments.

    python plots.py                       # all simulator figures -> figures/
    python plots.py --log run.npz         # heatmap + drift for a REAL run log
                                          # (saved with teachers.TeacherLog)

The functions plot_arm_heatmap() and plot_log_drift() need only the logged
(arm, reward, context) triples, so they work unchanged on PPO runs.
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from analysis import variation_budget, best_arm_switches, context_fit, empirical_mu
from teachers import disjoint_features, curriculum_features

# --- style (reference palette, light mode) ----------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
NEUTRAL = "#8a8a8a"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a8a", "#c62f30"])

STYLE = {  # fixed teacher -> colour mapping (colour follows the entity)
    "Uniform": dict(color=NEUTRAL, ls="-"),
    "EXP3": dict(color=SERIES[0], ls="-"),
    "EXP3.S": dict(color=SERIES[1], ls="-"),
    "D-LinUCB (disjoint, D=90)": dict(color=SERIES[2], ls="-"),
    "LinUCB (shared, D=6)": dict(color=SERIES[3], ls="-"),
    "D-LinUCB (shared, D=6)": dict(color=SERIES[4], ls="-"),
    "Threshold (hand-coded)": dict(color=INK2, ls="--"),
}
ARM_LABELS = [f"{a}: {s}x{s}, {p}" for a, (s, p) in enumerate(
    (s, p) for s in (7, 11, 15) for p in ("short", "med", "long"))]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_main(path="results/main.npz"):
    z = np.load(path)
    names = list(z["names"])
    return {n: {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")}
            for i, n in enumerate(names)}


# --- reusable plots (work on real logs) ---------------------------------------
def plot_arm_heatmap(ax, arms, n_arms=9, bin_size=50, title=None):
    """Fraction of updates spent on each arm, per bin of `bin_size` updates."""
    T = len(arms)
    nb = T // bin_size
    H = np.zeros((n_arms, nb))
    for b in range(nb):
        H[:, b] = np.bincount(arms[b * bin_size:(b + 1) * bin_size], minlength=n_arms) / bin_size
    im = ax.imshow(H, aspect="auto", origin="lower", cmap=SEQ, vmin=0, vmax=1,
                   extent=[0, nb * bin_size, -0.5, n_arms - 0.5], interpolation="nearest")
    ax.set_yticks(range(n_arms))
    ax.set_yticklabels(ARM_LABELS if n_arms == 9 else range(n_arms), fontsize=7)
    ax.grid(False)
    ax.set_xlabel("PPO update")
    if title:
        ax.set_title(title, loc="left")
    return im


def plot_log_drift(log_path, out_path, window=100):
    """Drift diagnostics from a real run log (arms, rewards, contexts)."""
    z = np.load(log_path)
    arms, rewards, ctx = z["arms"], z["rewards"], z["contexts"]
    K = ctx.shape[1]
    mu_hat = empirical_mu(arms, rewards, K, window)
    fits = {name: context_fit(ctx, rewards, phi, arms=arms)
            for name, phi in [("arm only (MAB)", onehot_features(K)),
                              ("shared D=6", curriculum_features()),
                              ("disjoint D=90", disjoint_features(K, K))]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=0.45))
    _mu_heatmap(axes[0], mu_hat, f"(a) Rolling mean reward per arm (window {window})")
    plot_arm_heatmap(axes[1], arms, K, title="(b) Arm choices")
    _r2_bars(axes[2], fits, "(c) Reward explained by context\n(observed rewards: noise caps R²)")
    fig.savefig(out_path)
    plt.close(fig)
    return fits


def onehot_features(K=9):
    def phi(x, a):
        v = np.zeros(K)
        v[a] = 1.0
        return v
    phi.dim = K
    return phi


def _mu_heatmap(ax, mu, title):
    lim = np.nanpercentile(np.abs(mu), 99)
    im = ax.imshow(mu.T, aspect="auto", origin="lower", cmap=DIV, vmin=-lim, vmax=lim,
                   interpolation="nearest")
    ax.set_yticks(range(mu.shape[1]))
    ax.set_yticklabels(ARM_LABELS if mu.shape[1] == 9 else range(mu.shape[1]), fontsize=7)
    ax.set_xlabel("PPO update")
    ax.grid(False)
    ax.set_title(title, loc="left")
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.set_label("expected reward", color=INK2, fontsize=8)


def _r2_bars(ax, fits, title):
    names = list(fits)
    x = np.arange(len(names))
    w = 0.36
    fixed = [fits[n]["r2_fixed"] for n in names]
    wind = [fits[n]["r2_window"] for n in names]
    ax.bar(x - w / 2 - 0.01, fixed, w, color=SERIES[0], label="one fixed θ (stationary)")
    ax.bar(x + w / 2 + 0.01, wind, w, color=SERIES[1], label="θ refit every 250 updates")
    for xi, (f, v) in enumerate(zip(fixed, wind)):
        ax.text(xi - w / 2, f + 0.01, f"{f:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.text(xi + w / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("R² of linear fit to E[reward]")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left")


# --- simulator figures --------------------------------------------------------
def fig_hard_arm(res, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, r in res.items():
        c = r["true_p"][:, :, 8]
        st = STYLE[name]
        ax.fill_between(np.arange(c.shape[1]), *np.percentile(c, [25, 75], axis=0),
                        color=st["color"], alpha=0.15, lw=0)
        ax.plot(c.mean(0), label=name, **st)
    ax.axhline(0.5, color=AXIS, lw=1, zorder=0)
    ax.set_xlabel("PPO update")
    ax.set_ylabel("True success on arm 8 (15x15, long)")
    ax.set_ylim(0, 1)
    ax.set_title("Hardest arm: mean over seeds, band = IQR", loc="left")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def fig_heatmaps(res, out, seed=0):
    names = ["Uniform", "EXP3.S", "D-LinUCB (disjoint, D=90)", "D-LinUCB (shared, D=6)"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        im = plot_arm_heatmap(ax, res[name]["arms"][seed], title=name)
        t8 = np.flatnonzero(res[name]["true_p"][seed, :, 8] >= 0.5)
        if len(t8):
            ax.axvline(t8[0], color=INK, lw=1, ls=":")
            ax.text(t8[0] + 15, 0.2, "arm 8 ≥ 50%", fontsize=7, color=INK)
    for ax in axes[0]:
        ax.set_xlabel("")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("fraction of updates in 50-update bin", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle(f"Arm choices over training (seed {seed})", x=0.02, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_drift(res, out, ref="Uniform", seed=0):
    r = res[ref]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=0.45))
    _mu_heatmap(axes[0], r["mu"][seed], f"(a) True expected LP reward μ_t(a), {ref} teacher")

    ax = axes[1]
    stats = {}
    for name in ["Uniform", "EXP3.S", "D-LinUCB (shared, D=6)", "Threshold (hand-coded)"]:
        V = np.stack([variation_budget(m) for m in res[name]["mu"]])
        G = np.array([best_arm_switches(m, smooth=25)[-1] for m in res[name]["mu"]])
        stats[name] = (V[:, -1].mean(), G.mean())
        ax.plot(V.mean(0), label=name, **STYLE[name])
    ax.set_xlabel("PPO update")
    ax.set_ylabel("Cumulative variation  Σ max_a |Δμ(a)|")
    ax.set_title("(b) Multi-armed variation budget V_t", loc="left")
    ax.legend(fontsize=7)

    fits = {}
    ctx = np.concatenate([x for x in r["contexts"][:5]])
    mu = np.concatenate([m for m in r["mu"][:5]])
    for name, phi in [("arm only (MAB)", onehot_features()),
                      ("shared D=6", curriculum_features()),
                      ("disjoint D=90", disjoint_features())]:
        fits[name] = context_fit(ctx, mu, phi)
    _r2_bars(axes[2], fits, f"(c) Variance of μ explained by\nphi(x,a)ᵀθ  ({ref} runs, 5 seeds)")
    fig.savefig(out)
    plt.close(fig)
    return stats, fits


def fig_ablation(path, out):
    z = np.load(path)
    teachers, kinds, times = list(z["teachers"]), list(z["kinds"]), z["times"]
    labels = {"lp": "Learning progress", "alp": "Absolute LP", "success": "Raw success"}
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for j, k in enumerate(kinds):
        for i in range(len(teachers)):
            q1, med, q3 = np.percentile(times[i, j], [25, 50, 75])
            y = i + (j - 1) * 0.22
            ax.plot([q1, q3], [y, y], color=SERIES[j], lw=2)
            ax.plot(med, y, "o", color=SERIES[j], ms=6, mec="white", mew=1.5,
                    label=labels[k] if i == 0 else None)
    T = times.max()
    ax.axvline(T, color=AXIS, lw=1, ls="--")
    ax.text(T, len(teachers) - 0.45, " never (T)", fontsize=7, color=INK2)
    ax.set_yticks(range(len(teachers)))
    ax.set_yticklabels(teachers)
    ax.invert_yaxis()
    ax.set_xlabel("Updates until arm 8 reaches 50% success (median, IQR)")
    ax.set_title("Teacher reward ablation", loc="left")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="real-run log (.npz from TeacherLog.save)")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.log:
        fits = plot_log_drift(args.log, os.path.join(args.out, "log_drift.png"))
        z = np.load(args.log)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        plot_arm_heatmap(ax, z["arms"], z["contexts"].shape[1], title="Arm choices")
        fig.savefig(os.path.join(args.out, "log_heatmap.png"))
        plt.close(fig)
        for n, f in fits.items():
            print(f"{n:16s} R2 fixed {f['r2_fixed']:.3f}  windowed {f['r2_window']:.3f}")
        return

    res = load_main()
    fig_hard_arm(res, os.path.join(args.out, "fig1_hard_arm.png"))
    fig_heatmaps(res, os.path.join(args.out, "fig2_arm_heatmaps.png"))
    stats, fits = fig_drift(res, os.path.join(args.out, "fig3_drift.png"))
    fig_ablation("results/ablation.npz", os.path.join(args.out, "fig4_reward_ablation.png"))
    lines = ["Drift diagnostics (fake student, LP reward):"]
    for n, (V, G) in stats.items():
        lines.append(f"  {n:28s} V_T = {V:7.1f}   best-arm switches (25-step smoothed) = {G:5.1f}")
    for n, f in fits.items():
        lines.append(f"  {n:16s} R2 fixed theta {f['r2_fixed']:.3f}   R2 windowed {f['r2_window']:.3f}"
                     f"   theta path length {f['path'][-1]:.2f}")
    print("\n".join(lines))
    with open("results/drift.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

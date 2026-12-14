"""Teacher comparison on the fake student.

    python experiments.py            # main comparison + reward ablation
    python experiments.py --quick    # 5 seeds, for smoke tests

Hyperparameters were picked on seeds 100-107; results use seeds 0..N-1.
Writes results/main.npz, results/ablation.npz and results/summary.txt.
"""

import argparse
import os

import numpy as np

from fake_student import run, time_to_threshold
from teachers import (UniformTeacher, EXP3Teacher, DLinUCBTeacher, ThresholdTeacher,
                      RewardScaler, disjoint_features, curriculum_features)

T = 2500
HARD_ARM = 8
THRESH = 0.5

TEACHERS = {
    "Uniform": lambda s: UniformTeacher(seed=s),
    "EXP3": lambda s: EXP3Teacher(gamma=EXP3Teacher.theory_gamma(9, T), seed=s),
    "EXP3.S": lambda s: EXP3Teacher(gamma=0.3, share=0.01,
                                    scaler=RewardScaler("quantile"), seed=s),
    "D-LinUCB (disjoint, D=90)": lambda s: DLinUCBTeacher(
        disjoint_features(), gamma=0.95, alpha=0.2, seed=s),
    "LinUCB (shared, D=6)": lambda s: DLinUCBTeacher(
        curriculum_features(), gamma=1.0, alpha=None, seed=s),
    "D-LinUCB (shared, D=6)": lambda s: DLinUCBTeacher(
        curriculum_features(), gamma=0.99, alpha=0.2, seed=s),
    "Threshold (hand-coded)": lambda s: ThresholdTeacher(),
}

ABLATION_TEACHERS = ["EXP3.S", "LinUCB (shared, D=6)", "D-LinUCB (shared, D=6)"]
REWARDS = {"lp": "Learning progress", "alp": "Absolute LP", "success": "Raw success"}


def run_many(make, seeds, reward_kind="lp", keep_mu=True):
    outs = [run(make(s), T=T, reward_kind=reward_kind, seed=s) for s in seeds]
    res = {k: np.stack([o[k] for o in outs]) for k in outs[0]}
    if not keep_mu:
        res.pop("mu")
    for k in ("contexts", "true_p", "mu", "rewards"):
        if k in res:
            res[k] = res[k].astype(np.float32)
    return res


def summarise(name, true_p):
    tt = np.array([time_to_threshold(c, THRESH) for c in true_p[:, :, HARD_ARM]])
    auc = true_p[:, :, 6:].mean(axis=(1, 2))  # mean success on largest mazes
    q1, med, q3 = np.percentile(tt, [25, 50, 75])
    return (f"{name:28s} t(p8>={THRESH}) median {med:6.0f}  IQR [{q1:5.0f},{q3:5.0f}]"
            f"  censored {np.mean(tt >= T):4.0%}   mean p(arms 6-8) {auc.mean():.3f}"), tt


def bootstrap_diff(a, b, n=5000, seed=0):
    """95% bootstrap CI of mean(a) - mean(b) (unpaired)."""
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = list(range(5 if args.quick else args.seeds))
    os.makedirs("results", exist_ok=True)
    lines, times = [f"T={T}, seeds={len(seeds)}, reward=LP unless stated", ""], {}

    main_res = {}
    for name, make in TEACHERS.items():
        r = run_many(make, seeds)
        main_res[name] = r
        line, times[name] = summarise(name, r["true_p"])
        print(line, flush=True)
        lines.append(line)
    np.savez_compressed("results/main.npz", names=np.array(list(TEACHERS)),
                        **{f"{i}_{k}": v for i, n in enumerate(TEACHERS)
                           for k, v in main_res[n].items()})

    lines += ["", "Difference in mean time-to-threshold vs Uniform (95% bootstrap CI):"]
    for name in TEACHERS:
        if name != "Uniform":
            lo, hi = bootstrap_diff(times[name], times["Uniform"])
            lines.append(f"  {name:28s} [{lo:7.0f}, {hi:7.0f}]")

    lines += ["", "Reward ablation:"]
    abl = {}
    for name in ABLATION_TEACHERS:
        for kind in REWARDS:
            tp = main_res[name]["true_p"] if kind == "lp" else \
                run_many(TEACHERS[name], seeds, kind, keep_mu=False)["true_p"]
            line, abl[(name, kind)] = summarise(f"{name} [{kind}]", tp)
            print(line, flush=True)
            lines.append(line)
    np.savez("results/ablation.npz", teachers=np.array(ABLATION_TEACHERS),
             kinds=np.array(list(REWARDS)),
             times=np.array([[abl[(n, k)] for k in REWARDS] for n in ABLATION_TEACHERS]))

    with open("results/summary.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

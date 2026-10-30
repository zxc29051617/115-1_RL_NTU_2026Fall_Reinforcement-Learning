"""Plot the PPO vs SAC comparison (compare_algos.py) for report Q5: win rate against
the eval bots versus environment steps and versus wall-clock time, mean over seeds
with one line per seed underneath.

    python plot_compare.py      # reads logs/compare_*_seed*.csv, writes report_figs/compare_*.png
"""
import csv
import glob
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = defaultdict(list)  # algo -> list of per-seed row lists
for path in sorted(glob.glob("logs/compare_*_seed*.csv")):
    rows = list(csv.DictReader(open(path)))
    if rows:
        runs[rows[0]["algo"]].append(rows)

colors = {"ppo": "tab:blue", "sac": "tab:orange"}
for x_key, x_label, fname in [("env_steps", "environment steps", "compare_steps.png"),
                              ("wall_s", "wall-clock time (min)", "compare_time.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (y_key, title) in zip(axes, [("win_passive", "vs passive (rusher that never fires)"),
                                         ("win_rusher", "vs rusher_bot")]):
        for algo, seeds in runs.items():
            n = min(len(r) for r in seeds)
            xs = np.array([[float(r[i][x_key]) for i in range(n)] for r in seeds])
            ys = np.array([[float(r[i][y_key]) for i in range(n)] for r in seeds])
            if x_key == "wall_s":
                xs = xs / 60
            for x, y in zip(xs, ys):
                ax.plot(x, y, color=colors.get(algo), alpha=0.25, lw=1)
            ax.plot(xs.mean(0), ys.mean(0), color=colors.get(algo), lw=2.5,
                    label=f"{algo.upper()} (mean of {len(seeds)} seed{'s' if len(seeds) > 1 else ''})")
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("win rate (20 eval duels, deterministic)")
    fig.tight_layout()
    fig.savefig(f"report_figs/{fname}", dpi=150)
    print("wrote", f"report_figs/{fname}")

"""Create native W&B charts for the report from the saved NPZ arrays (no training is run).

Usage: python -I wandb_report_figures.py <report_figs dir> <images dir>
Uses the credentials that `wandb login` already stored; nothing secret is read or printed here.
"""
import os
import sys

import numpy as np
import wandb

figs, images = sys.argv[1], sys.argv[2]
PROJECT = "rl-hw2"
EPS = [0.1, 0.2, 0.3, 0.4]
EARLY = 2000   # keep every episode below this index
STRIDE = 10    # afterwards keep every STRIDE-th episode

# A line_series chart is a long-format table with (#points x #series) rows. The default wandb.Table.MAX_ROWS (10000)
# would silently truncate it, so the limit is raised (still below MAX_ARTIFACT_ROWS = 200000).
wandb.Table.MAX_ROWS = 60000


def sample_idx(n):
    return np.concatenate([np.arange(min(EARLY, n)), np.arange(EARLY, n, STRIDE)])


def series_chart(xs, ys_by_key, title, xname):
    keys = list(ys_by_key)
    return wandb.plot.line_series(
        xs=[float(v) for v in xs], ys=[[float(v) for v in ys_by_key[k]] for k in keys],
        keys=keys, title=title, xname=xname)


run = wandb.init(
    project=PROJECT, name="report_figures", job_type="report_figures",
    config={"source": "report_figs/*.npz (no retraining)", "early_all_episodes": EARLY, "later_stride": STRIDE,
            "rolling_window": 10, "table_max_rows_override": wandb.Table.MAX_ROWS})

charts, counts = {}, {}

# ---- prediction (x = state index)
p = np.load(f"{figs}/prediction_stats.npz")
gt = p["gt"]
states = np.arange(len(gt))
charts["charts/Q1_prediction_mean_vs_GT"] = series_chart(
    states, {"GT": gt, "MC (GT+bias)": gt + p["mc_bias"], "TD(0) (GT+bias)": gt + p["td_bias"]},
    "Q1: mean estimated value over 50 seeds vs GT", "state")
charts["charts/Q1_prediction_bias"] = series_chart(
    states, {"MC": p["mc_bias"], "TD(0)": p["td_bias"]}, "Q1: bias per state (50 seeds)", "state")
charts["charts/Q1_prediction_variance"] = series_chart(
    states, {"MC": p["mc_var"], "TD(0)": p["td_var"]}, "Q1: variance per state (50 seeds, 1/n)", "state")

# ---- control (x = episode index, values = saved rolling-10 means)
for algo in ["MC", "SARSA", "Q-Learning"]:
    z = np.load(f"{figs}/{algo}_curves.npz")
    for key, label in [("return", "rolling-10 return"), ("loss", "rolling-10 absolute loss")]:
        series = {f"eps={e}": z[f"{key}_{e}"] for e in EPS}
        n = len(series["eps=0.1"])
        idx = sample_idx(n)
        charts[f"charts/{'Q2' if key == 'return' else 'Q3'}_{algo}_{key}"] = series_chart(
            idx, {k: v[idx] for k, v in series.items()},
            f"{'Q2' if key == 'return' else 'Q3'}: {algo} {label} (episodes 0-{EARLY - 1} all, then every {STRIDE}th)",
            "episode")
        counts[f"{algo}_{key}"] = {"episodes_total": int(n), "points_per_series": int(len(idx))}

run.log(charts)

# ---- the report images as media
media = {}
for f in sorted(os.listdir(images)):
    if f.endswith(".png"):
        media[f"media/{f[:-4]}"] = wandb.Image(os.path.join(images, f))
run.log(media)

run.summary["sampling"] = counts
run.summary["n_charts"] = len(charts)
run.summary["n_media"] = len(media)
url, rid, entity = run.url, run.id, run.entity
run.finish()
print("RUN_URL", url)
print("RUN_ID", rid, "ENTITY", entity)
print("CHART_KEYS", sorted(charts))
print("COUNTS", counts)

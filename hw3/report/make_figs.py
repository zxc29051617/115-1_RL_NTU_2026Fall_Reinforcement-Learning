"""Figures for the HW3 report (written to images/). Run with the rl_assignment_3 env:

    python make_figs.py

2048 data comes from data_2048.json (TensorBoard train/q_mean and the per-epoch eval lines
of 2048/logs/{dqn_v2,ddqn_v2}.log). The Astro Party numbers are measured win rates, with
where each came from noted next to it (details in ~/rl_assignment_3-1/ace/NOTES.md).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colours: the first slots of the dataviz reference palette (light mode), plus ink and grid
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a8a7a2"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRAY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def threshold(ax, y, text, x_text):
    ax.axhline(y, color=GRAY, lw=1, ls="--", zorder=1)
    ax.text(x_text, y + 0.8, text, color=INK2, fontsize=8, ha="right", va="bottom")


# ------------------------------------------------------------------ 2048
d = json.load(open("data_2048.json"))
names = {"dqn_v2": ("DQN", BLUE), "ddqn_v2": ("Double DQN", ORANGE)}

fig, ax = plt.subplots(figsize=(6.4, 3.0))
for run, (label, color) in names.items():
    steps, q = np.array(d[run]["q_mean"]).T
    k = 50  # moving average over 50 logged updates
    q_s = np.convolve(q, np.ones(k) / k, mode="valid")
    ax.plot(steps[k - 1:] / 1e6, q_s, color=color, lw=1.6, label=label)
    ax.text(steps[-1] / 1e6 + 0.02, q_s[-1], f"{label} {q_s[-1]:.0f}", color=INK2, fontsize=8, va="center")
ax.set_xlabel("environment steps (millions)")
ax.set_ylabel("mean predicted Q of the taken action")
ax.set_title("Predicted Q-values during training (train/q_mean)", loc="left")
ax.set_xlim(0, 2.25)
ax.legend(loc="upper left")
fig.savefig("images/fig_2048_qmean.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.0))
for run, (label, color) in names.items():
    ep = d[run]["epochs"]
    x = [e["epoch"] for e in ep]
    y = [e["avg_highest"] for e in ep]
    ax.plot(x, y, color=color, lw=1.6, marker="o", ms=3.5, label=label)
sub = d["dqn_v2"]["epochs"][31]
ax.annotate(f"submitted model\n(epoch {sub['epoch']}, {sub['avg_highest']:.0f})", xy=(sub["epoch"], sub["avg_highest"]),
            xytext=(sub["epoch"] - 12, sub["avg_highest"] - 80), color=INK2, fontsize=8,
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
ax.set_xlabel("epoch (50,000 environment steps each)")
ax.set_ylabel("average highest tile (20 games)")
ax.set_title("2048 evaluation after every epoch", loc="left")
ax.set_xlim(0, 41)
ax.legend(loc="upper left")
fig.savefig("images/fig_2048_training.png")
plt.close(fig)

# ------------------------------------------------------------------ Astro Party
# Same 200 fresh seeds (40000-40199) for every approach, untouched eval env, deterministic actions
approaches = ["PPO from\nscratch", "Imitation\n+ PPO\n+ self-play", "Controller\n(first\nversion)",
              "Controller\n+ planet fix", "Final: + PPO\nfine-tuning"]
rusher = [0.0, 74.0, 99.0, 99.5, 98.5]
sniper = [0.0, 62.0, 94.5, 96.0, 95.0]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
x = np.arange(len(approaches))
w = 0.36
ax.bar(x - w / 2, rusher, w, color=BLUE, edgecolor="white", linewidth=1.2, label="vs rusher_bot", zorder=2)
ax.bar(x + w / 2, sniper, w, color=ORANGE, edgecolor="white", linewidth=1.2, label="vs sniper_bot", zorder=2)
ax.axhline(90, color=GRAY, lw=1, ls="--", zorder=1)
ax.axhline(85, color=GRAY, lw=1, ls="--", zorder=1)
ax.text(-0.42, 90.6, "rusher needs 90%", color=INK2, fontsize=7.5, ha="left", va="bottom")
ax.text(-0.42, 80.2, "sniper needs 85%", color=INK2, fontsize=7.5, ha="left", va="bottom")
ax.text(0, 1.5, "0% / 0%", color=INK2, fontsize=8, ha="center", va="bottom")
ax.set_xticks(x, approaches)
ax.set_ylim(0, 118)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("win rate (%)")
ax.set_title("Astro Party: win rate of each approach (200 games per bot)", loc="left")
ax.legend(loc="upper right", ncol=2)
fig.savefig("images/fig_astro_approaches.png")
plt.close(fig)

# PPO fine-tuning: every checkpoint on held-out seeds 2000-2199, 200 games per bot
epochs = np.arange(13)
r_ep = [99.0, 99.0, 99.0, 99.5, 98.5, 99.5, 98.5, 98.5, 97.5, 98.0, 98.5, 98.0, 99.0]
s_ep = [94.0, 94.0, 92.5, 94.0, 92.0, 96.0, 95.0, 98.0, 92.5, 86.5, 92.0, 90.0, 94.0]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.axvspan(0.5, 1.5, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(1, 80.4, "value\nonly", color=INK2, fontsize=7, ha="center", va="bottom")
ax.plot(epochs, r_ep, color=BLUE, lw=1.6, marker="o", ms=3.5, label="vs rusher_bot", zorder=3)
ax.plot(epochs, s_ep, color=ORANGE, lw=1.6, marker="o", ms=3.5, label="vs sniper_bot", zorder=3)
ax.plot([6, 6], [s_ep[6], r_ep[6]], color=INK2, lw=0, marker="o", ms=8, mfc="none", mec=INK2, zorder=4)
ax.text(6, 100.3, "submitted (epoch 6)", color=INK2, fontsize=8, ha="center")
ax.axhline(90, color=GRAY, lw=1, ls="--", zorder=1)
ax.axhline(85, color=GRAY, lw=1, ls="--", zorder=1)
ax.text(-0.4, 90.5, "rusher needs 90%", color=INK2, fontsize=8, ha="left", va="bottom")
ax.text(-0.4, 85.5, "sniper needs 85%", color=INK2, fontsize=8, ha="left", va="bottom")
ax.set_xticks(epochs)
ax.set_ylim(80, 102)
ax.set_xlabel("PPO epoch (200,000 environment steps each; 0 = controller before training)")
ax.set_ylabel("win rate (%)")
ax.set_title("PPO fine-tuning, every checkpoint on held-out seeds (200 games per bot)", loc="left")
ax.legend(loc="lower right", ncol=2)
fig.savefig("images/fig_astro_finetune.png")
plt.close(fig)

# Stand-ins for classmates: our earlier RL models, 30 games on each side (60), seeds 8000-8029
opponents = ["Imitation\n+ PPO\n+ self-play", "Imitation\n+ PPO (v4)", "Rusher\nteacher\n+ PPO",
             "PPO from\nscratch", "SAC from\nscratch", "Early PPO\n(v5)"]
first = [70, 77, 95, 93, 90, 100]
final = [90, 98, 100, 93, 98, 97]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
x = np.arange(len(opponents))
ax.bar(x - w / 2, first, w, color=GRAY, edgecolor="white", linewidth=1.2, label="first controller", zorder=2)
ax.bar(x + w / 2, final, w, color=BLUE, edgecolor="white", linewidth=1.2, label="final model", zorder=2)
ax.set_xticks(x, opponents)
ax.set_ylim(0, 118)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("win rate (%)")
ax.set_title("Against our earlier RL models (60 games each, both sides)", loc="left")
ax.legend(loc="upper right", ncol=2)
fig.savefig("images/fig_astro_roundrobin.png")
plt.close(fig)

# A few numbers quoted in FACTS.md
for run in names:
    steps, q = np.array(d[run]["q_mean"]).T
    for s0 in (0.5e6, 1.0e6, 1.5e6, 2.0e6):
        sel = (steps > s0 - 5e4) & (steps <= s0)
        print(run, f"q_mean around {s0 / 1e6:.1f}M steps: {q[sel].mean():.1f}")
print("wrote images/fig_2048_qmean.png fig_2048_training.png fig_astro_approaches.png fig_astro_finetune.png fig_astro_roundrobin.png")

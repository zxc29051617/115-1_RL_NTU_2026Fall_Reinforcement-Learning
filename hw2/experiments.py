"""Report experiments for HW2 (not part of the submission).

Usage:
    python experiments.py prediction     # bias / variance over 50 seeds (MC vs TD(0))
    python experiments.py control        # learning / loss curves for MC, SARSA, Q-Learning
Figures are logged to Weights & Biases and also saved under report_figs/.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from algorithms import (
    MonteCarloPrediction,
    TDPrediction,
    MonteCarloPolicyIteration,
    SARSA,
    Q_Learning,
)
from gridworld import GridWorld

PROJECT = "rl-hw2"
FIG_DIR = "report_figs"

# same settings as main.py
STEP_REWARD, GOAL_REWARD, TRAP_REWARD = -0.1, 1.0, -1.0
INIT_POS = [0]
DISCOUNT_FACTOR = 0.9
MAX_EPISODE = 300
LEARNING_RATE = 0.01
BUFFER_SIZE, UPDATE_FREQUENCY, SAMPLE_BATCH_SIZE = 10000, 200, 500

NUM_SEEDS = 50
EPSILONS = [0.1, 0.2, 0.3, 0.4]
CONTROL_EPISODES = {"MC": 100000, "SARSA": 100000, "Q-Learning": 50000}
WINDOW = 10


def make_world(init_pos=None):
    return GridWorld(
        "maze.txt",
        step_reward=STEP_REWARD,
        goal_reward=GOAL_REWARD,
        trap_reward=TRAP_REWARD,
        init_pos=init_pos,
    )


def rolling_mean(x, window=WINDOW):
    """R_m = mean of x[max(0, m-window+1) .. m]"""
    x = np.asarray(x, dtype=float)
    c = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - window + 1)
    return (c[idx + 1] - c[lo]) / (idx + 1 - lo)


# ------------------------------------------------------------------ prediction
def run_prediction():
    gt = np.load("sample_solutions/prediction_GT.npy")
    values = {"MC": [], "TD(0)": []}
    for seed in range(NUM_SEEDS):
        world = make_world(INIT_POS)
        mc = MonteCarloPrediction(world, discount_factor=DISCOUNT_FACTOR, max_episode=MAX_EPISODE, seed=seed)
        mc.run()
        values["MC"].append(mc.get_all_state_values().copy())

        world = make_world(INIT_POS)
        td = TDPrediction(world, learning_rate=LEARNING_RATE, discount_factor=DISCOUNT_FACTOR,
                          max_episode=MAX_EPISODE, seed=seed)
        td.run()
        values["TD(0)"].append(td.get_all_state_values().copy())

    stats = {}
    for name, v in values.items():
        v = np.array(v)
        avg = v.mean(axis=0)
        stats[name] = {"bias": avg - gt, "variance": ((v - avg) ** 2).mean(axis=0)}  # 1/n variance

    os.makedirs(FIG_DIR, exist_ok=True)
    states = np.arange(len(gt))
    run = wandb.init(project=PROJECT, name="prediction_bias_variance",
                     config={"seeds": NUM_SEEDS, "max_episode": MAX_EPISODE, "lr": LEARNING_RATE,
                             "gamma": DISCOUNT_FACTOR})
    for key in ["bias", "variance"]:
        fig, ax = plt.subplots(figsize=(9, 4))
        w = 0.4
        for k, name in enumerate(stats):
            ax.bar(states + (k - 0.5) * w, stats[name][key], w, label=name)
        ax.set_xlabel("state")
        ax.set_ylabel(key)
        ax.set_title(f"{key} per state ({NUM_SEEDS} seeds)")
        ax.set_xticks(states)
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/prediction_{key}.png", dpi=150)
        run.log({f"prediction_{key}": wandb.Image(fig)})
        plt.close(fig)

    table = wandb.Table(columns=["state", "GT", "MC_bias", "TD_bias", "MC_var", "TD_var"])
    for s in states:
        table.add_data(int(s), float(gt[s]), float(stats["MC"]["bias"][s]), float(stats["TD(0)"]["bias"][s]),
                       float(stats["MC"]["variance"][s]), float(stats["TD(0)"]["variance"][s]))
    run.log({"prediction_table": table})
    summary = {}
    for name in stats:
        summary[f"{name}/mean_abs_bias"] = float(np.abs(stats[name]["bias"]).mean())
        summary[f"{name}/mean_variance"] = float(stats[name]["variance"].mean())
    run.summary.update(summary)
    run.finish()
    np.savez(f"{FIG_DIR}/prediction_stats.npz", gt=gt,
             mc_bias=stats["MC"]["bias"], mc_var=stats["MC"]["variance"],
             td_bias=stats["TD(0)"]["bias"], td_var=stats["TD(0)"]["variance"])
    for k, v in summary.items():
        sys.stderr.write(f"{k}: {v:.6f}\n")


# --------------------------------------------------------------------- control
def build_agent(name, world, eps):
    if name == "MC":
        return MonteCarloPolicyIteration(world, discount_factor=DISCOUNT_FACTOR, learning_rate=LEARNING_RATE,
                                         epsilon=eps)
    if name == "SARSA":
        return SARSA(world, discount_factor=DISCOUNT_FACTOR, learning_rate=LEARNING_RATE, epsilon=eps)
    return Q_Learning(world, discount_factor=DISCOUNT_FACTOR, learning_rate=LEARNING_RATE, epsilon=eps,
                      buffer_size=BUFFER_SIZE, update_frequency=UPDATE_FREQUENCY,
                      sample_batch_size=SAMPLE_BATCH_SIZE)


def run_control(log_every=100):
    os.makedirs(FIG_DIR, exist_ok=True)
    for name, episodes in CONTROL_EPISODES.items():
        curves = {}
        for eps in EPSILONS:
            agent = build_agent(name, make_world(), eps)
            agent.run(max_episode=episodes)
            curves[eps] = {"return": rolling_mean(agent.return_history),
                           "loss": rolling_mean(agent.loss_history)}
            sys.stderr.write(f"{name} eps={eps} done\n")

        run = wandb.init(project=PROJECT, name=f"control_{name}",
                         config={"algorithm": name, "episodes": episodes, "lr": LEARNING_RATE,
                                 "gamma": DISCOUNT_FACTOR, "epsilons": EPSILONS, "window": WINDOW})
        for m in range(0, episodes, log_every):
            row = {}
            for eps in EPSILONS:
                row[f"return/eps={eps}"] = float(curves[eps]["return"][m])
                row[f"loss/eps={eps}"] = float(curves[eps]["loss"][m])
            run.log(row, step=m)
        run.finish()

        for key, ylabel in [("return", "avg return of last 10 episodes"),
                            ("loss", "avg |estimation loss| of last 10 episodes")]:
            fig, ax = plt.subplots(figsize=(8, 4))
            for eps in EPSILONS:
                ax.plot(curves[eps][key], label=f"eps={eps}", linewidth=0.8)
            ax.set_xlabel("episode")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{name}: {key} curve")
            if key == "loss":
                ax.set_yscale("log")
            ax.legend()
            fig.tight_layout()
            fig.savefig(f"{FIG_DIR}/{name}_{key}.png", dpi=150)
            plt.close(fig)
        np.savez(f"{FIG_DIR}/{name}_curves.npz",
                 **{f"{k}_{eps}": curves[eps][k] for eps in EPSILONS for k in ("return", "loss")})


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("prediction", "control"):
        sys.exit(__doc__)
    run_prediction() if sys.argv[1] == "prediction" else run_control()

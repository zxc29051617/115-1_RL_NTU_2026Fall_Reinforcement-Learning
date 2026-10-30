"""Report Q1/Q2: Monte Carlo evaluation of Q^pi(s, a) for pi = argmax Q, compared with
the network's own Q(s, a), for a DQN and a Double DQN model.

Q^pi(s, a) = E[ sum_t gamma^t r_t | start in s, take a, then follow pi ].
The only randomness is where the next tile spawns (and whether it is a 2 or a 4), so
for each (s, a) we restore the board s in N copies of the env, give each copy its own
spawn seed, take a, then play pi greedily until the episode ends. The returns use the
same reward and gamma the networks were trained on (envs/train_2048_env.py: log2 of
the merge score, -10 and episode end on an illegal move). The estimate is the mean of
the N returns, reported with a 95% confidence interval mean +- 1.96 * std / sqrt(N).

States: the ones pi itself visits. For each model, play `episodes` greedy games and
take every `every`-th state, with a = pi(s).

    python mc_eval.py                       # writes report_figs/mc_q.csv and the plots
"""
import argparse
import csv

import numpy as np
import torch as th
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import DQN

from envs.train_2048_env import My2048Env, stack

MODELS = {
    "DQN": "models/model_2048_dqn_v2.zip",
    "Double DQN": "models/model_2048_ddqn_v2.zip",
}


def greedy_actions(model, boards):
    obs = th.as_tensor(np.stack([stack(b) for b in boards]), dtype=th.float32, device=model.device)
    with th.no_grad():
        return model.q_net(obs).argmax(dim=1).cpu().numpy()


def predicted_q(model, board):
    obs = th.as_tensor(stack(board)[None], dtype=th.float32, device=model.device)
    with th.no_grad():
        return model.q_net(obs)[0].cpu().numpy()


def visited_states(model, episodes, every):
    """(episode, step, board, highest tile) for every `every`-th state of greedy games."""
    states = []
    env = My2048Env()
    for ep in range(episodes):
        env.reset(seed=10_000 + ep)
        step, done = 0, False
        while not done:
            if step % every == 0:
                states.append((ep, step, env.Matrix.copy(), int(env.highest())))
            a = greedy_actions(model, [env.Matrix])[0]
            _, _, done, _, _ = env.step(a)
            step += 1
    return states


def mc_returns(model, board, action, n, gamma, seed, max_steps=20_000):
    """Discounted returns of n rollouts: take `action` in `board`, then follow pi."""
    envs = []
    for k in range(n):
        env = My2048Env()
        env.seed(seed + k)  # each copy spawns tiles from its own random stream
        env.Matrix = board.copy()
        envs.append(env)
    returns = np.zeros(n)
    discount = np.ones(n)
    alive = np.ones(n, dtype=bool)
    actions = np.full(n, action)
    for _ in range(max_steps):
        for k in np.flatnonzero(alive):
            _, r, done, _, _ = envs[k].step(actions[k])
            returns[k] += discount[k] * r
            discount[k] *= gamma
            alive[k] = not done
        if not alive.any():
            break
        idx = np.flatnonzero(alive)
        actions[idx] = greedy_actions(model, [envs[k].Matrix for k in idx])
    return returns


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--rollouts", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if th.cuda.is_available() else "cpu"
    rows = []
    for name, path in MODELS.items():
        model = DQN.load(path, device=device)
        states = visited_states(model, args.episodes, args.every)
        print(f"{name}: {len(states)} states, gamma {model.gamma}", flush=True)
        for i, (ep, step, board, highest) in enumerate(states):
            q = predicted_q(model, board)
            a = int(q.argmax())
            g = mc_returns(model, board, a, args.rollouts, model.gamma, seed=1_000_000 * (i + 1))
            ci = 1.96 * g.std(ddof=1) / np.sqrt(len(g))
            rows.append(dict(model=name, episode=ep, step=step, highest=highest, action=a,
                             q_pred=float(q[a]), mc_mean=float(g.mean()), mc_std=float(g.std(ddof=1)),
                             mc_ci95=float(ci), n=len(g)))
            print(f"  ep {ep} step {step:4d} highest {highest:4d}: Q {q[a]:7.2f}  MC {g.mean():7.2f} +- {ci:5.2f}", flush=True)

    with open("report_figs/mc_q.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Predicted Q vs MC estimate, one panel per model
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 5), sharex=True, sharey=True)
    for ax, name in zip(axes, MODELS):
        r = [x for x in rows if x["model"] == name]
        mc = np.array([x["mc_mean"] for x in r]); ci = np.array([x["mc_ci95"] for x in r])
        qp = np.array([x["q_pred"] for x in r])
        ax.errorbar(mc, qp, xerr=ci, fmt="o", ms=4, alpha=0.7)
        lim = [min(mc.min(), qp.min()) - 5, max(mc.max(), qp.max()) + 5]
        ax.plot(lim, lim, "k--", lw=1, label="Q = MC")
        bias = (qp - mc).mean()
        ax.set_title(f"{name}: mean(Q - MC) = {bias:+.1f}")
        ax.set_xlabel("MC estimate of Q^pi(s, pi(s))  (95% CI)")
        ax.legend()
    axes[0].set_ylabel("network Q(s, pi(s))")
    fig.tight_layout()
    fig.savefig("report_figs/q_vs_mc_scatter.png", dpi=150)

    # Along the first trajectory of each model
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 4), sharey=True)
    for ax, name in zip(axes, MODELS):
        r = [x for x in rows if x["model"] == name and x["episode"] == 0]
        steps = [x["step"] for x in r]
        ax.plot(steps, [x["q_pred"] for x in r], "o-", label="network Q")
        mc = np.array([x["mc_mean"] for x in r]); ci = np.array([x["mc_ci95"] for x in r])
        ax.plot(steps, mc, "s-", label="MC estimate")
        ax.fill_between(steps, mc - ci, mc + ci, alpha=0.3)
        ax.set_title(f"{name}, one greedy game")
        ax.set_xlabel("move number")
        ax.legend()
    axes[0].set_ylabel("value of (s, pi(s))")
    fig.tight_layout()
    fig.savefig("report_figs/q_vs_mc_trajectory.png", dpi=150)
    print("wrote report_figs/mc_q.csv, q_vs_mc_scatter.png, q_vs_mc_trajectory.png")

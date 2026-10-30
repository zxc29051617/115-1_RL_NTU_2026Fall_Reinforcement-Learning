"""Re-plot saved learning curves (no training). Usage: python -I make_figs.py <report_figs dir> <out images dir>"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

figs, out = sys.argv[1], sys.argv[2]
EPS = [0.1, 0.2, 0.3, 0.4]
COL = {0.1: "tab:blue", 0.2: "tab:orange", 0.3: "tab:green", 0.4: "tab:red"}
for algo in ["MC", "SARSA", "Q-Learning"]:
    z = np.load(f"{figs}/{algo}_curves.npz")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for e in EPS:
        x = z[f"return_{e}"]
        ax[0].plot(x[:1500], color=COL[e], lw=0.8, label=f"eps={e}")
        nb = len(x) // 1000
        b = x[:nb * 1000].reshape(nb, 1000).mean(axis=1)
        ax[1].plot((np.arange(nb) + 0.5) * 1000, b, color=COL[e], lw=1.0, label=f"eps={e}")
    ax[0].set_ylim(-12, 1.2)
    ax[0].set_xlabel("episode"); ax[0].set_ylabel("rolling-10 return (y clipped at -12)")
    ax[0].set_title(f"{algo}: first 1500 episodes"); ax[0].legend(loc="lower right")
    ax[1].set_ylim(-0.3, 0.45)
    ax[1].set_xlabel("episode"); ax[1].set_ylabel("block mean of rolling-10 return (y clipped)")
    ax[1].set_title(f"{algo}: 1000-episode block means"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{out}/{algo}_return_zoom.png", dpi=150); plt.close(fig)

print("## 10000-episode block means (loss | return)")
for algo in ["MC", "SARSA", "Q-Learning"]:
    z = np.load(f"{figs}/{algo}_curves.npz")
    for key in ["loss", "return"]:
        for e in EPS:
            x = z[f"{key}_{e}"]
            nb = len(x) // 10000
            b = x[:nb * 10000].reshape(nb, 10000).mean(axis=1)
            print(algo, key, e, " ".join(f"{v:.4g}" for v in b))

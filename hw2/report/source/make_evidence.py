"""Summarise saved experiment data (no training is run). Usage: python -I make_evidence.py <report_figs dir>"""
import sys
import numpy as np

figs = sys.argv[1]
EPS = [0.1, 0.2, 0.3, 0.4]

# ---------------- Q1
d = np.load(f"{figs}/prediction_stats.npz")
gt, mb, mv, tb, tv = d["gt"], d["mc_bias"], d["mc_var"], d["td_bias"], d["td_var"]
print("## Q1 per-state table (n=50 seeds, variance uses 1/n)")
print("| state | GT | MC bias | TD bias | MC var | TD var | MC bias z=bias/sqrt(var/50) |")
print("|---|---|---|---|---|---|---|")
for s in range(len(gt)):
    z = mb[s] / np.sqrt(mv[s] / 50) if mv[s] > 0 else float("nan")
    print(f"| {s} | {gt[s]:.4f} | {mb[s]:+.4f} | {tb[s]:+.4f} | {mv[s]:.6f} | {tv[s]:.6f} | {z:+.2f} |")
print()
print(f"mean|bias| MC={abs(mb).mean():.5f} TD={abs(tb).mean():.5f}; mean var MC={mv.mean():.6f} TD={tv.mean():.6f}")
print(f"max|bias| MC={abs(mb).max():.5f}@{abs(mb).argmax()} TD={abs(tb).max():.5f}@{abs(tb).argmax()}; "
      f"max var MC={mv.max():.6f}@{mv.argmax()} TD={tv.max():.6f}@{tv.argmax()}")
print(f"states with MC var > TD var: {[int(s) for s in np.where(mv > tv)[0]]}")
print(f"states with TD var > MC var: {[int(s) for s in np.where(tv > mv)[0]]}")
print(f"TD bias sign positive in states 0-6: {bool((tb[:7] > 0).all())}, range {tb[:7].min():.4f}..{tb[:7].max():.4f}")
print(f"TD bias > 0 in {int((tb > 0).sum())} of 22 states; negative in {[int(s) for s in np.where(tb < 0)[0]]}")
for s, name in [(21, "goal"), (16, "trap")]:
    est = gt[s] + tb[s]
    k = np.log(1 - abs(est) / 1.0) / np.log(0.99)
    print(f"TD terminal state {s} ({name}): mean est={est:.4f}; if V=+-(1-(1-0.01)^k) then k~{k:.0f} updates")
print()

# ---------------- Q2 / Q3
wins = [("ep 0-99", 0, 100), ("ep 100-999", 100, 1000), ("ep 1000-9999", 1000, 10000)]
for key, title in [("return", "Q2 learning curve (rolling-10 undiscounted return)"),
                   ("loss", "Q3 loss curve (rolling-10 mean |estimation loss|)")]:
    print(f"## {title}: mean of the saved rolling-10 curve over episode windows")
    print("| algo | eps | n_ep | min | ep 0-99 | ep 100-999 | ep 1000-9999 | last 10000 (mean +- std of ten 1000-ep block means) |")
    print("|---|---|---|---|---|---|---|---|")
    for algo in ["MC", "SARSA", "Q-Learning"]:
        z = np.load(f"{figs}/{algo}_curves.npz")
        for e in EPS:
            x = z[f"{key}_{e}"]
            w = [x[a:b].mean() for _, a, b in wins]
            last = x[-10000:]
            blocks = last[:len(last) // 1000 * 1000].reshape(-1, 1000).mean(axis=1)
            fmt = (lambda v: f"{v:.4f}") if key == "return" else (lambda v: f"{v:.5f}")
            print(f"| {algo} | {e} | {len(x)} | {fmt(x.min())} | {fmt(w[0])} | {fmt(w[1])} | {fmt(w[2])} | "
                  f"{fmt(last.mean())} +- {fmt(blocks.std())} |")
    print()
print("## extra: Q-Learning loss, last 10000 episodes, scientific notation")
z = np.load(f"{figs}/Q-Learning_curves.npz")
for e in EPS:
    print(f"eps={e}: mean={z[f'loss_{e}'][-10000:].mean():.3e}  max={z[f'loss_{e}'][-10000:].max():.3e}  "
          f"episode idx where rolling loss first < 1e-3 and stays <1e-2 afterwards: ", end="")
    x = z[f"loss_{e}"]
    idx = np.where(x < 1e-3)[0]
    print(int(idx[0]) if len(idx) else None)
print()
print("## extra: first episode whose rolling-10 return >= 0 (any time)")
for algo in ["MC", "SARSA", "Q-Learning"]:
    z = np.load(f"{figs}/{algo}_curves.npz")
    print(algo, {e: (int(np.where(z[f'return_{e}'] >= 0)[0][0]) if (z[f'return_{e}'] >= 0).any() else None) for e in EPS})

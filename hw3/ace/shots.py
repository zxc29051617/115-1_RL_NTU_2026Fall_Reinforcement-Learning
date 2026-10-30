"""Our shot accuracy by firing distance, and when the first shot is fired.

    python shots.py --bot rusher --seeds 1000 1300
"""
import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool

sys.path.insert(0, ".")
import numpy as np
from envs.game import AstroPartyGame, decode_action
from models.rusher_bot import rusher_bot_action
from models.sniper_bot import sniper_bot_action

BOTS = {"rusher": rusher_bot_action, "sniper": sniper_bot_action}


def run(args):
    seed, bot, kw = args
    from ace_bot import Ace
    me, opp = Ace(**kw), BOTS[bot]
    g = AstroPartyGame()
    g.reset(seed)
    live = {}      # id(bullet) -> (fire tick, distance, opponent mode)
    shots = []     # (distance, mode, hit, tick)
    first_shot = None
    first_close = None
    while not (g.done or g.truncated):
        a1, a2 = me(g.observe("ship1")), opp(g.observe("ship2"))
        before = {id(b) for b in g.bullets}
        s1, s2 = g.ships["ship1"], g.ships["ship2"]
        d = float(np.hypot(*(s1.pos - s2.pos)))
        if first_close is None and s1.mode == "ship" and s2.mode == "ship" and d < 300:
            first_close = g.t
        ev = g.step({"ship1": decode_action(a1), "ship2": decode_action(a2)})
        hit_now = any(e.by == "ship1" and e.kind in ("eject", "kill") for e in ev)
        now = {id(b): b for b in g.bullets}
        for bid, b in now.items():
            if bid not in before and b.owner == "ship1":
                live[bid] = (g.t, d, s2.mode)
                if first_shot is None:
                    first_shot = (g.t, round(d))
        for bid in list(live):
            if bid not in now:
                tk, dd, mode = live.pop(bid)
                shots.append((dd, mode, hit_now, tk))
                hit_now = False  # attribute one hit per tick
    return shots, first_shot, first_close


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", default="rusher")
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1300])
    ap.add_argument("--kw", default="{}")
    args = ap.parse_args()
    kw = json.loads(args.kw)
    with Pool(10) as p:
        res = p.map(run, [(s, args.bot, kw) for s in range(*args.seeds)], chunksize=4)
    by = defaultdict(lambda: [0, 0])
    for shots, _, _ in res:
        for dd, mode, hit, _ in shots:
            key = (mode, int(dd // 150) * 150)
            by[key][0] += 1
            by[key][1] += hit
    for key in sorted(by):
        n, h = by[key]
        print(f"  target {key[0]:9s} dist {key[1]:4d}-{key[1]+150:4d}: shots {n:5d}  hit {h/n:.2f}")
    fs = [f for _, f, _ in res if f]
    print("first shot tick (median, 90%):", np.median([f[0] for f in fs]), np.percentile([f[0] for f in fs], 90),
          " distance median:", np.median([f[1] for f in fs]))
    fc = [c for _, _, c in res if c is not None]
    print(f"games where ships came within 300 px before anyone was hit: {len(fc)}/{len(res)}")

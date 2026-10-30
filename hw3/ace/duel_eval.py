"""Evaluate a controller (ship1) against the TA bots with the grading rules.

    python duel_eval.py [--seeds 0 200] [--bots rusher sniper] [--kw '{"d_min": 500}']
"""
import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, ".")  # run from astro_party/
from envs.game import AstroPartyGame, decode_action
from models.rusher_bot import rusher_bot_action
from models.sniper_bot import sniper_bot_action

BOTS = {"rusher": rusher_bot_action, "sniper": sniper_bot_action}


def play(args):
    seed, bot_name, kw = args
    from ace_bot import Ace
    me = Ace(**kw)
    opp = BOTS[bot_name]
    g = AstroPartyGame()
    g.reset(seed)
    seq = []
    while not (g.done or g.truncated):
        a1 = me(g.observe("ship1"))
        a2 = opp(g.observe("ship2"))
        for e in g.step({"ship1": decode_action(a1), "ship2": decode_action(a2)}):
            if e.kind in ("eject", "kill", "respawn", "pickup"):
                seq.append(("me" if e.by == "ship1" else "op") + "_" + e.kind)
    s1, s2 = g.ships["ship1"], g.ships["ship2"]
    result = "W" if s1.alive and not s2.alive else ("D" if s1.alive and s2.alive else "L")
    return seed, bot_name, result, g.t, " > ".join(seq[:6])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 200])
    ap.add_argument("--bots", nargs="+", default=["rusher", "sniper"])
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()
    kw = json.loads(args.kw)
    jobs = [(s, b, kw) for b in args.bots for s in range(*args.seeds)]
    t0 = time.time()
    with Pool(args.procs) as p:
        res = p.map(play, jobs, chunksize=4)
    for b in args.bots:
        r = [x for x in res if x[1] == b]
        c = Counter(x[2] for x in r)
        n = len(r)
        print(f"{b:6s}: win {c['W']/n:.3f}  draw {c['D']/n:.3f}  loss {c['L']/n:.3f}  (n={n}, mean len {sum(x[3] for x in r)/n:.0f})")
        lost = Counter(x[4] for x in r if x[2] != "W")
        for k, v in lost.most_common(args.show):
            print(f"      {v:3d}  {k}")
    print(f"[{time.time()-t0:.0f}s]")

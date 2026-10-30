"""Diagnose Ace failures: how we get hit, and why hunts fail.

    python diag.py hits  --bot sniper --seeds 1000 1500
    python diag.py hunts --bot sniper --seeds 1000 1500
"""
import argparse
import json
import math
import sys
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, ".")
import numpy as np
from envs.game import AstroPartyGame, decode_action
from models.rusher_bot import rusher_bot_action
from models.sniper_bot import sniper_bot_action

BOTS = {"rusher": rusher_bot_action, "sniper": sniper_bot_action}


def run(args):
    seed, bot, kw, mode = args
    from ace_bot import Ace, State
    me = Ace(**kw)
    opp = BOTS[bot]
    g = AstroPartyGame()
    g.reset(seed)
    fired_at = {}   # id(bullet) -> (tick, shooter pos, target pos)
    out = []
    hunt = None
    while not (g.done or g.truncated):
        o1 = g.observe("ship1")
        a1 = me(o1)
        a2 = opp(g.observe("ship2"))
        before = {id(b) for b in g.bullets}
        s1, s2 = g.ships["ship1"], g.ships["ship2"]
        pre = dict(t=g.t, d=float(np.hypot(*(s1.pos - s2.pos))), me_speed=float(np.hypot(*s1.vel)),
                   me_astro=s1.mode == "astronaut", opp_astro=s2.mode == "astronaut",
                   me_pos=s1.pos.copy(), op_pos=s2.pos.copy(), opp_laser=s2.weapon == "laser")
        n_threat = len(me.threats(State(o1)))
        hist = (hist if 'hist' in dir() else [])[-40:] + [(me.mode, me.dodging, round(pre["d"]))]
        ev = g.step({"ship1": decode_action(a1), "ship2": decode_action(a2)})
        for b in g.bullets:
            if id(b) not in before:
                fired_at[id(b)] = (g.t, b.owner)
        for e in ev:
            if mode == "first" and e.kind == "eject" and e.target == "ship1" and not out:
                ages = [g.t - tk for bid, (tk, ow) in fired_at.items() if ow == "ship2" and bid not in {id(b) for b in g.bullets}]
                mp = pre["me_pos"]
                edge = min(mp[0], 1200 - mp[0], mp[1], 800 - mp[1])
                out.append(dict(t=pre["t"], d=round(pre["d"]), opp_laser=pre["opp_laser"], n_threat=n_threat,
                                speed=round(pre["me_speed"]), age=min(ages) if ages else None,
                                edge=round(float(edge)), planet=round(float(np.hypot(mp[0]-600, mp[1]-400))),
                                opp_astro_before=pre["opp_astro"],
                                modes=" ".join(sorted(set(m for m, _, _ in hist[-40:]))),
                                dodged=sum(dg for _, dg, _ in hist[-40:]),
                                d40=hist[0][2]))
            if mode == "hits" and e.kind in ("eject", "kill") and e.target == "ship1":
                # which enemy bullet vanished this tick?
                ages = [g.t - tk for bid, (tk, ow) in fired_at.items() if ow == "ship2" and bid not in {id(b) for b in g.bullets}]
                out.append(dict(kind=e.kind, d=round(pre["d"]), me_astro=pre["me_astro"], opp_laser=pre["opp_laser"],
                                n_threat=n_threat, speed=round(pre["me_speed"]),
                                age=min(ages) if ages else None))
            if mode == "hunts" and e.kind == "eject" and e.by == "ship1":
                hunt = dict(start=g.t, path=[])
            if mode == "hunts" and e.kind == "respawn" and e.by == "ship2" and hunt is not None:
                out.append(hunt)
                hunt = None
        if mode == "hunts" and hunt is not None and (g.t - hunt["start"]) % 10 == 0:
            hunt["path"].append((g.t - hunt["start"], [round(float(v)) for v in s1.pos], [round(float(v)) for v in s2.pos],
                                 round(float(np.hypot(*s1.vel))), len([b for b in g.bullets if b.owner == "ship1"])))
        # forget dead bullets
        alive = {id(b) for b in g.bullets}
        fired_at = {k: v for k, v in fired_at.items() if k in alive or g.t - v[0] < 2}
    return seed, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["hits", "hunts", "first"])
    ap.add_argument("--bot", default="sniper")
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1500])
    ap.add_argument("--kw", default="{}")
    args = ap.parse_args()
    kw = json.loads(args.kw)
    with Pool(10) as p:
        res = p.map(run, [(s, args.bot, kw, args.mode) for s in range(*args.seeds)], chunksize=4)
    if args.mode == "first":
        rows = [(sd, h[0]) for sd, h in res if h]
        print(f"{len(rows)} games where our ship got hit at least once")
        for sd, h in sorted(rows, key=lambda r: r[1]["d"]):
            print("  seed", sd, h)
    elif args.mode == "hits":
        hits = [h for _, hs in res for h in hs]
        print(f"{len(hits)} times hit")
        print(" by kind/astro:", Counter((h["kind"], h["me_astro"]) for h in hits))
        print(" opp had laser:", sum(h["opp_laser"] for h in hits))
        print(" bullet age (steps) when it hit:", sorted(h["age"] for h in hits if h["age"] is not None))
        print(" ship distance:", sorted(h["d"] for h in hits))
        print(" threats seen the step before:", Counter(h["n_threat"] for h in hits))
    else:
        fails = [(s, h) for s, hs in res for h in hs]
        print(f"{len(fails)} failed hunts (enemy pilot respawned)")
        for s, h in fails[:3]:
            print(f"seed {s}:")
            for row in h["path"]:
                print("   ", row)

"""Win rates of controller variants (ace_v2.Ace(**kw)) against the TA bots and two of our
earlier RL models (stand-ins for classmates in the round robin). Run from astro_party/:

    python ../../ace/variant_eval.py --kw '{"dodge_keep_aim": true}' --n 100
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, ".")
import numpy as np
from envs.game import AstroPartyGame, decode_action
from models.rusher_bot import rusher_bot_action
from models.sniper_bot import sniper_bot_action

NN = {"nn_old": "models/model_astro_party_ppo_sp_v2_pool20.zip", "nn_bc4": "models/model_astro_party_ppo_bc_v4_ep26.zip"}
OPP = {}


def init():
    import torch as th
    from stable_baselines3 import PPO
    th.set_num_threads(1)
    OPP["rusher"], OPP["sniper"] = rusher_bot_action, sniper_bot_action
    for k, path in NN.items():
        m = PPO.load(path, device="cpu")
        OPP[k] = (lambda mm: (lambda o: mm.predict(o, deterministic=True)[0]))(m)


def play(job):
    seed, opp_name, kw = job
    from ace_v2 import Ace
    me, opp = Ace(**kw), OPP[opp_name]
    g = AstroPartyGame()
    g.reset(seed)
    while not (g.done or g.truncated):
        a1, a2 = me(g.observe("ship1")), opp(g.observe("ship2"))
        g.step({"ship1": decode_action(a1), "ship2": decode_action(a2)})
    s1, s2 = g.ships["ship1"], g.ships["ship2"]
    return opp_name, ("W" if s1.alive and not s2.alive else ("D" if s1.alive and s2.alive else "L"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--opps", nargs="+", default=["rusher", "sniper", "nn_old", "nn_bc4"])
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    kw = json.loads(args.kw)
    jobs = [(s, o, kw) for o in args.opps for s in range(args.seed_base, args.seed_base + args.n)]
    t0 = time.time()
    with Pool(args.procs, initializer=init) as p:
        res = p.map(play, jobs, chunksize=5)
    out = []
    for o in args.opps:
        r = [x for _, x in res if _ == o]
        out.append(f"{o} {r.count('W') / len(r):.0%}" + (f" (draw {r.count('D') / len(r):.0%})" if r.count('D') else ""))
    print(f"{json.dumps(kw):60s} " + " | ".join(out) + f"   [{time.time() - t0:.0f}s]", flush=True)

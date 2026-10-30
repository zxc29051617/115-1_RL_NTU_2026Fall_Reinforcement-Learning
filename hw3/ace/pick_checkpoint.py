"""Score saved checkpoints on seeds no training-time evaluation used (2000-2199 by default):
win rate against the two TA bots, and against our two earlier RL models (stand-ins for
classmates in the round robin). Run from astro_party/:

    python ../../ace/pick_checkpoint.py models/model_astro_party_ppo_ace_v2_ep*.zip
"""
import argparse
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, ".")
from envs.eval_astro_party_env import AstroPartyEvalEnv
from eval_astro_party import decode_action
from models.rusher_bot import rusher_bot_action
from models.sniper_bot import sniper_bot_action

NN = {"nn_old": "models/model_astro_party_ppo_sp_v2_pool20.zip", "nn_bc4": "models/model_astro_party_ppo_bc_v4_ep26.zip"}
OPP, MODELS = {}, {}


def init():
    import torch as th
    from stable_baselines3 import PPO
    th.set_num_threads(1)
    OPP["rusher"], OPP["sniper"] = rusher_bot_action, sniper_bot_action
    for k, path in NN.items():
        m = PPO.load(path, device="cpu")
        OPP[k] = (lambda mm: (lambda o: mm.predict(o, deterministic=True)[0]))(m)


def play(job):
    """One duel, exactly as eval_astro_party.play() runs it (our model is ship1)."""
    path, opp_name, seed = job
    if path not in MODELS:
        from stable_baselines3 import PPO
        MODELS[path] = PPO.load(path, device="cpu")
    model, opp = MODELS[path], OPP[opp_name]
    env = AstroPartyEvalEnv()
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs["ship1"], deterministic=True)
        obs, _, terms, truncs, _ = env.step({"ship1": decode_action(action), "ship2": decode_action(opp(obs["ship2"]))})
        done = terms["ship1"] or truncs["ship1"]
    won = env.ships["ship1"].alive and not env.ships["ship2"].alive
    env.close()
    return path, opp_name, won


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--n-bots", type=int, default=200)
    ap.add_argument("--n-nn", type=int, default=100)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    opps = {"rusher": args.n_bots, "sniper": args.n_bots, "nn_old": args.n_nn, "nn_bc4": args.n_nn}
    opps = {o: n for o, n in opps.items() if n > 0}
    jobs = [(p, o, s) for p in args.paths for o, n in opps.items() for s in range(args.seed_base, args.seed_base + n)]
    t0 = time.time()
    with Pool(args.procs, initializer=init) as pool:
        res = pool.map(play, jobs, chunksize=10)
    for p in args.paths:
        row = []
        for o, n in opps.items():
            wins = sum(w for pp, oo, w in res if pp == p and oo == o)
            row.append(f"{o} {wins / n:.1%}")
        print(f"{p.split('/')[-1]:45s} " + " | ".join(row), flush=True)
    print(f"[{time.time() - t0:.0f}s]")

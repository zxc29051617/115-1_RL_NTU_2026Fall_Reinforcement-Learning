"""Report Q5: PPO vs SAC on Astro Party under identical conditions.

Hypothesis: SAC reuses old transitions from its replay buffer, so per environment
step it should learn to aim and win faster than on-policy PPO, which throws each
batch away after a few epochs.

Both algorithms get the same everything except the algorithm: same training env and
shaped reward (envs/train_astro_party_env.py, no expert shaping), same opponent mix,
same network (AimFeatures + 256x256 for the policy and for the value/Q nets), same
number of env steps, and the same evaluation (eval env, deterministic actions, fixed
seeds) every `eval_every` steps. Results go to logs/compare_<algo>_seed<k>.csv.

    python compare_algos.py --algo ppo --seed 0
    python compare_algos.py --algo sac --seed 0
"""
import argparse
import csv
import time

import torch as th
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from train_astro_party import AimFeatures, MixedOpponentEnv, evaluate, passive_bot_action
from models.rusher_bot import rusher_bot_action

MIX = {"passive": 0.5, "rusher": 0.5}
NET = [256, 256]
COMMON = dict(gamma=0.995, learning_rate=3e-4, verbose=0)
ALGOS = {
    "ppo": (PPO, dict(n_steps=1024, batch_size=1024, n_epochs=10, ent_coef=0.001,
                      policy_kwargs=dict(features_extractor_class=AimFeatures, net_arch=dict(pi=NET, vf=NET)))),
    "sac": (SAC, dict(buffer_size=1_000_000, batch_size=256, learning_starts=10_000,
                      train_freq=1, gradient_steps=1,  # one update per env step, i.e. per n_envs transitions
                      policy_kwargs=dict(features_extractor_class=AimFeatures, net_arch=dict(pi=NET, qf=NET)))),
}


def make_env():
    return Monitor(MixedOpponentEnv(mix=MIX))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--envs", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    th.set_num_threads(2)
    algo_class, kwargs = ALGOS[args.algo]
    env = SubprocVecEnv([make_env for _ in range(args.envs)])
    device = "cpu" if args.algo == "ppo" else ("cuda" if th.cuda.is_available() else "cpu")
    model = algo_class("MlpPolicy", env, seed=args.seed, device=device,
                       tensorboard_log=f"compare_{args.algo}", **COMMON, **kwargs)

    out_path = f"logs/compare_{args.algo}_seed{args.seed}.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algo", "seed", "env_steps", "wall_s", "win_passive", "win_rusher"])
        start = time.time()
        while model.num_timesteps < args.steps:
            model.learn(total_timesteps=args.eval_every, reset_num_timesteps=False)
            win_passive, _ = evaluate(model, passive_bot_action, args.eval_episodes)
            win_rusher, _ = evaluate(model, rusher_bot_action, args.eval_episodes)
            row = [args.algo, args.seed, model.num_timesteps, round(time.time() - start), win_passive, win_rusher]
            writer.writerow(row)
            f.flush()
            print(*row, flush=True)
    model.save(f"models/compare_{args.algo}_seed{args.seed}")

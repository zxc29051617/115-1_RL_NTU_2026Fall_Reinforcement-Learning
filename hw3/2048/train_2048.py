import warnings
import time
import gymnasium as gym
from gymnasium.envs.registration import register

import wandb
from wandb.integration.sb3 import WandbCallback

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F

# ---------------------------------------------------------------- Double DQN
# DoubleDQN subclasses SB3's DQN and only overrides train(), so a model trained
# with it is saved as an ordinary DQN checkpoint and eval_2048.py loads it with
# plain DQN.load(). Keep it that way: change only how the network learns (the TD
# target, loss, ...); don't override predict(), since eval_2048.py would not see it.
#   DoubleDQN(..., double_q=False)  -> plain DQN (identical to SB3's DQN)
#   DoubleDQN(..., double_q=True)   -> Double DQN, once you implement the TODO below
# Both log train/q_mean (the average Q-value the network predicts for the actions
# it took) to TensorBoard, so you can compare how DQN and Double DQN estimate values.
# References: SB3's DQN (https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/dqn/dqn.py)
# and the Double DQN paper (https://arxiv.org/abs/1509.06461).

class DoubleDQN(DQN):
    def __init__(self, *args, double_q: bool = True, schedule_timesteps: int = None, **kwargs):
        self.double_q = double_q
        # train() calls learn() once per epoch, and SB3 restarts the exploration / lr
        # schedules on every learn() call. With schedule_timesteps set, the schedules
        # run over the whole training run instead.
        self.schedule_timesteps = schedule_timesteps
        super().__init__(*args, **kwargs)

    def _update_current_progress_remaining(self, num_timesteps: int, total_timesteps: int) -> None:
        super()._update_current_progress_remaining(num_timesteps, self.schedule_timesteps or total_timesteps)

    def next_q_values(self, next_observations: th.Tensor) -> th.Tensor:
        """Value of the next state used in the TD target, shape (batch, 1)."""
        next_q_target = self.q_net_target(next_observations)  # (batch, n_actions), target network
        if not self.double_q:
            # DQN: the target network both chooses the best next action and evaluates it.
            next_q, _ = next_q_target.max(dim=1, keepdim=True)
            return next_q

        # TODO: Double DQN. Choose the best next action with the *online* network
        # (self.q_net), then evaluate that action with the *target* network
        # (next_q_target above). Return a (batch, 1) tensor.
        next_q_online = self.q_net(next_observations)  # (batch, n_actions), online network
        best_actions = next_q_online.argmax(dim=1, keepdim=True)  # (batch, 1), chosen by the online network
        next_q = th.gather(next_q_target, dim=1, index=best_actions)  # (batch, 1), valued by the target network
        return next_q

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # Same as stable_baselines3's DQN.train(), except that the next-state value
        # comes from next_q_values() above, and the mean predicted Q is logged.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses, q_means = [], []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                next_q = self.next_q_values(replay_data.next_observations)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())
            q_means.append(current_q_values.mean().item())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
        self.logger.record("train/q_mean", np.mean(q_means))


# ---------------------------------------------------------------- CNN features
# Whether a move is legal, and which tiles merge, depends only on pairs of
# neighbouring cells, so the first layer looks at horizontal (1x2) and vertical
# (2x1) neighbours, and the second layer at neighbours of those.
# It has to be defined in this file: eval_2048.py can only load it from here.
class Custom2048CNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256, channels: int = 128):
        super().__init__(observation_space, features_dim)
        in_ch = observation_space.shape[0]
        self.conv_h = nn.Conv2d(in_ch, channels, kernel_size=(1, 2))
        self.conv_v = nn.Conv2d(in_ch, channels, kernel_size=(2, 1))
        self.conv_hh = nn.Conv2d(channels, channels, kernel_size=(1, 2))
        self.conv_hv = nn.Conv2d(channels, channels, kernel_size=(2, 1))
        self.conv_vh = nn.Conv2d(channels, channels, kernel_size=(1, 2))
        self.conv_vv = nn.Conv2d(channels, channels, kernel_size=(2, 1))
        # sizes after each conv on a 4x4 board: h 4x3, v 3x4, hh 4x2, hv 3x3, vh 3x3, vv 2x4
        n_flat = channels * (12 + 12 + 8 + 9 + 9 + 8)
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs: th.Tensor) -> th.Tensor:
        h = F.relu(self.conv_h(obs))
        v = F.relu(self.conv_v(obs))
        feats = [h, v,
                 F.relu(self.conv_hh(h)), F.relu(self.conv_hv(h)),
                 F.relu(self.conv_vh(v)), F.relu(self.conv_vv(v))]
        return self.linear(th.cat([f.flatten(1) for f in feats], dim=1))


warnings.filterwarnings("ignore")
register(
    id='2048-v0',
    entry_point='envs:My2048Env'
)

# Set hyper params (configurations) for training
my_config = {
    "run_id": "dqn_v2",
    # 2048 must be trained with DQN. DoubleDQN (above) with double_q=False is
    # exactly SB3's DQN plus Q-value logging; set double_q=True once you've
    # implemented the Double DQN target there, and compare the two.
    "algorithm": DoubleDQN,
    "algorithm_kwargs": {
        "double_q": False,
        "buffer_size": 100_000,  # SB3's default (1M) needs ~4 GB of RAM for 2048's observations
        "learning_rate": 1e-4,
        "batch_size": 128,
        "learning_starts": 10_000,
        "target_update_interval": 5_000,
        "exploration_fraction": 0.2,
        "exploration_final_eps": 0.02,
        "train_freq": 1,  # one gradient step per env step, i.e. per 8 transitions (SB3 default: per 32)
        "policy_kwargs": dict(features_extractor_class=Custom2048CNN, net_arch=[256]),
        "schedule_timesteps": 40 * 50_000,  # = epoch_num * timesteps_per_epoch
    },
    "policy_network": "MlpPolicy",
    # Each run saves to its own file; copy the best one to models/model_2048.zip to submit
    "save_path": "models/model_2048_dqn_v2",
    "num_train_envs": 8,
    "epoch_num": 40,
    "timesteps_per_epoch": 50_000,
    "eval_episode_num": 20,
}

def make_env():
    env = gym.make('2048-v0')
    return env

def eval(env, model, eval_episode_num):
    """Evaluate the model and return avg_score, avg_highest and best_highest"""
    avg_score = 0
    avg_highest = 0
    best_highest = 0  # grading checks the best tile over all rollouts
    illegal_ends = 0  # rollouts that ended on an illegal move rather than a full board
    for seed in range(eval_episode_num):
        done = False
        # Set seed using old Gym API
        env.seed(seed)
        obs = env.reset()

        # Interact with env using old Gym API
        while not done:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
        
        avg_highest += info[0]['highest']
        avg_score   += info[0]['score']
        best_highest = max(best_highest, info[0]['highest'])
        illegal_ends += info[0]['illegal_move']

    avg_highest /= eval_episode_num
    avg_score /= eval_episode_num

    return avg_score, avg_highest, best_highest, illegal_ends

def train(eval_env, model, config):
    """Train agent using SB3 algorithm and my_config"""
    current_best_score = 0
    current_best_highest = 0

    start_time = time.time()

    for epoch in range(config["epoch_num"]):
        epoch_start_time = time.time()

        # Uncomment to enable wandb logging
        model.learn(
            total_timesteps=config["timesteps_per_epoch"],
            reset_num_timesteps=False,
            # callback=WandbCallback(
            #     gradient_save_freq=100,
            #     verbose=2,
            # ),
        )

        epoch_duration = time.time() - epoch_start_time
        total_duration = time.time() - start_time

        ### Evaluation
        eval_start = time.time()
        avg_score, avg_highest, best_highest, illegal_ends = eval(eval_env, model, config["eval_episode_num"])
        eval_duration = time.time() - eval_start

        # Print training progress and speed
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config['epoch_num']} completed")
        print(f"{'='*60}")
        print(f"Training Speed:")
        print(f"   - Epoch time: {epoch_duration:.1f}s")
        print(f"   - Eval time: {eval_duration:.1f}s")
        print(f"   - Total time: {total_duration/60:.1f} min")
        print(f"Performance:")
        print(f"   - Avg Score: {avg_score:.1f}")
        print(f"   - Avg Highest Tile: {avg_highest:.1f}")
        print(f"   - Best Tile: {best_highest}")
        print(f"   - Ended by illegal move: {illegal_ends}/{config['eval_episode_num']}")


        # wandb.log(
        #     {"avg_highest": avg_highest,
        #      "avg_score": avg_score}
        # )
        

        ### Save best model
        if current_best_score < avg_score or current_best_highest < avg_highest:
            print("Saving New Best Model")
            if current_best_score < avg_score:
                print(f"   - Previous best score: {current_best_score:.1f} → {avg_score:.1f}")
                current_best_score = avg_score
            if current_best_highest < avg_highest:
                print(f"   - Previous best tile: {current_best_highest:.1f} → {avg_highest:.1f}")
                current_best_highest = avg_highest

            save_path = config["save_path"]
            model.save(save_path)
        print("-"*60)
            
    total_time = (time.time() - start_time)
    print(f"\n{'='*60}")
    print(f"Training Complete")
    print(f"{'='*60}")
    print(f"Total time: {total_time:.1f} seconds")

if __name__ == "__main__":

    # Create wandb session (Uncomment to enable wandb logging)
    # run = wandb.init(
    #     project="assignment_3",
    #     config=my_config,
    #     sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
    #     id=my_config["run_id"]
    # )

    train_env = SubprocVecEnv([make_env for _ in range(my_config["num_train_envs"])])

    eval_env = DummyVecEnv([make_env])

    # Create model from loaded config and train
    # Note: Set verbose to 0 if you don't want info messages
    model = my_config["algorithm"](
        my_config["policy_network"],
        train_env,
        verbose=1,
        tensorboard_log=my_config["run_id"],
        **my_config["algorithm_kwargs"],
    )
    train(eval_env, model, my_config)
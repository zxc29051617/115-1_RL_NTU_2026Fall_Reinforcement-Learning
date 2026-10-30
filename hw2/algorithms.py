import numpy as np
import json
from collections import deque

from gridworld import GridWorld

# =========================== 2.1 model free prediction ===========================
class ModelFreePrediction:
    """
    Base class for ModelFreePrediction algorithms
    """
       

    def __init__(self, grid_world: GridWorld, policy: np.ndarray = None, discount_factor: float = 1.0, max_episode: int = 300, seed: int = 1):
        """
        Args:
            grid_world (GridWorld): GridWorld object
            policy (np.ndarray): Stochastic policy representing action probabilities [state_space, action_space]
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
            max_episode (int, optional): Maximum episode for data collection. Defaults to 10000.
            seed (int): seed for sampling action from the policy
        """
        self.grid_world = grid_world
        self.discount_factor = discount_factor
        self.max_episode = max_episode
        self.episode_counter = 0  
        self.action_space = grid_world.get_action_space()
        self.state_space  = grid_world.get_state_space()
        self.values       = np.zeros(self.state_space)
        self.rng = np.random.default_rng(seed)      # only call this in collect_data()
        if policy:
            self.policy = policy
        else:
            self.policy = np.ones((self.state_space, self.action_space)) / self.action_space  # random policy

    def get_all_state_values(self) -> np.array:
        return self.values

    def collect_data(self) -> tuple:
        """
        Use the stochastic policy to interact with the environment and collect one step of data.
        Samples an action based on the action probability distribution for the current state.
        """

        current_state = self.grid_world.get_current_state()  # Get the current state
        
        # Sample an action based on the stochastic policy's probabilities for the current state
        action_probs = self.policy[current_state]  
        action = self.rng.choice(self.action_space, p=action_probs)  

        next_state, reward, done = self.grid_world.step(action)  
        if done:
            self.episode_counter +=1
        return next_state, reward, done
        

class MonteCarloPrediction(ModelFreePrediction):
    def __init__(self, grid_world: GridWorld, policy: np.ndarray = None, discount_factor: float = 1.0, max_episode: int = 300, seed: int = 1):
        """
        Constructor for MonteCarloPrediction
        
        Args:
            grid_world (GridWorld): GridWorld object
            policy (np.ndarray): Stochastic policy representing action probabilities [state_space, action_space]
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
            max_episode (int, optional): Maximum episode for data collection. Defaults to 10000.
        """
        super().__init__(grid_world,policy, discount_factor, max_episode, seed)

    def run(self) -> None:
        """Run the algorithm until max_episode"""
        # TODO: Update self.values with first-visit Monte-Carlo method
        current_state = self.grid_world.reset()
        returns_sum   = np.zeros(self.state_space)
        returns_count = np.zeros(self.state_space)
        state_trace   = []
        reward_trace  = []
        while self.episode_counter < self.max_episode:
            next_state, reward, done = self.collect_data()
            # reward_trace[t] is R_{t+1}, received when leaving state_trace[t]
            state_trace.append(current_state)
            reward_trace.append(reward)
            if done:
                G = 0.0
                first_visit_return = {}
                for t in reversed(range(len(state_trace))):
                    G = reward_trace[t] + self.discount_factor * G
                    # going backward, the last overwrite is the first visit
                    first_visit_return[state_trace[t]] = G
                for s, g in first_visit_return.items():
                    returns_sum[s]   += g
                    returns_count[s] += 1
                    self.values[s] = returns_sum[s] / returns_count[s]
                state_trace  = []
                reward_trace = []
            current_state = next_state


class TDPrediction(ModelFreePrediction):
    def __init__(
            self, grid_world: GridWorld,learning_rate: float, policy: np.ndarray = None, discount_factor: float = 1.0, max_episode: int = 300, seed: int = 1):
        """Constructor for Temporal Difference(0) Prediction

        Args:
            grid_world (GridWorld): GridWorld object
            policy (np.ndarray): Stochastic policy representing action probabilities [state_space, action_space]
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
            max_episode (int, optional): Maximum episode for data collection. Defaults to 10000.
            learning_rate (float): learning rate for updating state value
        """
        super().__init__(grid_world,policy, discount_factor, max_episode, seed)
        self.lr     = learning_rate

    def run(self) -> None:
        """Run the algorithm until max episode"""
        # TODO: Update self.values with TD(0) Algorithm
        current_state = self.grid_world.reset()
        while self.episode_counter < self.max_episode:
            next_state, reward, done = self.collect_data()
            # when done, next_state belongs to the next episode, so the target has no bootstrap term
            if done:
                td_target = reward
            else:
                td_target = reward + self.discount_factor * self.values[next_state]
            self.values[current_state] += self.lr * (td_target - self.values[current_state])
            current_state = next_state


class NstepTDPrediction(ModelFreePrediction):
    def __init__(
            self, grid_world: GridWorld, learning_rate: float, num_step: int, policy: np.ndarray = None, discount_factor: float = 1.0, max_episode: int = 300, seed: int = 1):
        """Constructor for Temporal Difference(0) Prediction

        Args:
            grid_world (GridWorld): GridWorld object
            policy (np.ndarray): Stochastic policy representing action probabilities [state_space, action_space]
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
            max_episode (int, optional): Maximum episode for data collection. Defaults to 10000.
            learning_rate (float): learning rate for updating state value
            num_step (int): n_step look ahead for TD
        """
        super().__init__(grid_world,policy, discount_factor, max_episode, seed)
        self.lr     = learning_rate
        self.n      = num_step

    def run(self) -> None:
        """Run the algorithm until max_episode"""
        # TODO: Update self.values with N-step TD Algorithm
        current_state = self.grid_world.reset()
        states  = [current_state]   # S_0, S_1, ... (terminal S_T is never stored)
        rewards = []                # rewards[k] is R_{k+1}
        while self.episode_counter < self.max_episode:
            next_state, reward, done = self.collect_data()
            rewards.append(reward)
            t = len(rewards) - 1
            T = t + 1 if done else None
            if not done:
                states.append(next_state)
            tau = t - self.n + 1
            # update tau at this step, and when the episode ends flush all remaining tau up to T-1
            if done:
                update_taus = range(max(tau, 0), T)
            elif tau >= 0:
                update_taus = [tau]
            else:
                update_taus = []
            for k in update_taus:
                # rewards[k : min(k+n, T)] are R_{k+1} ... R_{min(k+n, T)}
                G = 0.0
                for i in range(k, min(k + self.n, len(rewards))):
                    G += self.discount_factor ** (i - k) * rewards[i]
                # bootstrap only if S_{k+n} is not terminal (when not done, T > t+1 = k+n always holds)
                if not done or k + self.n < T:
                    G += self.discount_factor ** self.n * self.values[states[k + self.n]]
                self.values[states[k]] += self.lr * (G - self.values[states[k]])
            if done:
                states  = [next_state]
                rewards = []
            current_state = next_state

# =========================== 2.2 model free control ===========================
class ModelFreeControl:
    """
    Base class for model free control algorithms 
    """

    def __init__(self, grid_world: GridWorld, discount_factor: float = 1.0, seed: int = 1):
        """
        Args:
            grid_world (GridWorld): GridWorld object
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
            seed (int): seed for sampling actions and replay batches
        """
        self.grid_world = grid_world
        self.discount_factor = discount_factor
        self.action_space = grid_world.get_action_space()
        self.state_space  = grid_world.get_state_space()
        self.q_values     = np.zeros((self.state_space, self.action_space))  
        self.policy       = np.ones((self.state_space, self.action_space)) / self.action_space # stocastic policy
        self.policy_index = np.zeros(self.state_space, dtype=int)                              # deterministic policy
        self.rng = np.random.default_rng(seed)  # only call this in sample_action() / sample_batch()

    def sample_action(self, state: int) -> int:
        """Sample one action from the current stochastic policy at `state`."""
        return int(self.rng.choice(self.action_space, p=self.policy[state]))

    def get_policy_index(self) -> np.ndarray:
        """Return the policy

        Returns:
            np.ndarray: policy_index
        """
        for s_i in range(self.state_space):
            self.policy_index[s_i] = self.q_values[s_i].argmax()
        return self.policy_index
    
    def get_max_state_values(self) -> np.ndarray:
        max_values = np.zeros(self.state_space)
        for i in range(self.state_space):
            max_values[i] = self.q_values[i].max()
        return max_values



class MonteCarloPolicyIteration(ModelFreeControl):
    def __init__(
            self, grid_world: GridWorld, discount_factor: float, learning_rate: float, epsilon: float, seed: int = 1):
        """Constructor for MonteCarloPolicyIteration

        Args:
            grid_world (GridWorld): GridWorld object
            discount (float): discount factor gamma
            learning_rate (float): learning rate for updating state value
            epsilon (float): epsilon-greedy threshold
        """
        super().__init__(grid_world, discount_factor, seed)
        self.lr      = learning_rate
        self.epsilon = epsilon

    def policy_evaluation(self, state_trace, action_trace, reward_trace) -> None:
        """Evaluate the policy and update the values after one episode"""
        # TODO: Evaluate state value for each Q(s,a)
        # every-visit MC with constant step size; state_trace[t], action_trace[t] receive reward_trace[t] = R_{t+1}
        G = 0.0
        abs_loss_sum = 0.0
        for t in reversed(range(len(reward_trace))):
            G = reward_trace[t] + self.discount_factor * G
            s, a = state_trace[t], action_trace[t]
            loss = G - self.q_values[s, a]
            self.q_values[s, a] += self.lr * loss
            abs_loss_sum += abs(loss)
        self.loss_history.append(abs_loss_sum / len(reward_trace))


    def policy_improvement(self) -> None:
        """Improve policy based on Q(s,a) after one episode"""
        # TODO: Improve the policy
        # epsilon-greedy: epsilon / m for every action, plus (1 - epsilon) for the greedy one
        greedy = self.q_values.argmax(axis=1)
        self.policy[:] = self.epsilon / self.action_space
        self.policy[np.arange(self.state_space), greedy] += 1.0 - self.epsilon


    def run(self, max_episode=1000) -> None:
        """Run the algorithm until convergence."""
        # TODO: Implement the Monte Carlo policy evaluation with epsilon-greedy
        iter_episode = 0
        current_state = self.grid_world.reset()
        state_trace   = [current_state]
        action_trace  = []
        reward_trace  = []
        self.return_history = []   # undiscounted return of every episode (learning curve)
        self.loss_history   = []   # mean absolute estimation loss of every episode (loss curve)
        while iter_episode < max_episode:
            # TODO: write your code here
            # hint: self.grid_world.reset() is NOT needed here
            action = self.sample_action(current_state)
            next_state, reward, done = self.grid_world.step(action)
            action_trace.append(action)
            reward_trace.append(reward)
            if done:
                self.policy_evaluation(state_trace, action_trace, reward_trace)
                self.policy_improvement()
                self.return_history.append(sum(reward_trace))
                iter_episode += 1
                state_trace  = [next_state]
                action_trace = []
                reward_trace = []
            else:
                state_trace.append(next_state)
            current_state = next_state


class SARSA(ModelFreeControl):
    def __init__(
            self, grid_world: GridWorld, discount_factor: float, learning_rate: float, epsilon: float, seed: int = 1):
        """Constructor for SARSA

        Args:
            grid_world (GridWorld): GridWorld object
            discount (float): discount factor gamma
            learning_rate (float): learning rate for updating state value
            epsilon (float): epsilon-greedy threshold
        """
        super().__init__(grid_world, discount_factor, seed)
        self.lr      = learning_rate
        self.epsilon = epsilon

    def policy_eval_improve(self, s, a, r, s2, a2, is_done) -> None:
        """Evaluate the policy and update the values after one step"""
        # TODO: Evaluate Q value after one step and improve the policy
        # when is_done, s2 belongs to the next episode, so there is no bootstrap term
        if is_done:
            td_target = r
        else:
            td_target = r + self.discount_factor * self.q_values[s2, a2]
        loss = td_target - self.q_values[s, a]
        self.q_values[s, a] += self.lr * loss
        # epsilon-greedy improvement at s
        self.policy[s] = self.epsilon / self.action_space
        self.policy[s, self.q_values[s].argmax()] += 1.0 - self.epsilon
        return abs(loss)

    def run(self, max_episode=1000) -> None:
        """Run the algorithm until convergence."""
        # TODO: Implement the TD policy evaluation with epsilon-greedy
        iter_episode = 0
        current_state = self.grid_world.reset()
        prev_s = None
        prev_a = None
        prev_r = None
        is_done = False
        self.return_history = []   # undiscounted return of every episode (learning curve)
        self.loss_history   = []   # mean absolute estimation loss of every episode (loss curve)
        episode_return = 0.0
        loss_sum       = 0.0
        loss_count     = 0
        while iter_episode < max_episode:
            # TODO: write your code here
            # hint: self.grid_world.reset() is NOT needed here
            action = self.sample_action(current_state)
            if prev_s is not None:
                # update the previous transition now that A' (= action) is known
                loss_sum   += self.policy_eval_improve(prev_s, prev_a, prev_r, current_state, action, is_done)
                loss_count += 1
                if is_done:
                    self.loss_history.append(loss_sum / loss_count)
                    loss_sum   = 0.0
                    loss_count = 0
            next_state, reward, done = self.grid_world.step(action)
            episode_return += reward
            if done:
                iter_episode += 1
                self.return_history.append(episode_return)
                episode_return = 0.0
            prev_s, prev_a, prev_r, is_done = current_state, action, reward, done
            current_state = next_state

class Q_Learning(ModelFreeControl):
    def __init__(
            self, grid_world: GridWorld, discount_factor: float, learning_rate: float, epsilon: float, buffer_size: int, update_frequency: int, sample_batch_size: int, seed: int = 1):
        """Constructor for Q_Learning

        Args:
            grid_world (GridWorld): GridWorld object
            discount (float): discount factor gamma
            learning_rate (float): learning rate for updating state value
            epsilon (float): epsilon-greedy threshold
        """
        super().__init__(grid_world, discount_factor, seed)
        self.lr                = learning_rate
        self.epsilon           = epsilon
        self.buffer            = deque(maxlen=buffer_size)
        self.update_frequency  = update_frequency
        self.sample_batch_size = sample_batch_size

    def add_buffer(self, s, a, r, s2, d) -> None:
        # TODO: add new transition to buffer
        self.buffer.append((s, a, r, s2, d))

    def sample_batch(self) -> np.ndarray:
        # TODO: sample a batch of index of transitions from the buffer
        # hint: draw the indexes with self.rng, not np.random
        return self.rng.integers(0, len(self.buffer), size=self.sample_batch_size)

    def policy_eval_improve(self, s, a, r, s2, is_done) -> None:
        """Evaluate the policy and update the values after one step"""
        #TODO: Evaluate Q value after one step and improve the policy
        # when is_done, s2 belongs to the next episode, so there is no bootstrap term
        if is_done:
            td_target = r
        else:
            td_target = r + self.discount_factor * self.q_values[s2].max()
        self.q_values[s, a] += self.lr * (td_target - self.q_values[s, a])
        # epsilon-greedy improvement at s
        self.policy[s] = self.epsilon / self.action_space
        self.policy[s, self.q_values[s].argmax()] += 1.0 - self.epsilon

    def run(self, max_episode=1000) -> None:
        """Run the algorithm until convergence."""
        # TODO: Implement the Q_Learning algorithm
        iter_episode = 0
        current_state = self.grid_world.reset()
        prev_s = None
        prev_a = None
        prev_r = None
        is_done = False
        transition_count = 0
        self.return_history = []   # undiscounted return of every episode (learning curve)
        self.loss_history   = []   # mean absolute estimation loss of every episode (loss curve)
        episode_return = 0.0
        loss_sum       = 0.0
        loss_count     = 0
        while iter_episode < max_episode:
            # TODO: write your code here
            # hint: self.grid_world.reset() is NOT needed here
            action = self.sample_action(current_state)
            next_state, reward, done = self.grid_world.step(action)
            # estimation loss of the transition just taken, with the current Q (not the replay batch)
            if done:
                td_target = reward
            else:
                td_target = reward + self.discount_factor * self.q_values[next_state].max()
            loss_sum   += abs(td_target - self.q_values[current_state, action])
            loss_count += 1
            episode_return += reward

            self.add_buffer(current_state, action, reward, next_state, done)
            transition_count += 1
            if transition_count % self.update_frequency == 0:
                transitions = list(self.buffer)
                for idx in self.sample_batch():
                    self.policy_eval_improve(*transitions[idx])

            if done:
                iter_episode += 1
                self.return_history.append(episode_return)
                self.loss_history.append(loss_sum / loss_count)
                episode_return = 0.0
                loss_sum       = 0.0
                loss_count     = 0
            prev_s, prev_a, prev_r, is_done = current_state, action, reward, done
            current_state = next_state
            
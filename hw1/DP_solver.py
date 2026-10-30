import numpy as np

from gridworld import GridWorld


class DynamicProgramming:
    """Base class for dynamic programming algorithms"""

    def __init__(self, grid_world: GridWorld, discount_factor: float = 1.0):
        """Constructor for DynamicProgramming

        Args:
            grid_world (GridWorld): GridWorld object
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
        """
        self.grid_world = grid_world
        self.discount_factor = discount_factor
        self.threshold = 1e-4  # default threshold for convergence
        self.values = np.zeros(grid_world.get_state_space())  # V(s)
        self.policy = np.zeros(grid_world.get_state_space(), dtype=int)  # pi(s)

    def set_threshold(self, threshold: float) -> None:
        """Set the threshold for convergence

        Args:
            threshold (float): threshold for convergence
        """
        self.threshold = threshold

    def get_policy(self) -> np.ndarray:
        """Return the policy

        Returns:
            np.ndarray: policy
        """
        return self.policy

    def get_values(self) -> np.ndarray:
        """Return the values

        Returns:
            np.ndarray: values
        """
        return self.values

    def get_q_value(self, state: int, action: int) -> float:
        """Get the q-value for a state and action

        Args:
            state (int)
            action (int)

        Returns:
            float
        """
        # TODO: Get reward from the environment and calculate the q-value
        
        # 迷宮回傳走完之後的結果
        next_state, reward, done = self.grid_world.step(state, action)
        # 用目前對下一格的估計，去更新這一格的估計
        next_value = self.values[next_state] 
        # q(s, a) = r + γ · v(s′) · (1 − done)
        return reward + self.discount_factor * next_value * (1 - done)


# Task1：從每一格出發，最後總共會拿幾分？每一格都只看隔壁那一格目前的分數，然後一輪一輪慢慢更新
# 電腦怎麼一輪一輪算，每一格的算法都一樣：分數 = 這一步拿到的 reward + 我要去的那一格「上一輪」的分數 (γ = 0.9)
# q(s, a) = r + γ · v(s′) · (1 − done)
class IterativePolicyEvaluation(DynamicProgramming):
    def __init__(
        self, grid_world: GridWorld, policy: np.ndarray, discount_factor: float
    ):
        """Constructor for IterativePolicyEvaluation

        Args:
            grid_world (GridWorld): GridWorld object
            policy (np.ndarray): policy (probability distribution state_spacex4)
            discount (float): discount factor gamma
        """
        super().__init__(grid_world, discount_factor)
        self.policy = policy

    def get_state_value(self, state: int) -> float:
        """Get the value for a state

        Args:
            state (int)

        Returns:
            float: value
        """
        # TODO: Get the value for a state by calculating the q-values
        # v(s) = Σₐ π(a|s) · q(s, a)
        # 「四個方向取平均」
        value = 0.0
        for action in range(self.grid_world.get_action_space()):
            value += self.policy[state, action] * self.get_q_value(state, action)
        return value
        

    def evaluate(self):
        """Evaluate the policy and update the values for one iteration"""
        # TODO: Implement the policy evaluation step
        # synchronous update：這一輪裡每一格都要用「上一輪」的數值來算
        # 算的時候全部都查舊表，結果寫進新表，一整輪算完再一次換掉
        new_values = np.zeros_like(self.values)
        for state in range(self.grid_world.get_state_space()):
            new_values[state] = self.get_state_value(state)
        delta = np.max(np.abs(new_values - self.values))
        self.values = new_values
        return delta

    def run(self) -> None:
        """Run the algorithm until convergence."""
        # TODO: Implement the iterative policy evaluation algorithm until convergence
        # 重複直到收斂
        while True:
            delta = self.evaluate()
            if delta < self.threshold:
                break

# Task 2：policy iteration
# 只算目前走法指定的那一個方向
class PolicyIteration(DynamicProgramming):
    def __init__(self, grid_world: GridWorld, discount_factor: float = 1.0):
        """Constructor for PolicyIteration

        Args:
            grid_world (GridWorld): GridWorld object
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
        """
        super().__init__(grid_world, discount_factor)

    def get_state_value(self, state: int) -> float:
        """Get the value for a state

        Args:
            state (int)

        Returns:
            float
        """
        # TODO: Get the value for a state by calculating the q-values
        return self.get_q_value(state, self.policy[state])
        # 把這個方向交給 get_q_value()，算出「在這一格走這個方向」的分數

    def policy_evaluation(self):
        """Evaluate the policy and update the values"""
        # TODO: Implement the policy evaluation step
        while True:
            new_values = np.zeros_like(self.values)
            for state in range(self.grid_world.get_state_space()):
                new_values[state] = self.get_state_value(state)
            delta = np.max(np.abs(new_values - self.values))
            self.values = new_values
            if delta < self.threshold:
                break
        #

    def policy_improvement(self):
        """Improve the policy based on the evaluated values"""
        # TODO: Implement the policy improvement step
        policy_stable = True
        for state in range(self.grid_world.get_state_space()):
            q_values = []
            for action in range(self.grid_world.get_action_space()):
                q_values.append(self.get_q_value(state, action))
            best_action = np.argmax(q_values)
            if best_action != self.policy[state]:
                policy_stable = False
            self.policy[state] = best_action
        return policy_stable

    def run(self) -> None:
        """Run the algorithm until convergence"""
        # TODO: Implement the policy iteration algorithm until convergence
        while True:
            self.policy_evaluation()
            policy_stable = self.policy_improvement()
            if policy_stable:
                break

# Task3：「一個每一步都走最好方向，從每一格出發能拿幾分？應該怎麼走？」
# 「四個方向取最大值」
class ValueIteration(DynamicProgramming):
    def __init__(self, grid_world: GridWorld, discount_factor: float = 1.0):
        """Constructor for ValueIteration

        Args:
            grid_world (GridWorld): GridWorld object
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
        """
        super().__init__(grid_world, discount_factor)

    def get_state_value(self, state: int) -> float:
        """Get the value for a state

        Args:
            state (int)

        Returns:
            float
        """
        # TODO: Get the value for a state by calculating the q-values
        q_values = []
        for action in range(self.grid_world.get_action_space()):
            q_values.append(self.get_q_value(state, action))
        return max(q_values)  # 取最大值
    
    #「用取最大值的方式，把所有格子更新一輪」
    def policy_evaluation(self):
        """Evaluate the policy and update the values"""
        # TODO: Implement the policy evaluation step
        new_values = np.zeros_like(self.values)
        for state in range(self.grid_world.get_state_space()):
            new_values[state] = self.get_state_value(state)
        delta = np.max(np.abs(new_values - self.values))
        self.values = new_values
        return delta
    
    # 每一格決定要往哪走
    def policy_improvement(self):
        """Improve the policy based on the evaluated values"""
        # TODO: Implement the policy improvement step
        for state in range(self.grid_world.get_state_space()):
            q_values = []
            for action in range(self.grid_world.get_action_space()):
                q_values.append(self.get_q_value(state, action))
            self.policy[state] = np.argmax(q_values) 
            # 如果有兩個方向一樣高，np.argmax 會選排在前面的那個

    def run(self) -> None:
        """Run the algorithm until convergence"""
        # TODO: Implement the value iteration algorithm until convergence
        while True:
            delta = self.policy_evaluation()
            if delta < self.threshold:
                break
        self.policy_improvement() # 分數算好之後，呼叫一次 policy_improvement()，讓每一格根據最終分數選出最佳方向



class AsyncDynamicProgramming(DynamicProgramming):
    def __init__(self, grid_world: GridWorld, discount_factor: float = 1.0):
        """Constructor for ValueIteration

        Args:
            grid_world (GridWorld): GridWorld object
            discount_factor (float, optional): Discount factor gamma. Defaults to 1.0.
        """
        super().__init__(grid_world, discount_factor)

    def get_cached_q_value(self, state: int, action: int) -> float:
        # 跟 get_q_value() 一樣的公式，改成從表格查答案，不呼叫 step()
        next_state = self.next_state_table[state, action]
        reward = self.reward_table[state, action]
        done = self.done_table[state, action]
        return reward + self.discount_factor * self.values[next_state] * (1 - done)
    
    def run(self) -> None:
        """Run the algorithm until convergence"""
        # TODO: Implement the async dynamic programming algorithm until convergence

        num_states = self.grid_world.get_state_space()
        num_actions = self.grid_world.get_action_space()

        # 第 1 部分：每個（格子, 動作）只問環境一次，把答案記進表格
        self.next_state_table = np.zeros((num_states, num_actions), dtype=int)
        self.reward_table = np.zeros((num_states, num_actions))
        self.done_table = np.zeros((num_states, num_actions))
        for state in range(num_states):
            for action in range(num_actions):
                next_state, reward, done = self.grid_world.step(state, action)
                self.next_state_table[state, action] = next_state
                self.reward_table[state, action] = reward
                self.done_table[state, action] = done

        # 第 2 部分：in-place value iteration，全部查表格
        while True:
            delta = 0
            for state in range(num_states):
                q_values = []
                for action in range(num_actions):
                    q_values.append(self.get_cached_q_value(state, action))
                new_value = max(q_values)
                delta = max(delta, abs(new_value - self.values[state]))
                self.values[state] = new_value
            if delta < self.threshold:
                break

        # 第 3 部分：每一格選最好的方向，一樣查表格
        for state in range(num_states):
            q_values = []
            for action in range(num_actions):
                q_values.append(self.get_cached_q_value(state, action))
            self.policy[state] = np.argmax(q_values)
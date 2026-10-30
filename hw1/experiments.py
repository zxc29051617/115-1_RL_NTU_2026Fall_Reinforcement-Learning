"""
Task 4 報告用的實驗檔（不用交，只是用來產生報告 Q1、Q2 的數字）

比較五種方法在同一個迷宮上：
  1. Sync value iteration（Task 3，當作基準）
  2. In-place value iteration（不用 caching）
  3. Prioritized sweeping（不用 caching，只記「誰會走到我」）
  4. RTDP（不用 caching）：只從第 0 格出發 / 從每一格都出發
  5. Caching + in-place value iteration（最後交的方法）

執行方式：在 rl_hw1 資料夾裡執行  python experiments.py
"""
import heapq

import numpy as np

from DP_solver import (
    AsyncDynamicProgramming,
    DynamicProgramming,
    PolicyIteration,
    ValueIteration,
)
from gridworld import GridWorld

STEP_REWARD = -1.0
GOAL_REWARD = 1.0
TRAP_REWARD = -1.0
DISCOUNT_FACTOR = 0.9


# ---------------------------------------------------------------------------
# 方法 2：In-place value iteration（不用 caching）
# 跟 Task 3 一樣取最大值，但算完一格就馬上寫回 self.values
# ---------------------------------------------------------------------------
class InPlaceValueIteration(DynamicProgramming):
    def run(self) -> None:
        num_states = self.grid_world.get_state_space()
        num_actions = self.grid_world.get_action_space()
        while True:
            delta = 0
            for state in range(num_states):
                q_values = []
                for action in range(num_actions):
                    q_values.append(self.get_q_value(state, action))
                new_value = max(q_values)
                delta = max(delta, abs(new_value - self.values[state]))
                self.values[state] = new_value
                self.policy[state] = np.argmax(q_values)
            if delta < self.threshold:
                break


# ---------------------------------------------------------------------------
# 方法 3：Prioritized sweeping（不用 caching）
# 不照順序掃過所有格子，而是「誰的分數最需要更新，就先更新誰」。
# 一格的分數改變後，只有「會走到這一格的格子」（predecessor）需要重新檢查。
# 這裡只記下 predecessor 是誰，reward 和下一格每次還是重新呼叫 step() 取得。
# ---------------------------------------------------------------------------
class PrioritizedSweeping(DynamicProgramming):
    def backup(self, state):
        """算出這一格四個方向的 q 值，同時記下 predecessor"""
        q_values = []
        for action in range(self.grid_world.get_action_space()):
            next_state, reward, done = self.grid_world.step(state, action)
            self.predecessors[next_state].add(state)
            q_values.append(reward + self.discount_factor * self.values[next_state] * (1 - done))
        return q_values

    def run(self) -> None:
        num_states = self.grid_world.get_state_space()
        self.predecessors = [set() for _ in range(num_states)]
        priority = {}  # 每一格目前的優先度（分數誤差有多大）
        queue = []  # heapq 是最小堆積，所以存負的誤差，讓誤差最大的先出來

        # 先把每一格都更新一次，順便找出每一格的 predecessor 和誤差
        for state in range(num_states):
            q_values = self.backup(state)
            error = abs(max(q_values) - self.values[state])
            self.values[state] = max(q_values)
            if error > self.threshold:
                priority[state] = error
                heapq.heappush(queue, (-error, state))

        # 一直挑誤差最大的格子更新，直到沒有格子的誤差超過門檻
        while queue:
            negative_error, state = heapq.heappop(queue)
            if priority.get(state) != -negative_error:
                continue  # 這是舊的紀錄，跳過
            del priority[state]
            q_values = self.backup(state)
            self.values[state] = max(q_values)
            # 這一格變了，重新檢查會走到這一格的格子
            for pred in self.predecessors[state]:
                pred_q_values = self.backup(pred)
                error = abs(max(pred_q_values) - self.values[pred])
                if error > self.threshold and error > priority.get(pred, 0):
                    priority[pred] = error
                    heapq.heappush(queue, (-error, pred))

        # 最後每一格選最好的方向
        for state in range(num_states):
            self.policy[state] = np.argmax(self.backup(state))


# ---------------------------------------------------------------------------
# 方法 4：RTDP, Real-Time Dynamic Programming（不用 caching）
# 讓 agent 真的照目前最好的方向「走一趟」，只更新走過的格子。
# 只從一個起點出發，可能有些格子永遠不會走到，所以這裡改成：
# 每一格都當一次起點走一趟；一整輪（所有起點）下來分數變動都小於門檻才停止。
# ---------------------------------------------------------------------------
class RTDP(DynamicProgramming):
    def run(self, max_length: int = 1000) -> None:
        num_states = self.grid_world.get_state_space()
        num_actions = self.grid_world.get_action_space()
        while True:
            delta = 0
            for start in range(num_states):
                state = start
                for _ in range(max_length):
                    q_values = []
                    for action in range(num_actions):
                        q_values.append(self.get_q_value(state, action))
                    new_value = max(q_values)
                    delta = max(delta, abs(new_value - self.values[state]))
                    self.values[state] = new_value
                    best_action = int(np.argmax(q_values))
                    self.policy[state] = best_action
                    # 照最好的方向走一步
                    next_state, _, done = self.grid_world.step(state, best_action)
                    if done:
                        break
                    state = next_state
            if delta < self.threshold:
                break


class RTDPSingleStart(DynamicProgramming):
    """對照組：只從第 0 格出發，示範「有些格子走不到，走法就不會被更新」"""

    def run(self, max_length: int = 1000) -> None:
        num_actions = self.grid_world.get_action_space()
        while True:
            delta = 0
            state = 0
            for _ in range(max_length):
                q_values = []
                for action in range(num_actions):
                    q_values.append(self.get_q_value(state, action))
                new_value = max(q_values)
                delta = max(delta, abs(new_value - self.values[state]))
                self.values[state] = new_value
                best_action = int(np.argmax(q_values))
                self.policy[state] = best_action
                next_state, _, done = self.grid_world.step(state, best_action)
                if done:
                    break
                state = next_state
            if delta < self.threshold:
                break


# ---------------------------------------------------------------------------
# 工具：檢查走法是不是最佳的、產生隨機迷宮
# ---------------------------------------------------------------------------
def make_grid_world(maze_file):
    return GridWorld(
        maze_file,
        step_reward=STEP_REWARD,
        goal_reward=GOAL_REWARD,
        trap_reward=TRAP_REWARD,
    )


def count_wrong_states(policy, maze_file):
    """用非常精確的 value iteration 算出正確答案，數有幾格選的方向不是最好的（0 代表走法最佳）"""
    reference = ValueIteration(make_grid_world(maze_file), discount_factor=DISCOUNT_FACTOR)
    reference.set_threshold(1e-10)
    reference.run()
    wrong = 0
    for state in range(len(policy)):
        q_values = [reference.get_q_value(state, action) for action in range(4)]
        if q_values[policy[state]] < max(q_values) - 1e-6:
            wrong += 1
    return wrong


def make_random_maze(maze_file, height, width, seed):
    """產生一個隨機迷宮：外圍是牆，裡面 20% 是牆，一個終點、兩個陷阱"""
    rng = np.random.default_rng(seed)
    maze = np.ones((height, width), dtype=int)
    maze[1:-1, 1:-1] = (rng.random((height - 2, width - 2)) < 0.2).astype(int)
    empty = [tuple(cell) for cell in np.argwhere(maze == 0)]
    rng.shuffle(empty)
    maze[empty[0]] = 2
    maze[empty[1]] = 3
    maze[empty[2]] = 3
    np.savetxt(maze_file, maze, fmt="%d")


METHODS = [
    ("Sync value iteration (Task 3)", ValueIteration),
    ("Sync policy iteration (Task 2)", PolicyIteration),
    ("In-place VI (no caching)", InPlaceValueIteration),
    ("Prioritized sweeping (no caching)", PrioritizedSweeping),
    ("RTDP, start state 0 only (no caching)", RTDPSingleStart),
    ("RTDP, all start states (no caching)", RTDP),
    ("Caching + in-place VI (final)", AsyncDynamicProgramming),
]


def run_all(maze_file):
    grid_world = make_grid_world(maze_file)
    print(f"=== {maze_file}: {grid_world.get_state_space()} states ===")
    for name, method_class in METHODS:
        grid_world = make_grid_world(maze_file)
        solver = method_class(grid_world, discount_factor=DISCOUNT_FACTOR)
        solver.run()
        wrong = count_wrong_states(solver.policy, maze_file)
        num_states = grid_world.get_state_space()
        print(f"{name:40s} steps = {grid_world.get_step_count():8d}   wrong policy = {wrong}/{num_states}")
    print()


if __name__ == "__main__":
    run_all("maze.txt")
    make_random_maze("maze_medium.txt", 12, 15, seed=1)
    run_all("maze_medium.txt")
    make_random_maze("maze_large.txt", 20, 25, seed=2)
    run_all("maze_large.txt")

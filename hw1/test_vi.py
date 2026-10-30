# 測試TASK3
from gridworld import GridWorld
from DP_solver import ValueIteration

gw = GridWorld("maze.txt", step_reward=-1, goal_reward=1, trap_reward=-1)
vi = ValueIteration(gw, discount_factor=0.9)
vi.run()
print("steps:", gw.get_step_count())
gw.visualize(vi.values, vi.policy, title="Value Iteration", show=False, filename="value_iteration.png")
gw.reset()
history = gw.run_policy(vi.policy, 0)
print("path:", [s for s, _ in history])
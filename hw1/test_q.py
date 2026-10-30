# 測試 get_q_value()
from gridworld import GridWorld
from DP_solver import DynamicProgramming

gw = GridWorld("maze.txt", step_reward=-1, goal_reward=1, trap_reward=-1)
dp = DynamicProgramming(gw, discount_factor=0.9)

print(dp.get_q_value(0, 0))   # 預期 -1.0：撞牆留在原地，values 都還是 0
print(dp.get_q_value(21, 0))  # 預期 1.0：站在終點上，done=True，後面那項消失
dp.values[21] = 1.0
print(dp.get_q_value(15, 1))  # 預期 -0.1：從 15 往下走進 21，-1 + 0.9 × 1
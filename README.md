# NTU Reinforcement Learning 2026 Fall

這個 repository 收錄臺大 115-1 強化學習（Reinforcement Learning）課程的講義與三份作業。

內容從動態規劃開始，接著是不需要環境模型的 Monte Carlo 與 TD 學習，最後用
Stable-Baselines3 訓練深度強化學習的 agent。

## 專案結構

```text
.
├── README.md
├── lectures/                     # 課程講義 Lecture 0–8
├── hw1/                          # 動態規劃：Policy Iteration、Value Iteration
├── hw2/                          # Model-free 預測與控制：MC、TD、SARSA、Q-Learning
└── hw3/                          # 深度強化學習：2048 與 Astro Party
```

## HW1：動態規劃

題目說明：[`hw1/Assignment_1.pdf`](hw1/Assignment_1.pdf)

在迷宮（GridWorld）上實作動態規劃演算法：

- Iterative Policy Evaluation
- Policy Iteration
- Value Iteration
- Asynchronous Dynamic Programming

主要程式是 [`hw1/DP_solver.py`](hw1/DP_solver.py)，執行 `python main.py`，結果圖在 `hw1/results/`。

## HW2：Model-free 預測與控制

題目說明：[`hw2/2026_Assignment_2.pdf`](hw2/2026_Assignment_2.pdf)  
報告：[`hw2/report/report.pdf`](hw2/report/report.pdf)

不知道環境模型，只靠和環境互動來學習：

- 預測：Monte Carlo、TD(0)、n-step TD
- 控制：Monte Carlo Policy Iteration、SARSA、Q-Learning

主要程式是 [`hw2/algorithms.py`](hw2/algorithms.py)，執行 `python main.py`，結果圖在 `hw2/results/`。

## HW3：深度強化學習

題目說明：[`hw3/Assignment_3_ver1_2026.pdf`](hw3/Assignment_3_ver1_2026.pdf)  
報告：[`hw3/report/report.pdf`](hw3/report/report.pdf)

兩個環境都用 Stable-Baselines3 訓練。

### 2048

- 用 DQN 和 Double DQN 訓練，網路是針對相鄰格子設計的 CNN。
- 用 Monte Carlo 估計實際的 Q 值，和網路的預估比較。
- 程式在 [`hw3/2048/`](hw3/2048)，主要是 `train_2048.py` 和 `mc_eval.py`。

### Astro Party

1 對 1 的太空船對戰遊戲。

- 先試過從零開始的 PPO，以及模仿 bot 再用 PPO 微調。
- 最後的方法是把手寫的戰術模組放進 policy 網路，再用 PPO 微調。
- 另外比較 PPO 和 SAC 兩種演算法。
- 程式在 [`hw3/astro_party/`](hw3/astro_party)，主要是 `train_astro_party.py` 和 `compare_algos.py`。

## 執行環境

Python 3.10。HW1、HW2 在各自的資料夾安裝 `requirement.txt`，HW3 安裝
[`hw3/requirements.txt`](hw3/requirements.txt)：

```bash
pip install -r hw3/requirements.txt
```

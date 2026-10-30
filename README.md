# NTU 強化學習 115-1（Fall 2026）作業

台大電機系「強化學習」（孫紹華老師）三份作業的程式、結果和報告。

> **這是私人 repo，請不要改成公開。** 課程規定截止前公開程式碼會拿 0 分（HW2 投影片），
> 而且所有作業都會做抄襲比對（MOSS）。

| 作業 | 主題 | 做了什麼 | 截止 |
|---|---|---|---|
| HW1 | 動態規劃 | 迷宮（GridWorld）上的 Iterative Policy Evaluation、Policy Iteration、Value Iteration、Async DP | 2026/09/30 |
| HW2 | 無模型的預測與控制 | 預測：Monte Carlo、TD(0)、n-step TD；控制：MC Policy Iteration、SARSA、Q-Learning（含 replay buffer） | 2026/10/14 |
| HW3 | 深度強化學習（Stable-Baselines3） | 2048：DQN / Double DQN；Astro Party：手寫戰術模組 + PPO 微調、PPO 對 SAC 的比較 | 2026/11/04 |

## 資料夾

```
hw1/                DP_solver.py（實作）、gridworld.py、main.py、experiments.py、迷宮檔
  results/          各方法的結果圖
hw2/                algorithms.py（實作）、gridworld.py、main.py、experiments.py、迷宮檔
  results/          學習曲線、預測誤差的圖
  report/           report.pdf（繳交的報告）和 source/（報告的 LaTeX 與畫圖程式）
hw3/
  2048/             train_2048.py（DQN + 自訂 CNN）、envs/、mc_eval.py（報告 Q1、Q2）
    models/         model_2048.zip（繳交的模型）
  astro_party/      train_astro_party.py（戰術模組 Ace + PPO）、envs/、compare_algos.py（報告 Q5）
    models/         model_astro_party.zip（繳交的模型）、助教的 rusher / sniper bot
  ace/              開發戰術模組時的測試程式；NOTES.md 是所有實驗數字
  report/           report.pdf（繳交的報告）、main.tex、圖
  TA_README.md      助教原本的作業說明
```

## 怎麼執行

HW1、HW2（在各自的資料夾裡）：

```bash
pip install -r requirement.txt
python main.py
```

HW3（Python 3.10，在 `hw3/` 裡）：

```bash
pip install -r requirements.txt
cd 2048 && python eval_2048.py --model models/model_2048.zip
cd ../astro_party && python eval_astro_party.py --model models/model_astro_party.zip
```

## HW3 結果（助教的評分程式，公開種子 0–99）

- 2048：15/15。100 局裡有 10 局做到 1024、66 局做到 512。
- Astro Party：10/10。贏 rusher_bot 99%、贏 sniper_bot 96%。

## 沒有放進來的東西

- HW1 的報告：不在整理用的那台電腦上。
- 作業題目 PDF、上課投影片：課程教材。
- 中途的模型、訓練紀錄、wandb 紀錄：檔案很大，而且都可以用程式重新產生。
- `hw3/ace/` 裡的測試程式用的是原本那台電腦的路徑，換電腦要改一下才能跑。

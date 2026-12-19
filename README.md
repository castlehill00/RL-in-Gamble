# GambleRL · 赌博游戏中的强化学习

> 东北大学计算机科学与工程学院《机器学习》课程项目代码仓库  
> 按照 **数据层面 —— 方法层面 —— 分析层面** 完成七款经典博弈环境的建模、实验与交互可视化

![GambleRL 交互牌桌界面示例](report/figures/ui_dark_human_coach.png)

---

## 一、 项目简介

本项目按照真实原版规则实现了 **7 款经典赌博游戏环境**，采样 **528,944 条**交互轨迹进行数据统计分析，实现了带合法动作掩码的 `Masked-DQN`、`Masked-PPO`（含历史对手池自博弈）、`NFSP` 和 `Deep-CFR` 四类核心算法（以及 `Random`、`Heuristic` 基线和消融/解耦变体），并在 `results/models/` 中保存了 30 个训练完成的模型权重。配套编写了零第三方 Web 框架依赖的本地交互牌桌 **GambleRL**，用于人机试玩、实时动作概率查看与 AI 观战复盘。

| 序号 | 游戏名称 | 对局形式 | 状态维 | 动作维 | 规则与动作空间要点 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | **21点** (`blackjack`) | 1P vs 庄 | 32 | 10 | 6副牌(312张)、75%切牌、天生21点3:2、庄家S17、分牌/DAS/双倍/投降 + 开局5档注码 |
| 2 | **单挑限注德扑** (`hulhe`) | 1v1 零和 | 48 | 3 | WSOP单挑限注52张牌、大小盲1/2、四街小注2/大注4、每街最多加注4次封顶 |
| 3 | **港式梭哈** (`show_hand`) | 1v1 零和 | 64 | 7 | 传统28张牌(8–A)、同花>葫芦、1暗4明每轮明牌大者先说话、含固定加注与梭哈 |
| 4 | **炸金花** (`zha_jin_hua`) | 1v1 零和 | 36 | 9 | 52张3暗牌、闷牌半注/看牌全注(闷牌遮蔽手牌观测)、双倍注比牌、15轮上限、2-3-5管豹子 |
| 5 | **大话骰** (`liars_dice`) | 1v1 零和 | 36 | 111 | 每人5骰共10颗、默认1点百搭、叫“斋”后1点不百搭(重回普通个数+1)、含开盅质疑 |
| 6 | **射龙门** (`in_between`) | 1v1 零和 | 26 | 10 | 52张连续发牌(17–25轮)、非对子撞柱赔2倍、对子买大/买小撞柱赔3倍、共享底池零和结算 |
| 7 | **明牌抢庄牛牛** (`banker_niuniu`) | 1v1 零和 | 32 | 9 | 52张无王、先看4张盲抢庄(0x–4x) + 闲家压注(1x–5x) + 第5张牌型翻倍(最高100倍) |

---

## 二、 启动 Web 交互牌桌（GambleRL）

仅依赖 Python 标准库 `http.server` 与已装的 PyTorch/NumPy，一行命令即可加载 `results/models/` 中的权重并在本地启动：

```bash
python -m scripts.run_arena --port 8080
```

浏览器打开 `http://127.0.0.1:8080` 可体验：
- **人机实战**：任选 7 款游戏与对手模型直接对局；
- **AI 建议**：右侧实时显示参考模型对当前各合法动作的概率分布及局内定量指标（真数、胜率、撞柱率等）；
- **AI 观战复盘**：支持开启「上帝视角」查看双方底牌（无暗牌的射龙门自动隐藏该按钮），支持单步推演与自动播放，并可切换暗色/浅色主题。

---

## 三、 主要实验结果简述

- **21 点（1,200 副测试牌靴，约 5.23 万手）**：`Heuristic`（1× 平注基本策略）实测 `ROI = -0.90%`；端到端 `Masked-PPO` 基本策略一致率达 `79.1%`，主动退守 `1.00×` 底注（`ROI = -3.92%`）；`Masked-DQN` 因高倍注码过估计场均注码拉高至 `7.09×`（`EV/100 = -141.92`）；将行牌与注码解耦的 `PPO-CountSizer` 学出随真数递增的下注策略，将资金回报率提升至 `-0.03%`。
- **六款 1v1 游戏对撞与可利用度测试**：
  - 带历史对手池的 `Masked-PPO` 在射龙门（Elo `1682.6`）、抢庄牛牛（`1544.3`，可利用度 `0.00`）与大话骰（`1790.5`，可利用度 `0.14`）上循环赛 Elo 居首，在炸金花上获得最高场均净收益（`+2.80`，可利用度 `0.02` vs 启发式 `7.43`）。
  - `Masked-DQN` 在港式梭哈（`1600.2`）与炸金花（`1547.5`）上循环赛 Elo 最高，但在重尾收益的射龙门与 111 维动作空间的大话骰上表现不稳定。
  - `Deep-CFR` 在浅中深度游戏上可利用度较低（抢庄牛牛 `0.11`、大话骰 `0.20`、限注德扑 `0.65`），但在 15 轮深树的炸金花上受外采样方差影响可利用度偏高（`10.24`）。
  - 完整交叉对撞矩阵、可利用度与消融实验数据见 `results/analysis/` 与 `results/ablations/`。

---

## 四、 目录结构

```text
.
├── requirements.txt                     # Python 依赖清单
├── src/
│   ├── envs/                            # 7 款游戏环境与快速牌型评估 (cards.py)
│   ├── agents/                          # 基线及 Masked-DQN、Masked-PPO、NFSP、Deep-CFR
│   ├── data_analysis/                   # 交互轨迹采样与统计分析
│   ├── evaluation/                      # 同牌换座对撞、Elo、BR-PPO 可利用度与行为统计
│   └── web/                             # 本地 Web 交互牌桌 GambleRL 后端与前端页面
├── tests/                               # 规则单元测试 (12项) 与 Web 接口测试 (7游戏)
├── scripts/                             # 数据采样、训练、增强、消融、评估、绘图与 Web 启动脚本
├── results/
│   ├── models/                          # 30 个最终模型权重 (.pt)
│   ├── analysis/                        # Elo、可利用度、21点汇总与复盘数据 (.csv/.json)
│   ├── ablations/                       # 隐层规模与熵正则对照实验结果及权重
│   ├── boosted/                         # 扩大算力训练的对比权重与汇总
│   ├── eda/                             # 528,944 条交互轨迹统计数据
│   └── logs*/                           # 训练与长程收敛曲线日志 (.csv)
└── report/
    └── figures/                         # 实验统计图 (tight_fig1~8) 与 UI 运行截图 (ui_*.png)
```

---

## 五、 运行与复现命令

> 仓库已内置全部 30 个最终模型权重（`results/models/`）与评测结果。若仅复查测试或体验交互牌桌，直接运行前 3 步即可，无需重跑训练。

```bash
# 1. 安装依赖（Python 3.10+）
pip install -r requirements.txt

# 2. 运行测试
python -m tests.test_all_envs
python -m tests.test_web_arena

# 3. 启动 Web 交互牌桌 GambleRL
python -m scripts.run_arena --port 8080

# 4. 从零完整复现实验与图表（可选，耗时较长；请按依赖顺序执行）
python -m scripts.collect_and_eda
python -m scripts.train_all --device cpu --threads 4 --seed 2026
python -m scripts.train_bj_betsizer
python -m scripts.run_aligned_and_ablations
python -m scripts.run_boost_experiments
python -m scripts.evaluate_and_explain --device cpu --threads 4 --seed 80000
python -m scripts.promote_and_reeval
python -m scripts.run_long_aligned_curves
python -m scripts.generate_tight_figs   # 重绘 8 张 Matplotlib 实验统计图 (tight_fig1~8)
```

---

## 免责声明

本项目仅用于课程作业与强化学习/博弈论学术研究，不含任何真实资金交互，禁止用于任何形式的违法赌博用途。

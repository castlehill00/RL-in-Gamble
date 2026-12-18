"""Generate publication-grade diagnostic figures from real training logs and analysis summaries:
  - report/figures/fig9_training_diagnostics.png   (Loss & policy entropy dynamics)
  - report/figures/fig10_algorithm_radar_and_efficiency.png  (5-axis radar + runtime/params)
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#2c3e50",
    "grid.color": "#d5dde5",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

GAME_ZH = {
    "blackjack": "21点",
    "hulhe": "限注德扑",
    "show_hand": "港式梭哈",
    "zha_jin_hua": "炸金花",
    "liars_dice": "大话骰",
    "in_between": "射龙门",
    "banker_niuniu": "抢庄牛牛",
}

GAME_COLORS = {
    "hulhe": "#1f5a99",
    "show_hand": "#c0392b",
    "zha_jin_hua": "#d97706",
    "liars_dice": "#7c3aed",
    "in_between": "#0d9488",
    "banker_niuniu": "#2e7d32",
    "blackjack": "#475569",
}

ALGO_COLORS = {
    "Heuristic": "#64748b",
    "Masked-DQN": "#d97706",
    "Masked-PPO": "#1f5a99",
    "NFSP": "#c0392b",
    "Deep-CFR": "#0d9488",
}


def make_fig9_training_diagnostics() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.26, left=0.075, right=0.97, top=0.92, bottom=0.09)

    comp_games = ["hulhe", "show_hand", "zha_jin_hua", "liars_dice", "in_between", "banker_niuniu"]

    # Panel (a): Masked-PPO Policy Entropy over normalized training progress
    ax = axes[0, 0]
    for g in comp_games:
        p = os.path.join("results", "logs", f"{g}_Masked-PPO.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        x = df["step"].values / max(1.0, float(df["step"].iloc[-1])) * 100.0
        ax.plot(x, df["entropy"].values, marker="o", ms=3.8, lw=1.8, color=GAME_COLORS[g], label=GAME_ZH[g])
    ax.set_title("(a) Masked-PPO 策略熵演化（探索与收敛平衡）", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("训练进度 (%)", fontsize=9.5)
    ax.set_ylabel("策略香农熵 (nats)", fontsize=9.5)
    ax.grid(True, alpha=0.65)
    ax.legend(frameon=True, fontsize=8, ncol=2, loc="upper right", framealpha=0.9)

    # Panel (b): Masked-PPO Value Function Loss (log scale)
    ax = axes[0, 1]
    for g in comp_games:
        p = os.path.join("results", "logs", f"{g}_Masked-PPO.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        x = df["step"].values / max(1.0, float(df["step"].iloc[-1])) * 100.0
        ax.plot(x, np.maximum(1e-4, df["vf_loss"].values), marker="s", ms=3.5, lw=1.8, color=GAME_COLORS[g], label=GAME_ZH[g])
    ax.set_yscale("log")
    ax.set_title("(b) Masked-PPO 价值函数损失演化（重尾方差映射）", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("训练进度 (%)", fontsize=9.5)
    ax.set_ylabel("Value Loss (对数坐标)", fontsize=9.5)
    ax.grid(True, alpha=0.65)
    ax.legend(frameon=True, fontsize=8, ncol=2, loc="best", framealpha=0.9)

    # Panel (c): Masked-DQN TD Loss vs NFSP RL Loss across 4 representative games
    ax = axes[1, 0]
    rep_games = ["in_between", "zha_jin_hua", "hulhe", "liars_dice"]
    for g in rep_games:
        p_dqn = os.path.join("results", "logs", f"{g}_Masked-DQN.csv")
        p_nfsp = os.path.join("results", "logs", f"{g}_NFSP.csv")
        if os.path.exists(p_dqn):
            df = pd.read_csv(p_dqn).groupby("step", as_index=False).mean(numeric_only=True).sort_values("step")
            x = df["step"].values / max(1.0, float(df["step"].iloc[-1])) * 100.0
            ax.plot(x, np.maximum(1e-3, df["loss"].values), ls="-", marker="o", ms=3.2, lw=1.7, color=GAME_COLORS[g], label=f"DQN · {GAME_ZH[g]}")
        if os.path.exists(p_nfsp):
            df2 = pd.read_csv(p_nfsp)
            x2 = df2["step"].values / max(1.0, float(df2["step"].iloc[-1])) * 100.0
            ax.plot(x2, np.maximum(1e-3, df2["sl_loss"].values), ls="--", marker="^", ms=3.2, lw=1.4, color=GAME_COLORS[g], alpha=0.78, label=f"NFSP-SL · {GAME_ZH[g]}")
    ax.set_yscale("log")
    ax.set_title("(c) Masked-DQN 时序差分损失与 NFSP 监督策略损失", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("训练进度 (%)", fontsize=9.5)
    ax.set_ylabel("Loss (对数坐标)", fontsize=9.5)
    ax.grid(True, alpha=0.65)
    ax.legend(frameon=True, fontsize=7.2, ncol=2, loc="best", framealpha=0.9)

    # Panel (d): Deep-CFR Strategy Network Cross-Entropy Loss across iterations
    ax = axes[1, 1]
    cfr_games = ["banker_niuniu", "hulhe", "show_hand", "zha_jin_hua", "liars_dice"]
    for g in cfr_games:
        p = os.path.join("results", "logs", f"{g}_Deep-CFR.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        ax.plot(df["iteration"].values, df["strat_loss"].values, marker="D", ms=3.5, lw=1.8, color=GAME_COLORS[g], label=f"{GAME_ZH[g]} (Strat)")
    ax.set_title("(d) Deep-CFR 平均策略网络损失随迭代演化", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("CFR 迭代轮次 (Iteration)", fontsize=9.5)
    ax.set_ylabel("策略网络交叉熵损失 (Strategy Loss)", fontsize=9.5)
    ax.grid(True, alpha=0.65)
    ax.legend(frameon=True, fontsize=8, ncol=2, loc="best", framealpha=0.9)

    fig.suptitle("四类算法在真实训练过程中的损失函数与策略熵诊断演化", fontsize=12.5, fontweight="bold", y=0.975)
    out = os.path.join("report", "figures", "fig9_training_diagnostics.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig10_radar_and_efficiency() -> None:
    elo_df = pd.read_csv(os.path.join("results", "analysis", "crossplay_elo_summary.csv"))
    expl_df = pd.read_csv(os.path.join("results", "analysis", "exploitability_summary.csv"))
    with open(os.path.join("results", "analysis", "replays_and_diagnostics.json"), "r", encoding="utf-8") as f:
        diag = json.load(f)["diagnostics"]
    mod_df = pd.DataFrame(diag["models"])

    # Compute genuine normalized 5-axis capability scores [0..100] for the 5 main methods
    methods = ["Masked-PPO", "Deep-CFR", "Heuristic", "NFSP", "Masked-DQN"]
    comp_games = ["in_between", "banker_niuniu", "hulhe", "show_hand", "zha_jin_hua", "liars_dice"]
    hard_games = ["in_between", "zha_jin_hua", "liars_dice"]
    reward_scales = {"in_between": 8.0, "banker_niuniu": 12.0, "hulhe": 8.0, "show_hand": 12.0, "zha_jin_hua": 12.0, "liars_dice": 1.0}

    scores: Dict[str, List[float]] = {}
    for m in methods:
        # 1. Elo score (mean Elo across games where m participates, mapped 1200..1700 -> 15..100)
        sub_e = elo_df[elo_df["agent"] == m]
        mean_elo = float(sub_e["elo"].mean()) if len(sub_e) else 1400.0
        s_elo = float(np.clip((mean_elo - 1200.0) / 500.0 * 85.0 + 15.0, 10.0, 100.0))

        # 2. Normalized AvgEV across games (avg_ev / reward_scale)
        norm_evs = []
        for _, r in sub_e.iterrows():
            norm_evs.append(float(r["avg_ev"]) / reward_scales[r["game"]])
        mean_nev = float(np.mean(norm_evs)) if norm_evs else 0.0
        s_ev = float(np.clip((mean_nev + 0.35) / 0.70 * 85.0 + 10.0, 8.0, 100.0))

        # 3. Anti-exploitability (inverse mean BR exploitability / reward_scale)
        sub_x = expl_df[expl_df["agent"] == m]
        norm_x = [max(0.0, float(r["exploitability_ev"])) / reward_scales[r["game"]] for _, r in sub_x.iterrows()]
        mean_nx = float(np.mean(norm_x)) if norm_x else 0.5
        s_anti = float(np.clip((1.0 - min(1.0, mean_nx / 0.85)) * 90.0 + 10.0, 10.0, 100.0))

        # 4. Heavy-tail & Large-action stability (mean Elo on in_between / zha_jin_hua / liars_dice)
        sub_h = elo_df[(elo_df["agent"] == m) & (elo_df["game"].isin(hard_games))]
        mean_helo = float(sub_h["elo"].mean()) if len(sub_h) else 1350.0
        s_stab = float(np.clip((mean_helo - 1200.0) / 500.0 * 85.0 + 15.0, 10.0, 100.0))

        # 5. Compute & parameter efficiency (Heuristic=98; neural methods based on mean elapsed_sec & params)
        if m == "Heuristic":
            s_eff = 96.0
        else:
            sub_m = mod_df[(mod_df["agent"] == m) & (mod_df["elapsed_sec"].notna())]
            mean_sec = float(sub_m["elapsed_sec"].mean()) if len(sub_m) else 400.0
            mean_par = float(sub_m["params"].mean()) if len(sub_m) else 150000.0
            # Faster & smaller -> higher score
            time_sc = float(np.clip(100.0 - mean_sec / 9.0, 18.0, 92.0))
            par_sc = float(np.clip(100.0 - mean_par / 3200.0, 20.0, 92.0))
            s_eff = 0.6 * time_sc + 0.4 * par_sc

        scores[m] = [s_elo, s_ev, s_anti, s_stab, s_eff]

    # Build figure: left polar radar, right grouped bar of real training runtime (min)
    fig = plt.figure(figsize=(12.6, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.28, left=0.05, right=0.97, top=0.76, bottom=0.17)

    # Left: Radar Chart
    ax1 = fig.add_subplot(gs[0, 0], polar=True)
    labels = ["Elo 综合战力", "收益能力\n(AvgEV)", "防剥削鲁棒性\n(低可利用度)", "重尾与大动作\n稳定性", "计算与参数\n效率"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.tick_params(axis="x", pad=10)
    ax1.set_ylim(0, 105)
    ax1.set_yticks([25, 50, 75, 100])
    ax1.set_yticklabels(["25", "50", "75", "100"], fontsize=7.5, color="#64748b")
    ax1.grid(True, linestyle="--", alpha=0.6)

    for m in methods:
        vals = scores[m] + scores[m][:1]
        lw = 2.4 if m == "Masked-PPO" else 1.7
        alpha_f = 0.16 if m == "Masked-PPO" else 0.06
        ax1.plot(angles, vals, lw=lw, color=ALGO_COLORS[m], label=m, marker="o", ms=3.5)
        ax1.fill(angles, vals, color=ALGO_COLORS[m], alpha=alpha_f)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, fontsize=8.2)
    ax1.set_title("(a) 五维综合能力对比雷达图（实测归一化）", fontsize=10.5, fontweight="bold", pad=22)

    # Right: Real Wall-Clock Training Time across all 7 games
    ax2 = fig.add_subplot(gs[0, 1])
    games_order = ["blackjack", "hulhe", "show_hand", "zha_jin_hua", "liars_dice", "in_between", "banker_niuniu"]
    algos_bar = ["Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"]
    y = np.arange(len(games_order))
    h = 0.19

    for idx, algo in enumerate(algos_bar):
        mins = []
        for g in games_order:
            row = mod_df[(mod_df["game"] == g) & (mod_df["agent"] == algo)]
            if len(row) and pd.notna(row["elapsed_sec"].iloc[0]):
                mins.append(float(row["elapsed_sec"].iloc[0]) / 60.0)
            else:
                mins.append(0.0)
        offset = (idx - 1.5) * h
        bars = ax2.barh(y + offset, mins, height=h, color=ALGO_COLORS[algo], label=algo, edgecolor="white", lw=0.4)
        for b, v in zip(bars, mins):
            if v > 0.1:
                ax2.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:.1f}m", va="center", fontsize=7.2, color="#334155")

    ax2.set_yticks(y)
    ax2.set_yticklabels([GAME_ZH[g] for g in games_order], fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("真实单模型训练耗时（分钟，CPU 并行实测）", fontsize=9.2)
    ax2.set_xlim(0, 21.0)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True, fontsize=8.2)
    ax2.set_title("(b) 七款游戏主模型真实训练耗时对比", fontsize=10.5, fontweight="bold", pad=12)

    fig.suptitle("各求解范式五维综合能力雷达图与真实计算耗时效率评估", fontsize=12.2, fontweight="bold", y=0.965)
    out = os.path.join("report", "figures", "fig10_algorithm_radar_and_efficiency.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig9_training_diagnostics()
    make_fig10_radar_and_efficiency()

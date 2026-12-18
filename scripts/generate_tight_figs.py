"""Generate 9 focused, single-purpose 300-DPI figures for tight 1-to-1 report integration.

Every figure is designed to pair directly with a single short analytical paragraph ("一图一议"):
  1. `tight_fig1_eda.png`          (Sec 2.2): 2-panel legal branching & heavy-tail payoff kurtosis.
  2. `tight_fig2_aligned_curves.png` (Sec 3.2): Step-aligned 13-point training curves (0->240k BJ, 0->120k 2P, 0->30 CFR).
  3. `tight_fig3_rq1_elo_exploit.png` (Sec 4.1): 2-panel 6-game Elo ratings & BR-PPO exploitability.
  4. `tight_fig4_rq2_dqn_vs_ppo.png` (Sec 4.2): 2-panel In-Between conditional EV bet curve & aligned TD/Value loss stability.
  5. `tight_fig5_rq3_sp_cfr.png`   (Sec 4.3): 2-panel Opponent-Pool vs NaiveSP curves & Deep-CFR tree-depth convergence.
  6. `tight_fig6_ab_sweeps.png`    (Sec 4.4): 2-panel Controlled Exp A (Hidden 64/192/384) & Exp B (ent_coef 0/0.015/0.08).
  7. `tight_fig7_rq4_blackjack.png` (Sec 4.5): 2-panel Blackjack Hard-hand strategy matrix & Hi-Lo True Count bet ramp.
  8. `tight_fig8_rq4_imperfect.png` (Sec 4.5): 3-panel ZJH hand-percentile spectrum, Liar's Dice Zhai rate, Show Hand aggression.
  9. `tight_fig9_ui_montage.png`   (Sec 5.2): 2x2 high-DPI showcase of 4 representative Web Arena game tables.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.envs import ALL_GAMES

ALGO_STYLE = {
    "Random":          {"color": "#8C96A0", "ls": ":",  "marker": "x"},
    "Heuristic":       {"color": "#6C7A89", "ls": "--", "marker": "s"},
    "BasicStrat+HiLo": {"color": "#7A9A45", "ls": "-.", "marker": "D"},
    "PPO-CountSizer":  {"color": "#C44E52", "ls": "-",  "marker": "*"},
    "PPO-Curriculum":  {"color": "#7E68AF", "ls": "--", "marker": "P"},
    "Masked-DQN":      {"color": "#D9822B", "ls": "-.", "marker": "^"},
    "PPO-NaiveSP":     {"color": "#B88655", "ls": ":",  "marker": "v"},
    "Masked-PPO":      {"color": "#2C4B7C", "ls": "-",  "marker": "o"},
    "NFSP":            {"color": "#1B9E8E", "ls": "-",  "marker": "D"},
    "Deep-CFR":        {"color": "#C44E52", "ls": "-",  "marker": "P"},
}

GAME_CN = {
    "blackjack": "21点",
    "in_between": "射龙门",
    "banker_niuniu": "抢庄牛牛",
    "hulhe": "限注德扑",
    "show_hand": "港式梭哈",
    "zha_jin_hua": "炸金花",
    "liars_dice": "大话骰",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.75,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#E0E0E0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.45,
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titlepad": 4.5,
    "axes.labelsize": 8.0,
    "axes.labelpad": 3.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "lines.linewidth": 1.35,
    "lines.markersize": 3.3,
    "legend.fontsize": 7.1,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.fancybox": False,
})

FIG_DIR = os.path.join("report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig: plt.Figure, stem: str) -> None:
    out = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[TIGHT-FIG] Saved {out}")


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. Section 2.2: Compact 2-panel Data Layer EDA
# ---------------------------------------------------------------------------
def gen_fig1_eda() -> None:
    eda_df = pd.read_csv("results/eda/eda_summary.csv")
    games = ALL_GAMES
    labels = [GAME_CN[g] for g in games]
    x = np.arange(len(games))

    fig, axes = plt.subplots(1, 2, figsize=(5.85, 2.28))

    ax = axes[0]
    rand_leg = [float(eda_df[(eda_df.game == g) & (eda_df.policy == "Random")]["avg_legal_actions"].values[0]) for g in games]
    heur_leg = [float(eda_df[(eda_df.game == g) & (eda_df.policy == "Heuristic")]["avg_legal_actions"].values[0]) for g in games]
    ax.bar(x - 0.18, rand_leg, width=0.35, color="#8C96A0", edgecolor="#1A1A1A", linewidth=0.55, label="随机策略")
    ax.bar(x + 0.18, heur_leg, width=0.35, color="#2C4B7C", edgecolor="#1A1A1A", linewidth=0.55, label="启发式基线")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 160)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("平均合法动作数 (对数)")
    ax.set_title("(a) 每步平均合法动作数对比")
    ax.legend(loc="upper left")

    ax = axes[1]
    rand_std = [float(eda_df[(eda_df.game == g) & (eda_df.policy == "Random")]["payoff_std"].values[0]) for g in games]
    heur_std = [float(eda_df[(eda_df.game == g) & (eda_df.policy == "Heuristic")]["payoff_std"].values[0]) for g in games]
    ax.bar(x - 0.18, rand_std, width=0.35, color="#C44E52", edgecolor="#1A1A1A", linewidth=0.55, label="随机策略")
    ax.bar(x + 0.18, heur_std, width=0.35, color="#D9822B", edgecolor="#1A1A1A", linewidth=0.55, label="启发式基线")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 900)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("单局收益标准差 (筹码, 对数)")
    ax.set_title("(b) 单局筹码收益波动标准差对比")
    ax.legend(loc="upper right")

    fig.subplots_adjust(wspace=0.32)
    _save(fig, "tight_fig1_eda")


def _ema(arr: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    if len(arr) <= 1:
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = float(arr[0])
    for i in range(1, len(arr)):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * out[i - 1]
    return out


# ---------------------------------------------------------------------------
# 2. Section 3.2: 7-Game (1-Game-1-Panel, Top-4 / Bottom-3) Aligned Convergence Curves
# ---------------------------------------------------------------------------
def gen_fig2_aligned_curves() -> None:
    fig = plt.figure(figsize=(7.45, 4.05))
    gs = fig.add_gridspec(2, 8, wspace=1.95, hspace=0.72)
    legend_handles: Dict[str, Any] = {}

    def _plot_rl_curve(ax, x_arr, y_raw, st, label, se_arr=None, markevery=2):
        y_smooth = _ema(y_raw, alpha=0.55)
        ax.plot(x_arr, y_raw, color=st["color"], ls="-", lw=0.68, alpha=0.24)
        if se_arr is not None:
            ax.fill_between(x_arr, y_smooth - se_arr, y_smooth + se_arr, color=st["color"], alpha=0.11, linewidth=0)
        ln, = ax.plot(
            x_arr, y_smooth,
            color=st["color"], ls=st["ls"], marker=st["marker"],
            markevery=markevery, ms=2.8, lw=1.32, label=label,
        )
        return ln

    # (a) Blackjack ROI (%) [0 -> 40 x 10^4 steps] at gs[0, 0:2]
    ax_bj = fig.add_subplot(gs[0, 0:2])
    for algo in ("Masked-DQN", "Masked-PPO"):
        p = os.path.join("results", "logs_long", f"blackjack_{algo}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p).sort_values("aligned_step")
        st = ALGO_STYLE[algo]
        x_v = df["aligned_step"].to_numpy() / 1e4
        y_v = df["roi_pct"].to_numpy()
        se_v = (df["ci95_per_100"].to_numpy() / np.maximum(1.0, df["avg_bet"].to_numpy())) / 1.96 if "ci95_per_100" in df.columns else None
        legend_handles[algo] = _plot_rl_curve(ax_bj, x_v, y_v, st, algo, se_v)
    ax_bj.axhline(-0.90, color="#666666", ls="--", lw=0.65)
    ax_bj.set_xlim(0, 40)
    ax_bj.set_xticks([0, 20, 40])
    ax_bj.set_ylim(-66, 3)
    ax_bj.set_title("(a) 21点", pad=13.5, fontsize=8.2)
    ax_bj.set_xlabel("训练步数 ($\\times 10^4$)", fontsize=7.4)
    ax_bj.set_ylabel("资金回报率 ROI (%)", fontsize=7.3, labelpad=2.2)

    # (b)-(g) 6 Competitive Games: Row 0 cols 2:4, 4:6, 6:8; Row 1 centered cols 1:3, 3:5, 5:7
    panels_2p = [
        (gs[0, 2:4], "hulhe", "(b) 单挑限注德扑", True, "对启发式局均收益"),
        (gs[0, 4:6], "show_hand", "(c) 港式梭哈", True, "对基准池局均收益"),
        (gs[0, 6:8], "zha_jin_hua", "(d) 炸金花", True, "对启发式局均收益"),
        (gs[1, 1:3], "liars_dice", "(e) 大话骰 (10骰)", True, "对启发式局均得分"),
        (gs[1, 3:5], "in_between", "(f) 射龙门", False, "对启发式靴均收益"),
        (gs[1, 5:7], "banker_niuniu", "(g) 明牌抢庄牛牛", True, "对启发式局均收益"),
    ]

    for spec, g, title, has_cfr, ylabel_str in panels_2p:
        ax = fig.add_subplot(spec)
        for algo in ("Masked-DQN", "Masked-PPO", "NFSP"):
            p = os.path.join("results", "logs_long", f"{g}_{algo}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p).sort_values("aligned_step")
            st = ALGO_STYLE[algo]
            x_v = df["aligned_step"].to_numpy() / 1e4
            if g == "show_hand":
                y_v = (0.5 * (df["ev_vs_rand"] + df["ev_vs_heur"])).to_numpy()
                se_v = (0.5 * np.sqrt(df["ci95_vs_rand"] ** 2 + df["ci95_vs_heur"] ** 2) / 1.96).to_numpy()
            else:
                y_v = df["ev_vs_heur"].to_numpy()
                se_v = (df["ci95_vs_heur"] / 1.96).to_numpy() if "ci95_vs_heur" in df.columns else None
            legend_handles[algo] = _plot_rl_curve(ax, x_v, y_v, st, algo, se_v, markevery=3)

        if has_cfr:
            p_cfr = os.path.join("results", "logs_long", f"{g}_Deep-CFR.csv")
            if os.path.exists(p_cfr):
                df_c = pd.read_csv(p_cfr).sort_values("aligned_step")
                st_c = ALGO_STYLE["Deep-CFR"]
                x_c = df_c["aligned_step"].to_numpy() * (36.0 / 50.0)
                if g == "show_hand":
                    y_c = (0.5 * (df_c["ev_vs_rand"] + df_c["ev_vs_heur"])).to_numpy()
                    se_c = (0.5 * np.sqrt(df_c["ci95_vs_rand"] ** 2 + df_c["ci95_vs_heur"] ** 2) / 1.96).to_numpy()
                else:
                    y_c = df_c["ev_vs_heur"].to_numpy()
                    se_c = (df_c["ci95_vs_heur"] / 1.96).to_numpy() if "ci95_vs_heur" in df_c.columns else None
                legend_handles["Deep-CFR"] = _plot_rl_curve(ax, x_c, y_c, st_c, "Deep-CFR (上轴: 0→50轮)", se_c, markevery=2)

                ax_top = ax.twiny()
                ax_top.set_xlim(0, 50)
                ax_top.set_xticks([0, 25, 50])
                ax_top.set_xticklabels(["0", "25", "50轮"], fontsize=6.2, color="#8B2629")
                ax_top.tick_params(axis="x", pad=1.2, length=2.0, width=0.6, colors="#8B2629")
                ax_top.grid(False)

        ax.axhline(0.0, color="#666666", ls="--", lw=0.65)
        ax.set_xlim(0, 36)
        ax.set_xticks([0, 18, 36])
        ax.set_title(title, pad=13.5, fontsize=8.2)
        ax.set_xlabel("训练步数 ($\\times 10^4$)", fontsize=7.4)
        ax.set_ylabel(ylabel_str, fontsize=7.3, labelpad=2.2)

    order = ["Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"]
    handles = [legend_handles[k] for k in order if k in legend_handles]
    labels = ["Deep-CFR (上轴 0→50轮)" if k == "Deep-CFR" else k for k in order if k in legend_handles]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=7.2, columnspacing=1.1)
    fig.subplots_adjust(top=0.84)
    _save(fig, "tight_fig2_aligned_curves")


# ---------------------------------------------------------------------------
# 3. Section 4.1 (RQ1): 6-Game Elo Ratings & BR-PPO Exploitability
# ---------------------------------------------------------------------------
def gen_fig3_rq1_elo_exploit() -> None:
    comp_games = ["in_between", "banker_niuniu", "hulhe", "show_hand", "zha_jin_hua", "liars_dice"]
    expl_df = pd.read_csv("results/analysis/exploitability_summary.csv")
    elo_df = pd.read_csv("results/analysis/crossplay_elo_summary.csv")
    algos = ["Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"]
    x = np.arange(len(comp_games))
    w = 0.155

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.35))

    # (a) Elo Ratings
    ax = axes[0]
    for a_i, algo in enumerate(algos):
        vals = []
        for g in comp_games:
            sub = elo_df[(elo_df.game == g) & (elo_df.agent == algo)]
            vals.append(float(sub["elo"].values[0]) if len(sub) > 0 else np.nan)
        offset = (a_i - (len(algos) - 1) / 2.0) * w
        vx = [xi + offset for xi, v in zip(x, vals) if not np.isnan(v)]
        vv = [v for v in vals if not np.isnan(v)]
        ax.bar(vx, vv, width=w, color=ALGO_STYLE[algo]["color"], edgecolor="#1A1A1A", linewidth=0.5, label=algo)
    ax.axhline(1500.0, color="#555555", ls="--", lw=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels([GAME_CN[g] for g in comp_games], rotation=26, ha="right")
    ax.set_ylim(1150, 1850)
    ax.set_ylabel("综合 Elo 评分")
    ax.set_title("(a) 六款双人游戏交叉对撞 Elo 评分")

    # (b) Normalized BR Exploitability
    scales = {"in_between": 8.0, "banker_niuniu": 12.0, "hulhe": 8.0, "show_hand": 12.0, "zha_jin_hua": 12.0, "liars_dice": 1.0}
    ax = axes[1]
    for a_i, algo in enumerate(algos):
        vals, errs = [], []
        for g in comp_games:
            sub = expl_df[(expl_df.game == g) & (expl_df.agent == algo)]
            if len(sub) > 0:
                rn = float(sub["exploitability_ev"].values[0]) / scales[g]
                re = float(sub["ci95"].values[0]) / scales[g]
                vals.append(float(np.log1p(max(0.0, rn))))
                errs.append(re / (1.0 + max(0.0, rn)))
            else:
                vals.append(np.nan)
                errs.append(0.0)
        offset = (a_i - (len(algos) - 1) / 2.0) * w
        vx = [xi + offset for xi, v in zip(x, vals) if not np.isnan(v)]
        vv = [v for v in vals if not np.isnan(v)]
        ve = [e for v, e in zip(vals, errs) if not np.isnan(v)]
        ax.bar(
            vx, vv, width=w, yerr=ve, capsize=1.3,
            color=ALGO_STYLE[algo]["color"], edgecolor="#1A1A1A", linewidth=0.5,
            error_kw={"elinewidth": 0.55}, label=algo,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([GAME_CN[g] for g in comp_games], rotation=26, ha="right")
    ax.set_ylim(0, 2.65)
    ax.set_ylabel("对数可利用度 $\\ln(1+\\epsilon/s)$")
    ax.set_title("(b) 最佳响应攻击可利用度 (越低越稳健)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=5, fontsize=7.1)
    fig.subplots_adjust(wspace=0.28)
    _save(fig, "tight_fig3_rq1_elo_exploit")


# ---------------------------------------------------------------------------
# 4. Section 4.2 (RQ2): Heavy-Tail & Large-Action Stability (DQN vs PPO)
# ---------------------------------------------------------------------------
def gen_fig4_rq2_dqn_vs_ppo() -> None:
    ib_data = _load_json("results/analysis/analysis_in_between.json")["explainability"]
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.30))

    # (a) In-Between Conditional EV vs Bet Pot Fraction
    ax = axes[0]
    for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP"):
        if name not in ib_data:
            continue
        st = ALGO_STYLE[name]
        ax.plot(
            ib_data[name]["ev_bin_centers"],
            ib_data[name]["ev_mean_bet_frac"],
            color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.0, lw=1.3, label=name,
        )
    ax.axvline(0.0, color="#C44E52", ls="--", lw=0.75)
    ax.set_xlabel("单注条件期望收益 (EV/Unit)")
    ax.set_ylabel("平均下注底池比例")
    ax.set_title("(a) 射龙门：正负期望区间控仓曲线")
    ax.legend(loc="upper left", fontsize=6.6)

    # (b) Aligned TD Loss (DQN) vs Value Loss (PPO) on In-Between & Liar's Dice (steps 10k..120k)
    ax = axes[1]
    loss_specs = [
        ("in_between", "Masked-DQN", "loss", "#D9822B", "-", "^", "DQN · 射龙门 (TD)"),
        ("in_between", "Masked-PPO", "vf_loss", "#2C4B7C", "-", "o", "PPO · 射龙门 (VF)"),
        ("liars_dice", "Masked-DQN", "loss", "#C44E52", "--", "v", "DQN · 大话骰 (TD)"),
        ("liars_dice", "Masked-PPO", "vf_loss", "#1B9E8E", "--", "s", "PPO · 大话骰 (VF)"),
    ]
    for g, algo, col_name, col, ls, mk, lbl in loss_specs:
        p = os.path.join("results", "logs_aligned", f"{g}_{algo}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p).sort_values("aligned_step")
        df = df[df["aligned_step"] > 0]
        y = np.maximum(1e-4, df[col_name].fillna(0.0).to_numpy())
        ax.plot(df["aligned_step"].to_numpy() / 1e4, y, color=col, ls=ls, marker=mk, ms=2.9, lw=1.25, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(1, 12)
    ax.set_xticks([1, 4, 8, 12])
    ax.set_xlabel("训练步数 ($\\times 10^4$)")
    ax.set_ylabel("损失值 (对数坐标)")
    ax.set_title("(b) 重尾与百维动作下的价值拟合损失")
    ax.legend(loc="best", fontsize=6.4)

    fig.subplots_adjust(wspace=0.30)
    _save(fig, "tight_fig4_rq2_dqn_vs_ppo")


# ---------------------------------------------------------------------------
# 5. Section 4.3 (RQ3): Opponent-Pool Ablation & Deep-CFR Tree-Depth Boundary
# ---------------------------------------------------------------------------
def gen_fig5_rq3_sp_cfr() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.30))

    # (a) Masked-PPO (Pool) vs PPO-NaiveSP aligned normalized EV vs Heuristic (0..120k)
    ax = axes[0]
    sp_games = [
        ("hulhe", 8.0, "#2C4B7C", "限注德扑"),
        ("zha_jin_hua", 12.0, "#D9822B", "炸金花"),
        ("liars_dice", 1.0, "#1B9E8E", "大话骰"),
    ]
    for g, scale, col, g_cn in sp_games:
        p_pool = os.path.join("results", "logs_aligned", f"{g}_Masked-PPO.csv")
        p_naive = os.path.join("results", "logs_aligned", f"{g}_PPO-NaiveSP.csv")
        if os.path.exists(p_pool):
            df1 = pd.read_csv(p_pool).sort_values("aligned_step")
            ax.plot(df1["aligned_step"] / 1e4, df1["ev_vs_heur"] / scale, color=col, ls="-", marker="o", ms=2.8, lw=1.3, label=f"{g_cn} (对手池)")
        if os.path.exists(p_naive):
            df2 = pd.read_csv(p_naive).sort_values("aligned_step")
            ax.plot(df2["aligned_step"] / 1e4, df2["ev_vs_heur"] / scale, color=col, ls=":", marker="x", ms=3.0, lw=1.1, alpha=0.82, label=f"{g_cn} (NaiveSP)")
    ax.axhline(0.0, color="#666666", ls="--", lw=0.65)
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(-0.98, 0.58)
    ax.set_xlabel("训练步数 ($\\times 10^4$)")
    ax.set_ylabel("对启发式归一化收益 (EV/尺度)")
    ax.set_title("(a) 历史对手池 vs 纯最新自博弈")
    ax.legend(loc="upper left", ncol=2, fontsize=5.7, columnspacing=0.55, handlelength=1.3)

    # (b) Deep-CFR Strategy Network Cross-Entropy Loss & Final Exploitability across tree depths
    ax = axes[1]
    cfr_depth_specs = [
        ("banker_niuniu", "#2C4B7C", "o", "抢庄牛牛 (浅树 3步)"),
        ("hulhe", "#1B9E8E", "s", "限注德扑 (4轮街次)"),
        ("liars_dice", "#7E68AF", "P", "大话骰 (均值 7.2步)"),
        ("zha_jin_hua", "#C44E52", "D", "炸金花 (深树 15轮)"),
    ]
    for g, col, mk, lbl in cfr_depth_specs:
        p = os.path.join("results", "logs_aligned", f"{g}_Deep-CFR.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p).sort_values("aligned_step")
        df_pos = df[df["aligned_step"] > 0]
        ax.plot(df_pos["aligned_step"], df_pos["strat_loss"], color=col, ls="-", marker=mk, ms=3.0, lw=1.25, label=lbl)
    ax.set_xlim(5, 30)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.set_xlabel("CFR 迭代轮次")
    ax.set_ylabel("平均策略网络交叉熵损失")
    ax.set_title("(b) 不同博弈树深度下 Deep-CFR 策略损失")
    ax.legend(loc="best", fontsize=6.3)

    fig.subplots_adjust(wspace=0.30)
    _save(fig, "tight_fig5_rq3_sp_cfr")


# ---------------------------------------------------------------------------
# 6. Section 4.4: Controlled Factor Sweeps (Exp A: Hidden Scale, Exp B: Entropy)
# ---------------------------------------------------------------------------
def gen_fig6_ab_sweeps() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.30))

    # (a) Experiment A: Hidden width {64, 192, 384} learning curves on Liar's Dice (111 actions) & ZJH
    ax = axes[0]
    h_styles = {
        64:  ("#8C96A0", "--", "^"),
        192: ("#2C4B7C", "-",  "o"),
        384: ("#1B9E8E", "-.", "s"),
    }
    for h, (col, ls, mk) in h_styles.items():
        p = os.path.join("results", "ablations", "logs", f"liars_dice_ExpA_Scale_h{h}_e0.015.csv")
        if os.path.exists(p):
            df = pd.read_csv(p).sort_values("aligned_step")
            ax.plot(df["aligned_step"] / 1e4, df["wr_vs_heur"], color=col, ls=ls, marker=mk, ms=3.0, lw=1.3, label=f"大话骰 H={h}")
    for h, (col, ls, mk) in h_styles.items():
        p = os.path.join("results", "ablations", "logs", f"zha_jin_hua_ExpA_Scale_h{h}_e0.015.csv")
        if os.path.exists(p):
            df = pd.read_csv(p).sort_values("aligned_step")
            ax.plot(df["aligned_step"] / 1e4, df["wr_vs_heur"], color=col, ls=":", marker=mk, ms=2.6, lw=1.05, alpha=0.78, label=f"炸金花 H={h}")
    ax.axhline(50.0, color="#666666", ls="--", lw=0.65)
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(0, 78)
    ax.set_xlabel("训练步数 ($\\times 10^4$)")
    ax.set_ylabel("对启发式胜率 (%)")
    ax.set_title("(a) 实验 A：网络隐层维度收敛对比")
    ax.legend(loc="upper left", ncol=2, fontsize=5.8, columnspacing=0.6)

    # (b) Experiment B: Entropy Regularization {0.0, 0.015, 0.08} policy entropy dynamics
    ax = axes[1]
    e_styles = [
        (0.000, "#C44E52", "--", "v", "ent=0"),
        (0.015, "#2C4B7C", "-",  "o", "ent=0.015"),
        (0.080, "#D9822B", "-.", "D", "ent=0.08"),
    ]
    for ent, col, ls, mk, lbl in e_styles:
        p = os.path.join("results", "ablations", "logs", f"liars_dice_ExpB_Entropy_h192_e{ent:.3f}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p).sort_values("aligned_step")
            ax.plot(df["aligned_step"] / 1e4, df["entropy"], color=col, ls=ls, marker=mk, ms=3.0, lw=1.3, label=f"大话骰 {lbl}")
    for ent, col, ls, mk, lbl in e_styles:
        p = os.path.join("results", "ablations", "logs", f"zha_jin_hua_ExpB_Entropy_h192_e{ent:.3f}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p).sort_values("aligned_step")
            ax.plot(df["aligned_step"] / 1e4, df["entropy"], color=col, ls=":", marker=mk, ms=2.5, lw=1.05, alpha=0.75, label=f"炸金花 ent={ent:g}")
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(0.0, 5.75)
    ax.set_xlabel("训练步数 ($\\times 10^4$)")
    ax.set_ylabel("策略香农熵 (nats)")
    ax.set_title("(b) 实验 B：熵正则系数与策略熵演化")
    ax.legend(loc="upper right", ncol=2, fontsize=5.6, columnspacing=0.5)

    fig.subplots_adjust(wspace=0.30)
    _save(fig, "tight_fig6_ab_sweeps")


# ---------------------------------------------------------------------------
# 7. Section 4.5 (RQ4 Part 1): Blackjack Emergent Basic Strategy & Card Counting
# ---------------------------------------------------------------------------
def gen_fig7_rq4_blackjack() -> None:
    data = _load_json("results/analysis/analysis_blackjack.json")["blackjack"]
    explain = data["explain"]

    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.30), gridspec_kw={"width_ratios": [1.08, 1.0]})

    ax = axes[0]
    hard_mat = np.array(explain["Masked-PPO"]["hard_best_action"], dtype=int)
    cmap_bj = mpl.colors.ListedColormap(["#4E79A7", "#59A14F", "#F28E2B", "#B07AA1", "#E15759"])
    ax.imshow(hard_mat, cmap=cmap_bj, vmin=0, vmax=4, aspect="auto")
    ax.set_xticks(range(10))
    ax.set_xticklabels(["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"], fontsize=6.8)
    ax.set_yticks(range(13))
    ax.set_yticklabels([str(t) for t in range(8, 21)], fontsize=6.5)
    ax.set_xlabel("庄家明牌")
    ax.set_ylabel("玩家硬牌点数")
    ax.set_title("(a) Masked-PPO 硬牌决策矩阵")
    ax.grid(False)
    code = {0: "H", 1: "S", 2: "D", 3: "P", 4: "R"}
    for r in range(13):
        for c in range(10):
            ax.text(c, r, code.get(int(hard_mat[r, c]), "H"), ha="center", va="center", color="white", fontsize=5.8)

    ax = axes[1]
    for name in ("Heuristic", "BasicStrat+HiLo", "Masked-PPO", "PPO-CountSizer"):
        if name not in explain:
            continue
        st = ALGO_STYLE[name]
        lbl = name.replace("BasicStrat+HiLo", "Hi-Lo 算牌基准")
        ax.plot(
            explain[name]["tc_bins"],
            explain[name]["tc_mean_bet"],
            color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.2, lw=1.3, label=lbl,
        )
    ax.set_xlabel("牌靴 Hi-Lo 真数 (True Count)")
    ax.set_ylabel("平均下注倍数 (×底注)")
    ax.set_title("(b) 牌靴真数与算牌注码阶梯")
    ax.legend(loc="upper left", fontsize=6.4)

    fig.subplots_adjust(wspace=0.32)
    _save(fig, "tight_fig7_rq4_blackjack")


# ---------------------------------------------------------------------------
# 8. Section 4.5 (RQ4 Part 2): Imperfect-Information Domain Strategy Emergence
# ---------------------------------------------------------------------------
def gen_fig8_rq4_imperfect() -> None:
    zjh = _load_json("results/analysis/analysis_zha_jin_hua.json")["explainability"]
    ld = _load_json("results/analysis/analysis_liars_dice.json")["explainability"]
    sh = _load_json("results/analysis/analysis_show_hand.json")["explainability"]

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.25))

    # (a) Zha Jin Hua Seen Action Spectrum
    ax = axes[0]
    sp = np.array(zjh["Masked-PPO"]["seen_by_pct"], dtype=np.float64)
    sp_prob = sp / np.maximum(1.0, sp.sum(axis=1, keepdims=True))
    bins_lbl = ["弱散", "强散", "对子", "顺/金", "豹/顺"]
    x = np.arange(5)
    bottom = np.zeros(5)
    a_lbls = ["跟注", "加注", "比牌", "弃牌"]
    a_cols = ["#2C4B7C", "#C44E52", "#D9822B", "#9AA5B1"]
    for k in range(4):
        ax.bar(x, sp_prob[:, k], bottom=bottom, width=0.60, color=a_cols[k], edgecolor="#1A1A1A", linewidth=0.45, label=a_lbls[k])
        bottom += sp_prob[:, k]
    ax.set_xticks(x)
    ax.set_xticklabels(bins_lbl, fontsize=6.4)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_ylabel("看牌后动作占比")
    ax.set_title("(a) 炸金花牌力动作谱 (PPO)")
    ax.legend(loc="upper center", ncol=2, fontsize=5.8, columnspacing=0.6, handlelength=1.0)

    # (b) Liar's Dice Zhai Rate vs Own Wild-1s
    ax = axes[1]
    for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "Deep-CFR"):
        if name not in ld:
            continue
        zb = np.array(ld[name]["zhai_by_ones"], dtype=np.float64)
        rates = 100.0 * zb[:, 1] / np.maximum(1.0, zb[:, 0])
        st = ALGO_STYLE[name]
        ax.plot(range(5), rates, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.0, lw=1.2, label=name)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0个", "1个", "2个", "3个", "≥4个"], fontsize=6.7)
    ax.set_ylim(-3, 75)
    ax.set_xlabel("己方持有赖子(1点)数")
    ax.set_ylabel("主动叫“斋”率 (%)")
    ax.set_title("(b) 大话骰“叫斋”反制规律")
    ax.legend(loc="upper right", fontsize=5.8)

    # (c) HK Show Hand Street x Strength Aggression Heatmap
    ax = axes[2]
    pick_s = "Masked-PPO" if "Masked-PPO" in sh else "NFSP"
    g_s = np.array(sh[pick_s]["street_strength_actions"], dtype=np.float64)
    tot_s = g_s.sum(axis=-1)
    agg_rate_s = np.where(tot_s > 0, 100.0 * (g_s[:, :, 2] + g_s[:, :, 3]) / np.maximum(1.0, tot_s), np.nan)
    cmap_g = plt.cm.PuBuGn.copy()
    cmap_g.set_bad(color="#F2F2F2")
    ax.imshow(agg_rate_s, cmap=cmap_g, vmin=0.0, vmax=95.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1弱", "Q2", "Q3", "Q4强"], fontsize=6.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["第2张", "第3张", "第4张", "第5张"], fontsize=6.6)
    ax.set_xlabel("明暗牌强度分位")
    ax.set_title(f"(c) 港式梭哈加注率 ({pick_s})")
    ax.grid(False)
    for r in range(4):
        for c in range(4):
            if tot_s[r, c] > 0:
                v = agg_rate_s[r, c]
                ax.text(c, r, f"{v:.0f}%", ha="center", va="center", color="white" if v > 52 else "#1A1A1A", fontsize=6.0)
            else:
                ax.text(c, r, "—", ha="center", va="center", color="#888888", fontsize=6.5)

    fig.subplots_adjust(wspace=0.34)
    _save(fig, "tight_fig8_rq4_imperfect")


# ---------------------------------------------------------------------------
# 9. Section 5.2: 2x2 Representative Web Arena Table Montage
# ---------------------------------------------------------------------------
def gen_fig9_ui_montage() -> None:
    items = [
        ("ui_blackjack.png", "(a) 21点：高真数 8× 算牌加注与牌靴透视"),
        ("ui_hulhe.png", "(b) 单挑限注德扑：四轮公共牌对战与概率分布"),
        ("ui_show_hand.png", "(c) 28张港式梭哈：明暗牌轮次与梭哈对决"),
        ("ui_in_between.png", "(d) 射龙门：连续牌靴宽跨度控仓命中"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.15))
    for ax, (fname, title) in zip(axes.flatten(), items):
        img_p = os.path.join(FIG_DIR, fname)
        img = plt.imread(img_p)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(title, fontsize=7.8, pad=3.5)
    fig.subplots_adjust(wspace=0.06, hspace=0.14)
    _save(fig, "tight_fig9_ui_montage")


def main() -> None:
    gen_fig1_eda()
    gen_fig2_aligned_curves()
    gen_fig3_rq1_elo_exploit()
    gen_fig4_rq2_dqn_vs_ppo()
    gen_fig5_rq3_sp_cfr()
    gen_fig6_ab_sweeps()
    gen_fig7_rq4_blackjack()
    gen_fig8_rq4_imperfect()
    gen_fig9_ui_montage()
    print("All 9 tight single-purpose figures generated successfully!")


if __name__ == "__main__":
    main()

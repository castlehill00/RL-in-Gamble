"""Generate all 8 publication-grade vector PDF + 300-DPI PNG figures for the course report.

Adheres strictly to ICAPS/AAAI camera-ready plotting standards:
  - 4-sided closed box spines (#1A1A1A, 0.7pt)
  - Muted restrained academic color palette
  - 1:1 print sizing (6.5–6.95 in full width), calibrated 7.0–8.5pt typography
  - Clean Chinese + English labels using Microsoft YaHei + DejaVu Sans
  - Dual output: report/figures/*.pdf (vector) + report/figures/*.png (300 DPI for QA)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.envs import ALL_GAMES

# ---------------------------------------------------------------------------
# Global Academic Plotting Style (ICAPS / AAAI Camera-Ready + Clean CJK)
# ---------------------------------------------------------------------------
MUTED_COLORS = [
    "#2C4B7C",  # deep navy
    "#1B9E8E",  # muted teal
    "#C44E52",  # muted crimson
    "#D9822B",  # muted amber
    "#7E68AF",  # muted plum
    "#6C7A89",  # slate gray
    "#7A9A45",  # olive
]

ALGO_STYLE = {
    "Random":          {"color": "#8C96A0", "ls": ":",  "marker": "x"},
    "Heuristic":       {"color": "#6C7A89", "ls": "--", "marker": "s"},
    "BasicStrat+HiLo": {"color": "#7A9A45", "ls": "-.", "marker": "D"},
    "PPO-CountSizer":  {"color": "#C44E52", "ls": "-",  "marker": "*"},
    "PPO-Curriculum":  {"color": "#7E68AF", "ls": "--", "marker": "P"},
    "Masked-DQN":      {"color": "#D9822B", "ls": "-.", "marker": "^"},
    "PPO-NaiveSP":     {"color": "#C9A27E", "ls": ":",  "marker": "v"},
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
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    # 4-sided closed box spines
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.7,
    "axes.axisbelow": True,
    # Subtle grid
    "axes.grid": True,
    "grid.color": "#DCDCDC",
    "grid.linestyle": "-",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.75,
    # Typography with clean CJK support
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 7.8,
    "axes.titlesize": 8.3,
    "axes.titleweight": "normal",
    "axes.titlepad": 4.0,
    "axes.labelsize": 8.0,
    "axes.labelpad": 3.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "lines.linewidth": 1.25,
    "lines.markersize": 3.3,
    "patch.linewidth": 0.65,
    "legend.fontsize": 7.2,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.fancybox": False,
    "legend.borderpad": 0.3,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 0.9,
})

FIG_DIR = os.path.join("report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[FIG] Saved {png_p}")


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 1: Data Layer EDA — Complexity, Heavy-Tail Risk & Covariate Shift
# ---------------------------------------------------------------------------
def gen_fig1_eda() -> None:
    eda_df = pd.read_csv("results/eda/eda_summary.csv")
    cov_path = "results/analysis/covariate_shift_rl.csv"
    cov_df = pd.read_csv(cov_path) if os.path.exists(cov_path) else None

    games = ALL_GAMES
    labels = [GAME_CN[g] for g in games]
    x = np.arange(len(games))
    w = 0.27

    fig, axes = plt.subplots(1, 3, figsize=(6.95, 2.25))

    # (a) Avg Legal Actions & Action Entropy (Heuristic vs Random)
    ax = axes[0]
    rand_leg = [eda_df[(eda_df.game == g) & (eda_df.policy == "Random")]["avg_legal_actions"].values[0] for g in games]
    heur_leg = [eda_df[(eda_df.game == g) & (eda_df.policy == "Heuristic")]["avg_legal_actions"].values[0] for g in games]
    ax.bar(x - 0.18, rand_leg, width=0.35, color=MUTED_COLORS[5], edgecolor="#1A1A1A", label="随机策略")
    ax.bar(x + 0.18, heur_leg, width=0.35, color=MUTED_COLORS[0], edgecolor="#1A1A1A", label="启发式基准")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylabel("平均合法分支数 (log)")
    ax.set_title("(a) 动态合法动作分支因子")
    ax.legend(loc="upper left")

    # (b) Heavy-Tail Risk: Excess Kurtosis (shifted log1p(max(0, kurt)))
    ax = axes[1]
    rand_k = [max(0.0, float(eda_df[(eda_df.game == g) & (eda_df.policy == "Random")]["excess_kurtosis"].values[0])) for g in games]
    heur_k = [max(0.0, float(eda_df[(eda_df.game == g) & (eda_df.policy == "Heuristic")]["excess_kurtosis"].values[0])) for g in games]
    ax.bar(x - 0.18, np.log1p(rand_k), width=0.35, color=MUTED_COLORS[2], edgecolor="#1A1A1A", label="随机策略")
    ax.bar(x + 0.18, np.log1p(heur_k), width=0.35, color=MUTED_COLORS[3], edgecolor="#1A1A1A", label="启发式基准")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylabel("超额峰度 $\\ln(1 + \\max(0, \\kappa))$")
    ax.set_title("(b) 单局收益重尾风险分布")
    ax.legend(loc="upper right")

    # (c) Covariate Shift: Action Entropy (Random -> Heuristic -> Converged RL)
    ax = axes[2]
    rand_h = [float(eda_df[(eda_df.game == g) & (eda_df.policy == "Random")]["entropy_bits"].values[0]) for g in games]
    heur_h = [float(eda_df[(eda_df.game == g) & (eda_df.policy == "Heuristic")]["entropy_bits"].values[0]) for g in games]
    ax.bar(x - w, rand_h, width=w, color=MUTED_COLORS[5], edgecolor="#1A1A1A", label="随机策略")
    ax.bar(x, heur_h, width=w, color=MUTED_COLORS[0], edgecolor="#1A1A1A", label="启发式基准")
    if cov_df is not None and len(cov_df) == len(games):
        rl_h = [float(cov_df[cov_df.game == g]["entropy_bits"].values[0]) for g in games]
        ax.bar(x + w, rl_h, width=w, color=MUTED_COLORS[1], edgecolor="#1A1A1A", label="最优RL策略")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylabel("动作香农熵 (bits)")
    ax.set_title("(c) 策略演化前后动作熵迁移")
    ax.legend(loc="upper left")

    fig.subplots_adjust(wspace=0.32)
    _save_fig(fig, "fig1_eda_complexity_risk")


# ---------------------------------------------------------------------------
# Figure 2: Training Convergence Curves Across All 7 Games (3x3 Clean Layout)
# ---------------------------------------------------------------------------
def gen_fig2_training_curves() -> None:
    fig, axes = plt.subplots(3, 3, figsize=(7.45, 5.85))
    rl_algos = ["Masked-DQN", "PPO-NaiveSP", "Masked-PPO", "NFSP"]
    bj_algos = ["Masked-DQN", "Masked-PPO", "PPO-Curriculum", "PPO-CountSizer"]
    legend_handles = {}

    # --- (a) Row 0, Col 0: Blackjack ROI (%) vs real steps (x10^4) ---
    ax = axes[0, 0]
    for algo in bj_algos:
        p = os.path.join("results", "logs", f"blackjack_{algo}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if len(df) == 0 or "roi_pct" not in df.columns:
            continue
        df = df.groupby("step", as_index=False).mean(numeric_only=True).sort_values("step")
        st = ALGO_STYLE[algo]
        x_step = df["step"].to_numpy() / 1e4
        line, = ax.plot(
            x_step, df["roi_pct"].to_numpy(),
            label=algo, color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markersize=3.1, linewidth=1.25,
        )
        legend_handles[algo] = line
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.65, alpha=0.85)
    ax.set_xlim(0, 73)
    ax.set_ylim(-30, 4)
    ax.set_title("(a) 21点：资金回报率收敛")
    ax.set_xlabel("训练步数 ($\\times 10^4$)")
    ax.set_ylabel("回报率 ROI (%)")

    # --- (b) Row 0, Col 1: Blackjack Basic Strategy Agreement (%) vs real steps ---
    ax = axes[0, 1]
    for algo in ("Masked-DQN", "Masked-PPO", "PPO-Curriculum"):
        p = os.path.join("results", "logs", f"blackjack_{algo}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if len(df) == 0 or "basic_strat_agree" not in df.columns:
            continue
        df = df.groupby("step", as_index=False).mean(numeric_only=True).sort_values("step")
        st = ALGO_STYLE[algo]
        x_step = df["step"].to_numpy() / 1e4
        line, = ax.plot(
            x_step, df["basic_strat_agree"].to_numpy(),
            label=algo, color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markersize=3.1, linewidth=1.25,
        )
        legend_handles[algo] = line
    ax.set_xlim(0, 73)
    ax.set_ylim(38, 90)
    ax.set_title("(b) 21点：基本策略一致率")
    ax.set_xlabel("训练步数 ($\\times 10^4$)")
    ax.set_ylabel("一致率 (%)")

    # --- (c) Row 0, Col 2: Deep-CFR across 5 games vs true CFR Iteration ---
    ax = axes[0, 2]
    cfr_games = [
        ("banker_niuniu", 12.0, MUTED_COLORS[0], "o"),
        ("hulhe", 8.0, MUTED_COLORS[1], "s"),
        ("show_hand", 12.0, MUTED_COLORS[2], "^"),
        ("zha_jin_hua", 12.0, MUTED_COLORS[3], "D"),
        ("liars_dice", 1.0, MUTED_COLORS[4], "P"),
    ]
    for g, scale, col, mk in cfr_games:
        p = os.path.join("results", "logs", f"{g}_Deep-CFR.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if len(df) == 0 or "iteration" not in df.columns:
            continue
        df = df.groupby("iteration", as_index=False).mean(numeric_only=True).sort_values("iteration")
        ax.plot(
            df["iteration"].to_numpy(),
            df["ev_vs_heur"].to_numpy() / scale,
            label=GAME_CN[g], color=col, linestyle="-", marker=mk,
            markersize=2.9, linewidth=1.15,
        )
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.65, alpha=0.85)
    ax.set_xlim(2, 37)
    ax.set_ylim(-1.18, 0.18)
    ax.set_title("(c) Deep-CFR 迭代收益演化")
    ax.set_xlabel("CFR 迭代轮次 (轮)")
    ax.set_ylabel("归一化收益 (EV/尺度)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.2, handlelength=1.2, columnspacing=0.6, borderpad=0.25)

    # --- Rows 1 & 2: 6 Competitive Games RL Convergence vs true steps (x10^4) ---
    comp_panels = [
        (1, 0, "hulhe", "(d) 单挑限注德扑", (0, 15), None),
        (1, 1, "show_hand", "(e) 港式梭哈 (28张)", (0, 15), (-0.4, 1.5)),
        (1, 2, "zha_jin_hua", "(f) 炸金花", (0, 15), None),
        (2, 0, "liars_dice", "(g) 大话骰 (10骰)", (0, 17), (-0.98, 0.52)),
        (2, 1, "in_between", "(h) 射龙门", (0, 15), None),
        (2, 2, "banker_niuniu", "(i) 明牌抢庄牛牛", (0, 15), None),
    ]
    for r_i, c_i, g, title_str, xlim_v, ylim_v in comp_panels:
        ax = axes[r_i, c_i]
        for algo in rl_algos:
            p = os.path.join("results", "logs", f"{g}_{algo}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            if len(df) == 0 or "ev_vs_heur" not in df.columns:
                continue
            df = df.groupby("step", as_index=False).mean(numeric_only=True).sort_values("step")
            st = ALGO_STYLE[algo]
            x_step = df["step"].to_numpy() / 1e4
            line, = ax.plot(
                x_step, df["ev_vs_heur"].to_numpy(),
                label=algo, color=st["color"], linestyle=st["ls"], marker=st["marker"],
                markersize=3.1, linewidth=1.25,
            )
            legend_handles[algo] = line
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.65, alpha=0.85)
        ax.set_xlim(*xlim_v)
        if ylim_v is not None:
            ax.set_ylim(*ylim_v)
        ax.set_title(title_str)
        ax.set_xlabel("训练步数 ($\\times 10^4$)")
        if c_i == 0:
            ax.set_ylabel("对启发式均场收益 (EV)")

    all_leg_keys = ["Masked-DQN", "PPO-NaiveSP", "Masked-PPO", "PPO-Curriculum", "PPO-CountSizer", "NFSP"]
    handles = [legend_handles[k] for k in all_leg_keys if k in legend_handles]
    labels = [k for k in all_leg_keys if k in legend_handles]
    leg = fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=len(labels), frameon=True, fancybox=False, edgecolor="#CCCCCC", fontsize=7.2,
    )
    leg.get_frame().set_linewidth(0.55)
    fig.subplots_adjust(top=0.90, wspace=0.38, hspace=0.56)
    _save_fig(fig, "fig2_training_curves")


# ---------------------------------------------------------------------------
# Figure 3: 6 Competitive Games Cross-Play Payoff Matrices
# ---------------------------------------------------------------------------
def gen_fig3_crossplay_matrices() -> None:
    comp_games = ["in_between", "banker_niuniu", "hulhe", "show_hand", "zha_jin_hua", "liars_dice"]
    fig, axes = plt.subplots(2, 3, figsize=(6.95, 4.55))
    axes_flat = axes.flatten()

    short_name = {
        "Random": "Rand",
        "Heuristic": "Heur",
        "Masked-DQN": "DQN",
        "PPO-NaiveSP": "PPO-N",
        "Masked-PPO": "PPO-P",
        "NFSP": "NFSP",
        "Deep-CFR": "DCFR",
    }

    for idx, g in enumerate(comp_games):
        ax = axes_flat[idx]
        data = _load_json(f"results/analysis/analysis_{g}.json")["crossplay"]
        names = data["names"]
        mat = np.array(data["payoff_matrix"], dtype=np.float64)
        vmax = max(0.1, float(np.percentile(np.abs(mat), 95)))
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

        snames = [short_name.get(n, n) for n in names]
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(snames, rotation=38, ha="right", fontsize=6.5)
        ax.set_yticklabels(snames, fontsize=6.5)
        ax.grid(False)

        top_ev = max(data["avg_ev"], key=data["avg_ev"].get)
        ax.set_title(f"{GAME_CN[g]} (最高EV: {short_name.get(top_ev, top_ev)})", fontsize=8.0)

        for i in range(len(names)):
            for j in range(len(names)):
                val = mat[i, j]
                txt_col = "white" if abs(val) > 0.55 * vmax else "#1A1A1A"
                fmt = f"{val:+.2f}" if abs(val) < 10 else f"{val:+.1f}"
                ax.text(j, i, fmt, ha="center", va="center", color=txt_col, fontsize=5.6)

    fig.subplots_adjust(wspace=0.34, hspace=0.44)
    _save_fig(fig, "fig3_crossplay_matrices")


# ---------------------------------------------------------------------------
# Figure 4: Approximate BR-PPO Exploitability & Elo Summary
# ---------------------------------------------------------------------------
def gen_fig4_exploitability_elo() -> None:
    comp_games = ["in_between", "banker_niuniu", "hulhe", "show_hand", "zha_jin_hua", "liars_dice"]
    expl_df = pd.read_csv("results/analysis/exploitability_summary.csv")
    elo_df = pd.read_csv("results/analysis/crossplay_elo_summary.csv")

    algos = ["Heuristic", "Masked-DQN", "PPO-NaiveSP", "Masked-PPO", "NFSP", "Deep-CFR"]
    x = np.arange(len(comp_games))
    w = 0.13

    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.55))

    # (a) Log-compressed normalized BR Exploitability ln(1 + EV / scale) so all 6 games are legible
    scales = {
        "in_between": 8.0, "banker_niuniu": 12.0, "hulhe": 8.0,
        "show_hand": 12.0, "zha_jin_hua": 12.0, "liars_dice": 1.0,
    }
    ax = axes[0]
    for a_i, algo in enumerate(algos):
        vals = []
        errs = []
        for g in comp_games:
            sub = expl_df[(expl_df.game == g) & (expl_df.agent == algo)]
            if len(sub) > 0:
                raw_n = float(sub["exploitability_ev"].values[0]) / scales[g]
                raw_e = float(sub["ci95"].values[0]) / scales[g]
                vals.append(float(np.log1p(max(0.0, raw_n))))
                # Delta-method error bar in log1p space: d/dx ln(1+x) = 1/(1+x)
                errs.append(raw_e / (1.0 + max(0.0, raw_n)))
            else:
                vals.append(np.nan)
                errs.append(0.0)
        offset = (a_i - (len(algos) - 1) / 2.0) * w
        valid_x = [xi + offset for xi, v in zip(x, vals) if not np.isnan(v)]
        valid_v = [v for v in vals if not np.isnan(v)]
        valid_e = [e for v, e in zip(vals, errs) if not np.isnan(v)]
        ax.bar(
            valid_x, valid_v, width=w, yerr=valid_e, capsize=1.4,
            color=ALGO_STYLE[algo]["color"], edgecolor="#1A1A1A",
            error_kw={"elinewidth": 0.55}, label=algo,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([GAME_CN[g] for g in comp_games], rotation=28, ha="right")
    ax.set_ylabel("对数归一化可利用度 $\\ln(1+\\epsilon/s)$")
    ax.set_title("(a) 最佳响应攻击可利用度 (越低越防剥削)")
    ax.set_ylim(0, 2.75)

    # (b) Elo Ratings across all 6 competitive games
    ax = axes[1]
    for a_i, algo in enumerate(algos):
        vals = []
        for g in comp_games:
            sub = elo_df[(elo_df.game == g) & (elo_df.agent == algo)]
            vals.append(float(sub["elo"].values[0]) if len(sub) > 0 else np.nan)
        offset = (a_i - (len(algos) - 1) / 2.0) * w
        valid_x = [xi + offset for xi, v in zip(x, vals) if not np.isnan(v)]
        valid_v = [v for v in vals if not np.isnan(v)]
        ax.bar(
            valid_x, valid_v, width=w,
            color=ALGO_STYLE[algo]["color"], edgecolor="#1A1A1A", label=algo,
        )
    ax.axhline(1500.0, color="#555555", linestyle="--", linewidth=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels([GAME_CN[g] for g in comp_games], rotation=28, ha="right")
    ax.set_ylabel("Bradley-Terry Elo 评分")
    ax.set_title("(b) 交叉对撞综合 Elo 评级")
    ax.set_ylim(1140, 1850)

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=6, frameon=True, fancybox=False, edgecolor="#CCCCCC",
    )
    leg.get_frame().set_linewidth(0.55)
    fig.subplots_adjust(wspace=0.28)
    _save_fig(fig, "fig4_exploitability_elo")


# ---------------------------------------------------------------------------
# Figure 5: Blackjack Explainability — Basic Strategy Heatmap & Card Counting
# ---------------------------------------------------------------------------
def gen_fig5_blackjack_explain() -> None:
    data = _load_json("results/analysis/analysis_blackjack.json")["blackjack"]
    metrics = data["metrics"]
    explain = data["explain"]

    fig, axes = plt.subplots(1, 3, figsize=(6.95, 2.45), gridspec_kw={"width_ratios": [1.15, 1.05, 0.95]})

    # (a) Best End-to-End PPO Hard Total Strategy Matrix (Hard 8..20 x Dealer 2..A)
    ax = axes[0]
    best_name = "PPO-Curriculum" if "PPO-Curriculum" in explain else ("Masked-PPO" if "Masked-PPO" in explain else "Masked-DQN")
    hard_mat = np.array(explain[best_name]["hard_best_action"], dtype=int)
    # 0=Hit, 1=Stand, 2=Double, 3=Split, 4=Surrender
    cmap_bj = mpl.colors.ListedColormap(["#4E79A7", "#59A14F", "#F28E2B", "#B07AA1", "#E15759"])
    ax.imshow(hard_mat, cmap=cmap_bj, vmin=0, vmax=4, aspect="auto")
    ax.set_xticks(range(10))
    ax.set_xticklabels(["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"], fontsize=6.8)
    ax.set_yticks(range(13))
    ax.set_yticklabels([str(t) for t in range(8, 21)], fontsize=6.6)
    ax.set_xlabel("庄家明牌")
    ax.set_ylabel("玩家硬牌点数")
    ax.set_title(f"(a) {best_name} 硬牌策略矩阵")
    ax.grid(False)
    code = {0: "H", 1: "S", 2: "D", 3: "P", 4: "R"}
    for r in range(13):
        for c in range(10):
            ax.text(c, r, code.get(int(hard_mat[r, c]), "H"), ha="center", va="center", color="white", fontsize=5.8)

    # (b) Emergent Card Counting: Hi-Lo True Count vs Mean Bet Multiplier
    ax = axes[1]
    for name in ("Heuristic", "BasicStrat+HiLo", "Masked-PPO", "PPO-CountSizer"):
        if name not in explain:
            continue
        st = ALGO_STYLE[name]
        lbl = name.replace("BasicStrat+HiLo", "HiLo-Oracle").replace("PPO-CountSizer", "PPO-Count")
        ax.plot(
            explain[name]["tc_bins"], explain[name]["tc_mean_bet"],
            label=lbl, color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markersize=3.2, linewidth=1.25,
        )
    ax.set_xlabel("牌靴 Hi-Lo 真数 (True Count)")
    ax.set_ylabel("平均下注倍数 (×底注)")
    ax.set_title("(b) 牌靴真数与算牌注码涌现")
    ax.legend(loc="upper left", fontsize=6.3)

    # (c) EV / 100 Hands comparison (exclude extreme -143 DQN outlier or annotate cleanly)
    ax = axes[2]
    names_bj = [n for n in ("Heuristic", "Masked-PPO", "PPO-Curriculum", "BasicStrat+HiLo", "PPO-CountSizer") if n in metrics]
    evs = [metrics[n]["ev_per_100"] for n in names_bj]
    cis = [metrics[n]["ci95_per_100"] for n in names_bj]
    cols = [ALGO_STYLE[n]["color"] for n in names_bj]
    y_pos = np.arange(len(names_bj))
    ax.barh(y_pos, evs, xerr=cis, capsize=2.0, color=cols, edgecolor="#1A1A1A", error_kw={"elinewidth": 0.7})
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n.replace("BasicStrat+HiLo", "HiLo-Oracle").replace("PPO-CountSizer", "PPO-Count").replace("PPO-Curriculum", "PPO-Curr") for n in names_bj], fontsize=6.6)
    ax.set_xlabel("每百手期望收益 (EV/100)")
    ax.set_title("(c) 21点长期收益对比 (95% CI)")

    fig.subplots_adjust(wspace=0.52)
    _save_fig(fig, "fig5_blackjack_explain")


# ---------------------------------------------------------------------------
# Figure 6: In-Between Kelly Bet Curve & Banker Niu Niu Multiplier Heatmap
# ---------------------------------------------------------------------------
def gen_fig6_inbetween_niuniu() -> None:
    ib_data = _load_json("results/analysis/analysis_in_between.json")["explainability"]
    nn_data = _load_json("results/analysis/analysis_banker_niuniu.json")["explainability"]

    fig, axes = plt.subplots(1, 3, figsize=(6.95, 2.35))

    # (a) In-Between Exact EV per unit vs Mean Bet Fraction
    ax = axes[0]
    for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP"):
        if name not in ib_data:
            continue
        st = ALGO_STYLE[name]
        ax.plot(
            ib_data[name]["ev_bin_centers"], ib_data[name]["ev_mean_bet_frac"],
            label=name, color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markersize=3.0, linewidth=1.2,
        )
    ax.axvline(0.0, color="#C44E52", linestyle="--", linewidth=0.75)
    ax.set_xlabel("理论单位期望收益 (EV/Unit)")
    ax.set_ylabel("平均下注底池比例")
    ax.set_title("(a) 射龙门凯利控仓涌现曲线")
    ax.legend(loc="upper left", fontsize=6.4)

    # (b) In-Between Gap vs Action Distribution (best RL: Masked-PPO or NFSP)
    ax = axes[1]
    pick_ib = "Masked-PPO" if "Masked-PPO" in ib_data else "NFSP"
    gc = np.array(ib_data[pick_ib]["gap_action_counts"], dtype=np.float64)
    gc_prob = gc / np.maximum(1.0, gc.sum(axis=1, keepdims=True))
    gaps = np.arange(12)
    bottom = np.zeros(12)
    act_lbls = ["过 (Pass)", "1/4 池", "半池", "全池"]
    act_cols = ["#9AA5B1", "#7E68AF", "#1B9E8E", "#2C4B7C"]
    for k in range(4):
        ax.bar(gaps, gc_prob[:, k], bottom=bottom, width=0.75, color=act_cols[k], edgecolor="#1A1A1A", linewidth=0.4, label=act_lbls[k])
        bottom += gc_prob[:, k]
    ax.set_xticks(gaps)
    ax.set_xlabel("门柱跨度 (中间点数个数)")
    ax.set_ylabel("动作选择比例")
    ax.set_title(f"(b) 射龙门跨度动作分布 ({pick_ib})")
    ax.legend(loc="center left", fontsize=6.2)

    # (c) Banker Niu Niu: 4-card Expected Mult vs Stage-1 Banker Bid Heatmap
    ax = axes[2]
    pick_nn = "Deep-CFR" if "Deep-CFR" in nn_data else "Masked-PPO"
    s1 = np.array(nn_data[pick_nn]["stage1_bid_counts"], dtype=np.float64)
    s1_prob = s1 / np.maximum(1.0, s1.sum(axis=1, keepdims=True))
    im = ax.imshow(s1_prob, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["不抢", "1×", "2×", "3×", "4×"], fontsize=7.0)
    ax.set_yticks(range(6))
    ax.set_yticklabels(["<1.15", "1.15-1.35", "1.35-1.55", "1.55-1.75", "1.75-2.0", "≥2.0"], fontsize=6.4)
    ax.set_xlabel("阶段一抢庄倍率")
    ax.set_ylabel("4张牌条件期望倍率")
    ax.set_title(f"(c) 抢庄牛牛倍率均衡 ({pick_nn})")
    ax.grid(False)
    for r in range(6):
        for c in range(5):
            v = s1_prob[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else "#1A1A1A", fontsize=5.8)

    fig.subplots_adjust(wspace=0.56)
    _save_fig(fig, "fig6_inbetween_niuniu_explain")


# ---------------------------------------------------------------------------
# Figure 7: Zha Jin Hua Information Purchase & Liar's Dice Deception / Zhai
# ---------------------------------------------------------------------------
def gen_fig7_zjh_liarsdice() -> None:
    zjh = _load_json("results/analysis/analysis_zha_jin_hua.json")["explainability"]
    ld = _load_json("results/analysis/analysis_liars_dice.json")["explainability"]

    fig, axes = plt.subplots(2, 2, figsize=(6.95, 4.30))

    # (a) Zha Jin Hua: Round 1 Blind Play Rate & Mean Look Round across algorithms
    ax = axes[0, 0]
    z_algos = [a for a in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR") if a in zjh]
    blind_r1 = [100.0 * zjh[a]["round1_blind_play_rate"] for a in z_algos]
    cols = [ALGO_STYLE[a]["color"] for a in z_algos]
    ax.bar(range(len(z_algos)), blind_r1, width=0.58, color=cols, edgecolor="#1A1A1A")
    for i, v in enumerate(blind_r1):
        ax.text(i, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(range(len(z_algos)))
    ax.set_xticklabels(z_algos, rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("首轮选择闷牌操作比例 (%)")
    ax.set_title("(a) 炸金花主动推迟看牌(闷牌杠杆)涌现")

    # (b) Zha Jin Hua: Seen Action Distribution by Hand Percentile (top EV winner: Masked-PPO)
    ax = axes[0, 1]
    pick_z = "Masked-PPO" if "Masked-PPO" in zjh else "NFSP"
    sp = np.array(zjh[pick_z]["seen_by_pct"], dtype=np.float64)
    sp_prob = sp / np.maximum(1.0, sp.sum(axis=1, keepdims=True))
    bins_lbl = ["弱散牌", "强散牌", "对子", "顺/金花", "同花顺/豹"]
    x = np.arange(5)
    bottom = np.zeros(5)
    a_lbls = ["看牌跟注", "看牌加注", "主动比牌", "弃牌"]
    a_cols = ["#2C4B7C", "#C44E52", "#D9822B", "#9AA5B1"]
    for k in range(4):
        ax.bar(x, sp_prob[:, k], bottom=bottom, width=0.62, color=a_cols[k], edgecolor="#1A1A1A", linewidth=0.45, label=a_lbls[k])
        bottom += sp_prob[:, k]
    ax.set_xticks(x)
    ax.set_xticklabels(bins_lbl, fontsize=6.8)
    ax.set_ylim(0.0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("看牌后动作占比")
    ax.set_title(f"(b) 炸金花手牌分位数动作谱 ({pick_z})")
    ax.legend(loc="upper center", ncol=4, fontsize=5.9, columnspacing=0.6, handlelength=1.1)

    # (c) Liar's Dice: Own Support vs Bluff Margin Heatmap (top Elo winner: Masked-PPO)
    ax = axes[1, 0]
    pick_ld = "Masked-PPO" if "Masked-PPO" in ld else "Deep-CFR"
    bh = np.array(ld[pick_ld]["bluff_heatmap"], dtype=np.float64)
    bh_prob = bh / np.maximum(1.0, bh.sum(axis=1, keepdims=True))
    ax.imshow(bh_prob, cmap="YlOrRd", vmin=0.0, vmax=0.75, aspect="auto")
    ax.set_xticks(range(7))
    ax.set_xticklabels(["0", "+1", "+2", "+3", "+4", "+5", "≥+6"], fontsize=7.0)
    ax.set_yticks(range(6))
    ax.set_yticklabels([f"{k}颗" for k in range(6)], fontsize=7.0)
    ax.set_xlabel("虚报增量 (叫点个数 − 己方支撑数)")
    ax.set_ylabel("己方真实匹配骰数")
    ax.set_title(f"(c) 大话骰诈唬幅度联合分布 ({pick_ld})")
    ax.grid(False)
    for r in range(6):
        for c in range(7):
            v = bh_prob[r, c]
            if v >= 0.01:
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.42 else "#1A1A1A", fontsize=5.6)

    # (d) Liar's Dice: Tactical Zhai Trigger Rate vs Own Wild-1 Count
    ax = axes[1, 1]
    for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"):
        if name not in ld:
            continue
        zb = np.array(ld[name]["zhai_by_ones"], dtype=np.float64)
        rates = 100.0 * zb[:, 1] / np.maximum(1.0, zb[:, 0])
        st = ALGO_STYLE[name]
        ax.plot(
            range(5), rates, label=name,
            color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markersize=3.2, linewidth=1.2,
        )
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0个1", "1个1", "2个1", "3个1", "≥4个1"])
    ax.set_ylim(-3.0, 74.0)
    ax.set_xlabel("己方持有万能赖子(1点)数量")
    ax.set_ylabel("主动叫“斋”频率 (%)")
    ax.set_title("(d) 大话骰“叫斋”反制赖子战术规律")
    ax.legend(loc="upper right", ncol=2, fontsize=6.0, columnspacing=0.6)

    fig.subplots_adjust(wspace=0.30, hspace=0.42)
    _save_fig(fig, "fig7_zjh_liarsdice_explain")


# ---------------------------------------------------------------------------
# Figure 8: HULHE & 28-Card HK Show Hand Multi-Street Strategy Profiles
# ---------------------------------------------------------------------------
def gen_fig8_poker_showhand() -> None:
    hulhe = _load_json("results/analysis/analysis_hulhe.json")["explainability"]
    sh = _load_json("results/analysis/analysis_show_hand.json")["explainability"]

    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.45))

    # (a) HULHE: Raise/Aggression frequency across Street x Equity Quartile
    ax = axes[0]
    pick_h = "Deep-CFR" if "Deep-CFR" in hulhe else "NFSP"
    g_h = np.array(hulhe[pick_h]["street_strength_actions"], dtype=np.float64)  # 4 x 4 x 3
    tot_h = g_h.sum(axis=-1)
    raise_rate_h = np.where(tot_h > 0, 100.0 * g_h[:, :, 2] / np.maximum(1.0, tot_h), np.nan)
    cmap_b = plt.cm.Blues.copy()
    cmap_b.set_bad(color="#F2F2F2")
    ax.imshow(raise_rate_h, cmap=cmap_b, vmin=0.0, vmax=95.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1 (弱)", "Q2 (中弱)", "Q3 (中强)", "Q4 (强)"], fontsize=7.0)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["翻牌前", "翻牌", "转牌", "河牌"], fontsize=7.0)
    ax.set_xlabel("手牌胜率分位区间")
    ax.set_ylabel("德扑下注轮次")
    ax.set_title(f"(a) 限注德扑加注频率 (%) [{pick_h}]")
    ax.grid(False)
    for r in range(4):
        for c in range(4):
            if tot_h[r, c] == 0:
                ax.text(c, r, "—", ha="center", va="center", color="#888888", fontsize=7.2)
            else:
                v = raise_rate_h[r, c]
                ax.text(c, r, f"{v:.1f}%", ha="center", va="center", color="white" if v > 52 else "#1A1A1A", fontsize=6.8)

    # (b) HK Show Hand: Aggression (Raise + Show Hand) across 4 Streets x Strength Quartile
    ax = axes[1]
    pick_s = "NFSP" if "NFSP" in sh else "Masked-PPO"
    g_s = np.array(sh[pick_s]["street_strength_actions"], dtype=np.float64)  # 4 x 4 x 4
    tot_s = g_s.sum(axis=-1)
    agg_rate_s = np.where(tot_s > 0, 100.0 * (g_s[:, :, 2] + g_s[:, :, 3]) / np.maximum(1.0, tot_s), np.nan)
    sh_rate_s = np.where(tot_s > 0, 100.0 * g_s[:, :, 3] / np.maximum(1.0, tot_s), np.nan)
    cmap_g = plt.cm.PuBuGn.copy()
    cmap_g.set_bad(color="#F2F2F2")
    ax.imshow(agg_rate_s, cmap=cmap_g, vmin=0.0, vmax=95.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1 (弱)", "Q2 (中弱)", "Q3 (中强)", "Q4 (强)"], fontsize=7.0)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["第2张", "第3张", "第4张", "第5张"], fontsize=7.0)
    ax.set_xlabel("明暗牌综合强度分位")
    ax.set_ylabel("梭哈发牌轮次")
    ax.set_title(f"(b) 港式梭哈激进加注/梭哈率 [{pick_s}]")
    ax.grid(False)
    for r in range(4):
        for c in range(4):
            if tot_s[r, c] == 0:
                ax.text(c, r, "—", ha="center", va="center", color="#888888", fontsize=7.2)
            else:
                v = agg_rate_s[r, c]
                shv = sh_rate_s[r, c]
                lbl = f"{v:.0f}%\n(梭{shv:.0f}%)" if r >= 2 else f"{v:.1f}%"
                ax.text(c, r, lbl, ha="center", va="center", color="white" if v > 52 else "#1A1A1A", fontsize=6.0)

    fig.subplots_adjust(wspace=0.30)
    _save_fig(fig, "fig8_poker_showhand_explain")


def main() -> None:
    gen_fig1_eda()
    gen_fig2_training_curves()
    gen_fig3_crossplay_matrices()
    gen_fig4_exploitability_elo()
    gen_fig5_blackjack_explain()
    gen_fig6_inbetween_niuniu()
    gen_fig7_zjh_liarsdice()
    gen_fig8_poker_showhand()
    print("\nAll 8 publication-grade vector figures generated successfully!")


if __name__ == "__main__":
    main()

"""Data Layer: Interactive trajectory dataset collection and Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from ..envs import ALL_GAMES, make_env
from ..agents import RandomAgent, make_heuristic_agent, BlackjackHeuristicAgent


def _distribution_stats(values: np.ndarray) -> Dict[str, float]:
    """Compute mean, std, skewness, excess kurtosis, VaR 5%, CVaR 5%, min, max."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {}
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std > 1e-12:
        z = (arr - mean) / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3.0)
    else:
        skew = 0.0
        kurt = 0.0
    var5 = float(np.percentile(arr, 5))
    tail = arr[arr <= var5]
    cvar5 = float(np.mean(tail)) if len(tail) > 0 else var5
    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "var_5pct": var5,
        "cvar_5pct": cvar5,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def _shannon_entropy_bits(counts: np.ndarray) -> float:
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log2(p)))


def collect_game_trajectories(
    game_name: str,
    policy_label: str,
    agent_p0: Any,
    agent_p1: Any,
    n_episodes: int,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run `n_episodes` of `game_name` and return episode DataFrame + rich transition EDA metrics."""
    env = make_env(game_name, seed=seed)
    rows: List[Dict[str, Any]] = []
    action_counts = np.zeros(env.action_dim, dtype=np.int64)
    legal_counts_list: List[int] = []
    step_rewards_all: List[float] = []
    hand_pnls_all: List[float] = []
    outcomes: Dict[str, int] = {}

    # Game-specific EDA trackers
    bj_true_counts: List[float] = []
    ib_hit_post_2x = 0
    ib_hit_post_3x = 0
    ib_total_bets = 0
    nn_hand_mults: Dict[int, int] = {1: 0, 2: 0, 3: 0, 5: 0}
    ld_zhai_games = 0
    zjh_look_events = 0
    zjh_compare_events = 0
    sh_hand_cats = np.zeros(9, dtype=np.int64)

    for ep in range(n_episodes):
        st = env.reset(seed=seed + ep)
        ep_steps = 0
        ep_legal_sum = 0
        ep_zhai = False
        last_outcome = "completed"

        while not env.done:
            p = env.current_player
            mask = st["action_mask"]
            n_legal = int(np.sum(mask))
            legal_counts_list.append(n_legal)
            ep_legal_sum += n_legal

            if env.num_players == 1:
                a = agent_p0.act(st)
            else:
                a = agent_p0.act(st) if p == 0 else agent_p1.act(st)

            action_counts[a] += 1
            st, rew, done, info = env.step(a)
            ep_steps += 1
            step_rewards_all.append(float(rew[0]))

            # Collect game-specific domain statistics
            if game_name == "blackjack":
                if info.get("phase_before") == "bet":
                    bj_true_counts.append(float(info.get("true_count_before", 0.0)))
                if info.get("hand_settled"):
                    hand_pnls_all.append(float(info.get("hand_pnl", 0.0)))
                    out = info.get("outcome", "settled")
                    outcomes[out] = outcomes.get(out, 0) + 1
            elif game_name == "in_between":
                out = info.get("outcome", "pass")
                outcomes[out] = outcomes.get(out, 0) + 1
                if out != "pass":
                    ib_total_bets += 1
                    hand_pnls_all.append(float(info.get("raw_hand_pnl", 0.0)))
                if out == "hit_post_2x":
                    ib_hit_post_2x += 1
                elif out == "pair_hit_post_3x":
                    ib_hit_post_3x += 1
            elif game_name == "banker_niuniu" and done:
                hm = int(info.get("hand_mult", 1))
                nn_hand_mults[hm] = nn_hand_mults.get(hm, 0) + 1
                last_outcome = f"mult_{hm}x"
            elif game_name == "liars_dice":
                if info.get("is_zhai"):
                    ep_zhai = True
                if done:
                    last_outcome = "challenge_success" if info.get("challenge_success") else "challenge_fail"
            elif game_name == "zha_jin_hua":
                if info.get("event") == "look":
                    zjh_look_events += 1
                if done:
                    last_outcome = str(info.get("outcome", "done"))
                    if "compare" in last_outcome:
                        zjh_compare_events += 1
            elif game_name == "show_hand" and done:
                last_outcome = str(info.get("outcome", "done"))
                if "hand_cats" in info:
                    sh_hand_cats[info["hand_cats"][0]] += 1
                    sh_hand_cats[info["hand_cats"][1]] += 1
            elif game_name == "hulhe" and done:
                last_outcome = str(info.get("outcome", "done"))

        if game_name == "liars_dice" and ep_zhai:
            ld_zhai_games += 1
        if game_name not in ("blackjack", "in_between"):
            outcomes[last_outcome] = outcomes.get(last_outcome, 0) + 1

        payoffs = env.get_payoffs()
        row = {
            "episode": ep,
            "steps": ep_steps,
            "mean_legal_actions": ep_legal_sum / max(1, ep_steps),
            "payoff_p0": float(payoffs[0]),
            "payoff_p1": float(payoffs[1]) if env.num_players == 2 else 0.0,
            "outcome": last_outcome,
        }
        if game_name == "blackjack":
            row["hands_played"] = env.hands_played
        rows.append(row)

    df = pd.DataFrame(rows)
    payoff_series = np.array(hand_pnls_all, dtype=np.float64) if hand_pnls_all else df["payoff_p0"].to_numpy()
    p_stats = _distribution_stats(payoff_series)
    ep_payoff_stats = _distribution_stats(df["payoff_p0"].to_numpy())

    summary: Dict[str, Any] = {
        "game": game_name,
        "display_name": env.display_name,
        "paradigm": env.paradigm,
        "policy": policy_label,
        "n_episodes": n_episodes,
        "total_transitions": int(np.sum(action_counts)),
        "obs_dim": env.obs_dim,
        "action_dim": env.action_dim,
        "avg_episode_steps": float(df["steps"].mean()),
        "std_episode_steps": float(df["steps"].std()),
        "avg_legal_actions": float(np.mean(legal_counts_list)),
        "action_entropy_bits": _shannon_entropy_bits(action_counts),
        "max_entropy_bits": float(np.log2(env.action_dim)),
        "norm_action_entropy": _shannon_entropy_bits(action_counts) / max(1e-6, float(np.log2(env.action_dim))),
        "hand_payoff_stats": p_stats,
        "episode_payoff_stats": ep_payoff_stats,
        "action_distribution": (action_counts / max(1, int(np.sum(action_counts)))).tolist(),
        "outcomes": outcomes,
    }

    # Add domain-specific insights
    extra: Dict[str, Any] = {}
    if game_name == "blackjack" and bj_true_counts:
        tc_arr = np.array(bj_true_counts)
        extra = {
            "total_hands": int(df["hands_played"].sum()),
            "hands_per_shoe": float(df["hands_played"].mean()),
            "tc_mean": float(np.mean(tc_arr)),
            "tc_std": float(np.std(tc_arr)),
            "tc_ge_2_rate": float(np.mean(tc_arr >= 2.0)),
            "tc_ge_4_rate": float(np.mean(tc_arr >= 4.0)),
            "ev_per_hand": float(np.mean(hand_pnls_all)),
        }
    elif game_name == "in_between":
        extra = {
            "total_bets": ib_total_bets,
            "hit_post_2x_rate": ib_hit_post_2x / max(1, ib_total_bets),
            "hit_post_3x_rate": ib_hit_post_3x / max(1, ib_total_bets),
        }
    elif game_name == "banker_niuniu":
        extra = {"winner_hand_mult_counts": nn_hand_mults}
    elif game_name == "liars_dice":
        extra = {"zhai_triggered_rate": ld_zhai_games / max(1, n_episodes)}
    elif game_name == "zha_jin_hua":
        extra = {
            "look_per_game": zjh_look_events / max(1, n_episodes),
            "compare_end_rate": zjh_compare_events / max(1, n_episodes),
        }
    elif game_name == "show_hand":
        tot_sd = int(np.sum(sh_hand_cats))
        extra = {
            "showdown_hand_cats": sh_hand_cats.tolist(),
            "flush_vs_fullhouse_ratio": float(sh_hand_cats[6]) / max(1.0, float(sh_hand_cats[5])) if tot_sd > 0 else 0.0,
        }
    summary["domain_extra"] = extra
    return df, summary


def run_full_eda(output_dir: str = "results/eda", seed: int = 2026) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Collect trajectory datasets and run comprehensive EDA across all 7 games."""
    os.makedirs(output_dir, exist_ok=True)
    datasets_dir = os.path.join(output_dir, "datasets")
    os.makedirs(datasets_dir, exist_ok=True)

    # Episode budgets calibrated so every game collects ~10,000+ hands / rich statistics fast
    ep_budgets = {
        "blackjack": 400,      # ~18,000 hands (45 hands/shoe)
        "in_between": 1200,    # ~20,000 rounds (17 rounds/deck)
        "banker_niuniu": 10000,
        "hulhe": 6000,
        "show_hand": 6000,
        "zha_jin_hua": 8000,
        "liars_dice": 8000,
    }

    all_summaries: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []

    for g in ALL_GAMES:
        n_ep = ep_budgets[g]
        all_summaries[g] = {}
        policies = [
            ("Random", RandomAgent(seed=seed + 1), RandomAgent(seed=seed + 2)),
            ("Heuristic", make_heuristic_agent(g, seed=seed + 3), make_heuristic_agent(g, seed=seed + 4)),
        ]
        if g == "blackjack":
            policies.append(
                ("BasicStrat+HiLo", BlackjackHeuristicAgent(use_hilo_spread=True), RandomAgent(seed=seed + 5))
            )

        for label, a0, a1 in policies:
            df, summ = collect_game_trajectories(g, label, a0, a1, n_episodes=n_ep, seed=seed)
            csv_path = os.path.join(datasets_dir, f"{g}_{label.replace('+', '_')}.csv")
            df.to_csv(csv_path, index=False)
            all_summaries[g][label] = summ

            ps = summ["hand_payoff_stats"]
            table_rows.append({
                "game": g,
                "display_name": summ["display_name"],
                "paradigm": summ["paradigm"],
                "policy": label,
                "episodes": n_ep,
                "transitions": summ["total_transitions"],
                "obs_dim": summ["obs_dim"],
                "action_dim": summ["action_dim"],
                "avg_steps": round(summ["avg_episode_steps"], 2),
                "avg_legal_actions": round(summ["avg_legal_actions"], 2),
                "entropy_bits": round(summ["action_entropy_bits"], 3),
                "norm_entropy": round(summ["norm_action_entropy"], 3),
                "payoff_mean": round(ps["mean"], 4),
                "payoff_std": round(ps["std"], 4),
                "skewness": round(ps["skewness"], 3),
                "excess_kurtosis": round(ps["excess_kurtosis"], 3),
                "var_5pct": round(ps["var_5pct"], 3),
                "cvar_5pct": round(ps["cvar_5pct"], 3),
                "min_payoff": round(ps["min"], 2),
                "max_payoff": round(ps["max"], 2),
            })
            print(
                f"[EDA] {g:14s} | {label:15s} | trans={summ['total_transitions']:7d} "
                f"| steps={summ['avg_episode_steps']:5.2f} | legal={summ['avg_legal_actions']:5.2f} "
                f"| H={summ['action_entropy_bits']:4.2f}b | mean={ps['mean']:+7.4f} "
                f"| std={ps['std']:6.3f} | kurt={ps['excess_kurtosis']:6.2f} | CVaR5={ps['cvar_5pct']:+7.2f}"
            )

    summary_df = pd.DataFrame(table_rows)
    summary_df.to_csv(os.path.join(output_dir, "eda_summary.csv"), index=False)
    with open(os.path.join(output_dir, "eda_details.json"), "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    return summary_df, all_summaries

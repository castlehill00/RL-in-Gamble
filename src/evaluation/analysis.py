"""Analysis Layer: Cross-play matrices, Elo ratings, BR-PPO Exploitability, and Behavioral Explainability."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from ..envs import ALL_GAMES, make_env
from ..envs.liars_dice import CHALLENGE_ACTION, decode_bid
from ..agents import (
    BaseAgent,
    BlackjackHeuristicAgent,
    DeepCFRAgent,
    MaskedDQNAgent,
    MaskedPPOAgent,
    NFSPAgent,
    RandomAgent,
    make_heuristic_agent,
)
from .evaluator import compute_elo_from_winrate, evaluate_blackjack, evaluate_head_to_head


def load_trained_agents(game_name: str, device: str = "cpu", seed: int = 777) -> Dict[str, BaseAgent]:
    """Load baselines and all available trained checkpoints for `game_name`."""
    env = make_env(game_name, seed=seed)
    agents: Dict[str, BaseAgent] = {
        "Random": RandomAgent(seed=seed + 1),
        "Heuristic": make_heuristic_agent(game_name, seed=seed + 2),
    }
    if game_name == "blackjack":
        agents["BasicStrat+HiLo"] = BlackjackHeuristicAgent(use_hilo_spread=True)
        cs_path = os.path.join("results", "models", "blackjack", "PPO-CountSizer.pt")
        if os.path.exists(cs_path):
            from scripts.train_bj_betsizer import HybridCountSizerAgent
            ppo_cs = MaskedPPOAgent(env.obs_dim, env.action_dim, hidden=128, reward_scale=env.reward_scale, device=device, seed=seed + 16, name="PPO-CountSizer")
            ppo_cs.load(cs_path)
            agents["PPO-CountSizer"] = HybridCountSizerAgent(ppo_cs)

    model_dir = os.path.join("results", "models", game_name)
    candidates = [
        ("Masked-DQN", lambda: MaskedDQNAgent(env.obs_dim, env.action_dim, reward_scale=env.reward_scale, device=device, seed=seed + 10)),
        ("PPO-NaiveSP", lambda: MaskedPPOAgent(env.obs_dim, env.action_dim, reward_scale=env.reward_scale, device=device, seed=seed + 11, name="PPO-NaiveSP")),
        ("Masked-PPO", lambda: MaskedPPOAgent(env.obs_dim, env.action_dim, reward_scale=env.reward_scale, device=device, seed=seed + 12, name="Masked-PPO")),
        ("PPO-Curriculum", lambda: MaskedPPOAgent(env.obs_dim, env.action_dim, hidden=256, reward_scale=env.reward_scale, device=device, seed=seed + 15, name="PPO-Curriculum")),
        ("NFSP", lambda: NFSPAgent(env.obs_dim, env.action_dim, reward_scale=env.reward_scale, device=device, seed=seed + 13)),
        ("Deep-CFR", lambda: DeepCFRAgent(env.obs_dim, env.action_dim, reward_scale=env.reward_scale, device=device, seed=seed + 14)),
    ]
    for name, factory in candidates:
        path = os.path.join(model_dir, f"{name}.pt")
        if os.path.exists(path):
            ag = factory()
            ag.load(path)
            agents[name] = ag
    return agents


def run_blackjack_full_analysis(agents: Dict[str, BaseAgent], n_shoes: int = 1200, seed: int = 80000) -> Dict[str, Any]:
    """Comprehensive Blackjack benchmark + Basic Strategy heatmap + Hi-Lo True Count bet ramp."""
    metrics: Dict[str, Dict[str, float]] = {}
    for name, ag in agents.items():
        det = name not in ("Random",)
        m = evaluate_blackjack(ag, n_shoes=n_shoes, seed=seed, deterministic=det)
        metrics[name] = m
        print(
            f"[BJ Final] {name:16s} | EV/100={m['ev_per_100']:+6.2f}±{m['ci95_per_100']:.2f} "
            f"| ROI={m['roi_pct']:+5.2f}% | AvgBet={m['avg_bet']:.2f} | BS_Agree={m['basic_strat_agree']:5.1f}% "
            f"| Sharpe={m['sharpe_shoe']:+.3f} | MaxDD={m['max_drawdown']:.1f}"
        )

    # Extract policy heatmaps & True Count bet sizing curve for Masked-PPO & Masked-DQN
    explain: Dict[str, Any] = {}
    env = make_env("blackjack", seed=seed + 999)
    for name in ("PPO-CountSizer", "PPO-Curriculum", "Masked-PPO", "Masked-DQN", "Heuristic", "BasicStrat+HiLo"):
        if name not in agents:
            continue
        ag = agents[name]
        # True count binning: -4, -3, -2, -1, 0, +1, +2, +3, +4, +5+
        tc_bets: Dict[int, List[float]] = {b: [] for b in range(-4, 7)}
        # Hard 8..20 x Dealer 2..A (10 cols: 2..9, T, A) -> action counts [Hit, Stand, Double, Split, Surrender]
        hard_counts = np.zeros((13, 10, 5), dtype=np.int64)
        soft_counts = np.zeros((8, 10, 5), dtype=np.int64)   # Soft 13..20
        pair_counts = np.zeros((10, 10, 5), dtype=np.int64)  # Pair 2..9, T, A

        for i in range(600):
            st = env.reset(seed=seed + 5000 + i)
            while not env.done:
                obs = st["obs"]
                mask = st["action_mask"]
                a = ag.act(st, deterministic=True)
                if obs[0] > 0.5:  # Bet phase
                    tc = st["info"]["true_count"]
                    b = int(np.clip(np.floor(tc), -4, 6))
                    bet_val = [1.0, 2.0, 4.0, 8.0, 12.0][a]
                    tc_bets[b].append(bet_val)
                else:
                    total = int(round(obs[2] * 21.0))
                    is_soft = obs[3] > 0.5
                    can_split = bool(mask[8])
                    pair_val = int(round(obs[10] * 11.0))
                    d_rg = int(np.argmax(obs[12:22]))  # 0=A, 1=2..8=9, 9=T
                    d_col = 9 if d_rg == 0 else (d_rg - 1)  # 0=2..7=9, 8=T, 9=A
                    act_idx = a - 5  # 0=Hit,1=Stand,2=Double,3=Split,4=Surrender
                    if can_split and 0 <= act_idx < 5:
                        p_row = 9 if pair_val == 11 else (pair_val - 2)
                        if 0 <= p_row < 10:
                            pair_counts[p_row, d_col, act_idx] += 1
                    elif is_soft and 13 <= total <= 20 and 0 <= act_idx < 5:
                        soft_counts[total - 13, d_col, act_idx] += 1
                    elif (not is_soft) and 8 <= total <= 20 and 0 <= act_idx < 5:
                        hard_counts[total - 8, d_col, act_idx] += 1
                st, _, _, _ = env.step(a)

        explain[name] = {
            "tc_bins": list(range(-4, 7)),
            "tc_mean_bet": [float(np.mean(tc_bets[b])) if tc_bets[b] else 1.0 for b in range(-4, 7)],
            "tc_counts": [len(tc_bets[b]) for b in range(-4, 7)],
            "hard_best_action": np.argmax(hard_counts, axis=-1).tolist(),
            "hard_obs_counts": hard_counts.sum(axis=-1).tolist(),
            "soft_best_action": np.argmax(soft_counts, axis=-1).tolist(),
            "pair_best_action": np.argmax(pair_counts, axis=-1).tolist(),
        }

    return {"metrics": metrics, "explain": explain}


def run_crossplay_matrix(
    game_name: str,
    agents: Dict[str, BaseAgent],
    n_episodes: int = 2000,
    seed: int = 80000,
) -> Dict[str, Any]:
    """Evaluate all pairs of agents in duplicate-seat head-to-head matches + Elo ratings."""
    names = list(agents.keys())
    m = len(names)
    pay_mat = np.zeros((m, m), dtype=np.float64)
    ci_mat = np.zeros((m, m), dtype=np.float64)
    wr_mat = np.full((m, m), 0.5, dtype=np.float64)

    for i in range(m):
        for j in range(i + 1, m):
            det_i = names[i] in ("Heuristic", "Masked-DQN")
            det_j = names[j] in ("Heuristic", "Masked-DQN")
            res = evaluate_head_to_head(
                game_name,
                agents[names[i]],
                agents[names[j]],
                n_episodes=n_episodes,
                seed=seed + i * 100 + j,
                deterministic_a=det_i,
                deterministic_b=det_j,
            )
            pay_mat[i, j] = res["mean_ev"]
            pay_mat[j, i] = -res["mean_ev"]
            ci_mat[i, j] = res["ci95"]
            ci_mat[j, i] = res["ci95"]
            wr_mat[i, j] = res["win_rate"] / 100.0
            wr_mat[j, i] = 1.0 - wr_mat[i, j]

    elos = compute_elo_from_winrate(wr_mat, names)
    avg_payoffs = {names[i]: float(np.sum(pay_mat[i]) / max(1, m - 1)) for i in range(m)}

    print(f"\n[Cross-Play] {game_name} ({n_episodes} duplicate hands/pair):")
    for n in sorted(names, key=lambda x: -elos[x]):
        print(f"  {n:14s} | Elo={elos[n]:6.1f} | AvgEV={avg_payoffs[n]:+7.3f}")

    return {
        "names": names,
        "payoff_matrix": pay_mat.tolist(),
        "ci95_matrix": ci_mat.tolist(),
        "winrate_matrix": (wr_mat * 100.0).tolist(),
        "elo": elos,
        "avg_ev": avg_payoffs,
    }


def run_br_exploitability(
    game_name: str,
    agents: Dict[str, BaseAgent],
    br_steps: int = 50000,
    eval_eps: int = 1600,
    device: str = "cpu",
    seed: int = 90000,
) -> Dict[str, Dict[str, float]]:
    """Measure Approximate Best-Response Exploitability by training a dedicated BR-PPO attacker."""
    env_proto = make_env(game_name, seed=seed)
    results: Dict[str, Dict[str, float]] = {}
    targets = [n for n in agents.keys() if n != "Random"]

    print(f"\n[BR-Exploitability Attack] {game_name} (BR steps={br_steps}, eval={eval_eps}):")
    for idx, name in enumerate(targets):
        target_agent = agents[name]
        attacker = MaskedPPOAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr=4e-4,
            gamma=1.0 if game_name != "in_between" else 0.90,
            ent_coef=0.015,
            reward_scale=env_proto.reward_scale,
            device=device,
            seed=seed + idx * 17,
            name=f"BR_vs_{name}",
        )
        attacker.train_env(
            env_fn=lambda: make_env(game_name),
            total_steps=br_steps,
            rollout_steps=2048,
            use_opponent_pool=False,
            br_opponent=target_agent,
            eval_fn=None,
            eval_interval=br_steps + 1,
        )
        res = evaluate_head_to_head(
            game_name,
            attacker,
            target_agent,
            n_episodes=eval_eps,
            seed=seed + 5000 + idx,
            deterministic_a=True,
            deterministic_b=(name in ("Heuristic", "Masked-DQN")),
        )
        # Exploitability is non-negative best-response gain (chips/hand)
        expl = max(0.0, float(res["mean_ev"]))
        results[name] = {
            "exploitability_ev": expl,
            "raw_br_ev": float(res["mean_ev"]),
            "ci95": float(res["ci95"]),
            "br_winrate": float(res["win_rate"]),
        }
        print(
            f"  Target={name:13s} | BR Exploiter Gain = {expl:+6.3f} ± {res['ci95']:.3f} "
            f"(BR WinRate={res['win_rate']:5.1f}%)"
        )
    return results


def extract_game_explainability(game_name: str, agents: Dict[str, BaseAgent], seed: int = 95000) -> Dict[str, Any]:
    """Extract interpretable policy behavior patterns for each game."""
    env = make_env(game_name, seed=seed)
    out: Dict[str, Any] = {}

    if game_name == "in_between":
        # Non-pair Gap (0..11) vs Bet Tier distribution [Pass, 1/4, 1/2, Full]
        # + Pair Rank (A..K) vs [Pass, High, Low]
        for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP"):
            if name not in agents:
                continue
            ag = agents[name]
            gap_acts = np.zeros((12, 4), dtype=np.int64)
            ev_bins = np.linspace(-1.2, 0.8, 11)
            ev_bet_frac = [[] for _ in range(10)]
            pair_dir_correct = 0
            pair_bet_total = 0
            for ep in range(400):
                st = env.reset(seed=seed + ep)
                while not env.done:
                    a = ag.act(st, deterministic=(name in ("Heuristic", "Masked-DQN")))
                    probs = env.exact_probabilities()
                    r_lo, r_hi = env.posts
                    if r_lo != r_hi:
                        gap = r_hi - r_lo - 1
                        gap_acts[gap, a] += 1
                        ev_u = probs["ev_per_unit"]
                        b = int(np.clip(np.digitize(ev_u, ev_bins) - 1, 0, 9))
                        frac = [0.0, 0.25, 0.5, 1.0][a]
                        ev_bet_frac[b].append(frac)
                    else:
                        if a != 0:
                            pair_bet_total += 1
                            chose_high = a in (4, 5, 6)
                            opt_high = probs["ev_high"] >= probs["ev_low"]
                            if chose_high == opt_high:
                                pair_dir_correct += 1
                    st, _, _, _ = env.step(a)
            out[name] = {
                "gap_action_counts": gap_acts.tolist(),
                "ev_bin_centers": (0.5 * (ev_bins[:-1] + ev_bins[1:])).tolist(),
                "ev_mean_bet_frac": [float(np.mean(x)) if x else 0.0 for x in ev_bet_frac],
                "pair_dir_accuracy": 100.0 * pair_dir_correct / max(1, pair_bet_total),
            }

    elif game_name == "banker_niuniu":
        # 4-card expected_mult bins vs Stage 1 Bid (0..4) & Stage 2 Bet (1,2,3,5)
        bins = [0.99, 1.15, 1.35, 1.55, 1.75, 2.00, 5.1]
        for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"):
            if name not in agents:
                continue
            ag = agents[name]
            s1_counts = np.zeros((len(bins) - 1, 5), dtype=np.int64)
            s2_counts = np.zeros((len(bins) - 1, 4), dtype=np.int64)
            for ep in range(4000):
                st = env.reset(seed=seed + ep)
                while not env.done:
                    a = ag.act(st, deterministic=(name in ("Heuristic", "Masked-DQN")))
                    ev_m = float(st["info"]["expected_mult"])
                    b = int(np.clip(np.digitize(ev_m, bins) - 1, 0, len(bins) - 2))
                    if env.stage in (0, 1):
                        s1_counts[b, a] += 1
                    else:
                        s2_counts[b, a - 5] += 1
                    st, _, _, _ = env.step(a)
            out[name] = {
                "ev_bins": bins,
                "stage1_bid_counts": s1_counts.tolist(),
                "stage2_bet_counts": s2_counts.tolist(),
            }

    elif game_name == "zha_jin_hua":
        # 1) Round vs Look rate & Blind continuation; 2) Hand percentile bins vs Seen actions
        pct_bins = [0.0, 0.35, 0.60, 0.744, 0.913, 1.01]  # Weak High, Strong High, Pair, Straight/Flush+
        for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"):
            if name not in agents:
                continue
            ag = agents[name]
            # round 1..8: [blind_act_total, look_chosen, blind_call, blind_raise, blind_compare, blind_fold]
            round_blind = np.zeros((8, 6), dtype=np.int64)
            # pct_bin x [Seen_Call, Seen_Raise, Compare, Fold]
            seen_by_pct = np.zeros((5, 4), dtype=np.int64)
            look_rounds: List[int] = []
            for ep in range(3000):
                st = env.reset(seed=seed + ep)
                while not env.done:
                    p = env.current_player
                    rnd = min(env.current_round, 8) - 1
                    was_seen = env.seen[p]
                    a = ag.act(st, deterministic=(name in ("Heuristic", "Masked-DQN")))
                    st, _, _, info = env.step(a)
                    if not was_seen:
                        round_blind[rnd, 0] += 1
                        if a == 0:
                            round_blind[rnd, 1] += 1
                            look_rounds.append(info["round"])
                        elif a == 1:
                            round_blind[rnd, 2] += 1
                        elif a in (2, 3):
                            round_blind[rnd, 3] += 1
                        elif a == 7:
                            round_blind[rnd, 4] += 1
                        elif a == 8:
                            round_blind[rnd, 5] += 1
                    else:
                        b = int(np.clip(np.digitize(info["hand_percentile"], pct_bins) - 1, 0, 4))
                        if a == 4:
                            seen_by_pct[b, 0] += 1
                        elif a in (5, 6):
                            seen_by_pct[b, 1] += 1
                        elif a == 7:
                            seen_by_pct[b, 2] += 1
                        elif a == 8:
                            seen_by_pct[b, 3] += 1
            out[name] = {
                "round_blind_stats": round_blind.tolist(),
                "seen_by_pct": seen_by_pct.tolist(),
                "mean_look_round": float(np.mean(look_rounds)) if look_rounds else 0.0,
                "round1_blind_play_rate": float(
                    (round_blind[0, 2] + round_blind[0, 3]) / max(1, round_blind[0, 0])
                ),
            }

    elif game_name == "liars_dice":
        # 1) Own support (0..5) x Bluff margin (-2..+5) heatmap; 2) Zhai trigger rate by own 1-wild count (0..4+)
        for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"):
            if name not in agents:
                continue
            ag = agents[name]
            bluff_hist = np.zeros((6, 7), dtype=np.int64)  # own_sup 0..5 x margin (0..6, clipped)
            zhai_by_ones = np.zeros((5, 2), dtype=np.int64)  # own_ones 0..4+ x [total_bids, zhai_bids]
            challenge_by_gap = np.zeros((7, 2), dtype=np.int64)  # (q - own_sup) 0..6 x [total_facing, challenged]
            for ep in range(3000):
                st = env.reset(seed=seed + ep)
                while not env.done:
                    p = env.current_player
                    ones = min(4, int(env.dice_counts[p, 0]))
                    last_a = env.last_action
                    a = ag.act(st, deterministic=(name in ("Heuristic", "Masked-DQN")))
                    if last_a >= 0:
                        lq, lf, lz = decode_bid(last_a)
                        lsup = env.own_support(p, lf, lz)
                        gap_idx = int(np.clip(lq - lsup, 0, 6))
                        challenge_by_gap[gap_idx, 0] += 1
                        if a == CHALLENGE_ACTION:
                            challenge_by_gap[gap_idx, 1] += 1
                    st, _, _, info = env.step(a)
                    if a != CHALLENGE_ACTION:
                        sup = min(5, int(info["own_support"]))
                        margin = int(np.clip(info["bluff_margin"], 0, 6))
                        bluff_hist[sup, margin] += 1
                        zhai_by_ones[ones, 0] += 1
                        if info["is_zhai"]:
                            zhai_by_ones[ones, 1] += 1
            out[name] = {
                "bluff_heatmap": bluff_hist.tolist(),
                "zhai_by_ones": zhai_by_ones.tolist(),
                "challenge_by_gap": challenge_by_gap.tolist(),
            }

    elif game_name in ("hulhe", "show_hand"):
        # Street (0..3) x Strength Quartile (0..3) vs [Fold, Check/Call, Raise, ShowHand(if applicable)]
        for name in ("Heuristic", "Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"):
            if name not in agents:
                continue
            ag = agents[name]
            n_cat = 3 if game_name == "hulhe" else 4
            grid = np.zeros((4, 4, n_cat), dtype=np.int64)
            for ep in range(2000):
                st = env.reset(seed=seed + ep)
                while not env.done:
                    a = ag.act(st, deterministic=(name in ("Heuristic", "Masked-DQN")))
                    street = env.street
                    strength = float(st["info"].get("equity", st["info"].get("strength", 0.5)))
                    q_bin = int(np.clip(int(strength * 4.0), 0, 3))
                    if game_name == "hulhe":
                        c_idx = a  # 0=Fold, 1=Check/Call, 2=Raise
                    else:
                        if a == 0:
                            c_idx = 0
                        elif a in (1, 2):
                            c_idx = 1
                        elif a in (3, 4, 5):
                            c_idx = 2
                        else:
                            c_idx = 3  # Show Hand All-in
                    grid[street, q_bin, c_idx] += 1
                    st, _, _, _ = env.step(a)
            out[name] = {"street_strength_actions": grid.tolist()}

    return out

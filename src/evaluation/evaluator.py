"""Core evaluation utilities: single-player risk metrics, duplicate-seat head-to-head, and Elo."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ..envs import make_env
from ..agents.base import BaseAgent
from ..agents.baselines import blackjack_basic_strategy_action


def evaluate_blackjack(
    agent: BaseAgent,
    n_shoes: int = 200,
    seed: int = 50000,
    deterministic: bool = True,
) -> Dict[str, float]:
    """Evaluate a Blackjack agent over `n_shoes` full 6-deck shoes."""
    env = make_env("blackjack", seed=seed)
    shoe_pnls: List[float] = []
    hand_pnls: List[float] = []
    bet_sizes: List[float] = []
    bs_matches = 0
    bs_total = 0

    for i in range(n_shoes):
        st = env.reset(seed=seed + i)
        while not env.done:
            obs = st["obs"]
            mask = st["action_mask"]
            a = agent.act(st, deterministic=deterministic)
            if obs[1] > 0.5:  # Play phase: check Basic Strategy agreement
                total = int(round(obs[2] * 21.0))
                is_soft = obs[3] > 0.5
                pair_val = int(round(obs[10] * 11.0))
                dealer_up = int(np.argmax(obs[12:22]))
                bs_a = blackjack_basic_strategy_action(
                    total, is_soft, dealer_up, bool(mask[7]), bool(mask[8]), bool(mask[9]), pair_val
                )
                if mask[bs_a]:
                    bs_total += 1
                    if a == bs_a:
                        bs_matches += 1
            st, rew, done, info = env.step(a)
            if info.get("phase_before") == "bet":
                bet_sizes.append(float(info.get("bet_size", 1.0)))
            if info.get("hand_settled"):
                hand_pnls.append(float(info.get("hand_pnl", 0.0)))
        shoe_pnls.append(float(env.get_payoffs()[0]))

    hand_arr = np.array(hand_pnls, dtype=np.float64)
    shoe_arr = np.array(shoe_pnls, dtype=np.float64)
    cum = np.cumsum(hand_arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0
    total_wagered = float(np.sum(bet_sizes)) if bet_sizes else 1.0
    ev_hand = float(np.mean(hand_arr)) if len(hand_arr) > 0 else 0.0
    se_hand = float(np.std(hand_arr) / np.sqrt(max(1, len(hand_arr)))) if len(hand_arr) > 0 else 0.0
    return {
        "n_shoes": float(n_shoes),
        "n_hands": float(len(hand_arr)),
        "ev_per_hand": ev_hand,
        "ev_per_100": 100.0 * ev_hand,
        "ci95_per_100": 100.0 * 1.96 * se_hand,
        "roi_pct": 100.0 * float(np.sum(hand_arr)) / max(1.0, total_wagered),
        "avg_bet": float(np.mean(bet_sizes)) if bet_sizes else 1.0,
        "shoe_mean": float(np.mean(shoe_arr)),
        "shoe_std": float(np.std(shoe_arr)),
        "sharpe_shoe": float(np.mean(shoe_arr) / (np.std(shoe_arr) + 1e-8)),
        "max_drawdown": max_dd,
        "basic_strat_agree": 100.0 * bs_matches / max(1, bs_total),
    }


def evaluate_head_to_head(
    game_name: str,
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    n_episodes: int = 1000,
    seed: int = 50000,
    deterministic_a: bool = False,
    deterministic_b: bool = False,
) -> Dict[str, float]:
    """Duplicate-seat matched-seed evaluation for 2-player games (eliminates seat & deal bias).

    Runs `n_episodes // 2` deal seeds twice (once A=P0/B=P1, once B=P0/A=P1) and computes
    paired difference statistics for tight 95% confidence intervals.
    """
    env = make_env(game_name, seed=seed)
    n_pairs = max(1, n_episodes // 2)
    paired_payoffs: List[float] = []
    hand_wins = 0.0
    pair_wins = 0.0
    total_games = 0

    for k in range(n_pairs):
        deal_seed = seed + k
        pair_sum = 0.0
        for swap in (0, 1):
            st = env.reset(seed=deal_seed)
            while not env.done:
                p = env.current_player
                if (p == 0 and swap == 0) or (p == 1 and swap == 1):
                    a = agent_a.act(st, deterministic=deterministic_a)
                else:
                    a = agent_b.act(st, deterministic=deterministic_b)
                st, _, _, _ = env.step(a)
            pay = env.get_payoffs()
            pa = float(pay[0]) if swap == 0 else float(pay[1])
            pair_sum += pa
            if pa > 1e-9:
                hand_wins += 1.0
            elif abs(pa) <= 1e-9:
                hand_wins += 0.5
            total_games += 1
        paired_payoffs.append(0.5 * pair_sum)
        if pair_sum > 1e-9:
            pair_wins += 1.0
        elif abs(pair_sum) <= 1e-9:
            pair_wins += 0.5

    arr = np.array(paired_payoffs, dtype=np.float64)
    mean_ev = float(np.mean(arr))
    ci95 = float(1.96 * np.std(arr) / np.sqrt(max(1, len(arr))))
    return {
        "mean_ev": mean_ev,
        "ci95": ci95,
        "std_pair": float(np.std(arr)),
        "win_rate": 100.0 * pair_wins / max(1, n_pairs),
        "hand_win_rate": 100.0 * hand_wins / max(1, total_games),
        "n_episodes": float(total_games),
    }


def compute_elo_from_winrate(win_matrix: np.ndarray, names: List[str], n_iter: int = 300) -> Dict[str, float]:
    """Compute Bradley-Terry / Elo ratings centered at 1500 from pairwise win-rate matrix [0, 1]."""
    m = len(names)
    ratings = np.full(m, 1500.0, dtype=np.float64)
    lr = 24.0
    for _ in range(n_iter):
        grad = np.zeros(m, dtype=np.float64)
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                exp_ij = 1.0 / (1.0 + 10.0 ** ((ratings[j] - ratings[i]) / 400.0))
                grad[i] += win_matrix[i, j] - exp_ij
        ratings += lr * grad
        ratings -= np.mean(ratings) - 1500.0
    return {names[i]: float(ratings[i]) for i in range(m)}

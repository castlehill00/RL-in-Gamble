"""Random and Domain-Specific Heuristic Baselines for all 7 gambling games."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from .base import BaseAgent
from ..envs.liars_dice import CHALLENGE_ACTION, decode_bid, encode_bid


class RandomAgent(BaseAgent):
    """Uniform random sampling over currently legal actions."""

    name = "Random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        legal = np.flatnonzero(state["action_mask"])
        return int(self.rng.choice(legal))

    def action_probs(self, state: Dict[str, Any]) -> np.ndarray:
        mask = state["action_mask"].astype(np.float32)
        s = float(mask.sum())
        return mask / s if s > 0 else mask


def blackjack_basic_strategy_action(
    total: int,
    is_soft: bool,
    dealer_up: int,
    can_double: bool,
    can_split: bool,
    can_surrender: bool,
    pair_val: int,
) -> int:
    """Exact 6-Deck S17 + DAS + Late Surrender Las Vegas / Macau Basic Strategy.

    dealer_up: rank_group in 0..9 (0=Ace, 1=2..8=9, 9=10/J/Q/K) -> dealer_val in {2..11}
    Actions: 5=Hit, 6=Stand, 7=Double, 8=Split, 9=Surrender
    """
    d = 11 if dealer_up == 0 else (10 if dealer_up == 9 else dealer_up + 1)

    # 1. Late Surrender (exact S17 6-deck rules)
    if can_surrender and not is_soft:
        if total == 16 and d in (9, 10, 11) and not (can_split and pair_val == 8):
            return 9
        if total == 15 and d == 10:
            return 9

    # 2. Pair Splitting (6-deck S17 DAS)
    if can_split:
        if pair_val in (11, 8):  # Always split A-A and 8-8
            return 8
        if pair_val == 9 and d not in (7, 10, 11):
            return 8
        if pair_val == 7 and d <= 7:
            return 8
        if pair_val == 6 and d <= 6:
            return 8
        if pair_val == 4 and d in (5, 6):
            return 8
        if pair_val in (2, 3) and d <= 7:
            return 8

    # 3. Soft Totals (hand has usable Ace)
    if is_soft:
        if total >= 19:
            return 6  # Stand
        if total == 18:
            if d in (3, 4, 5, 6) and can_double:
                return 7
            if d in (2, 7, 8):
                return 6
            return 5  # Hit vs 9, 10, A
        if total == 17:
            return 7 if (d in (3, 4, 5, 6) and can_double) else 5
        if total in (15, 16):
            return 7 if (d in (4, 5, 6) and can_double) else 5
        if total in (13, 14):
            return 7 if (d in (5, 6) and can_double) else 5
        return 5

    # 4. Hard Totals
    if total >= 17:
        return 6
    if 13 <= total <= 16:
        return 6 if d <= 6 else 5
    if total == 12:
        return 6 if d in (4, 5, 6) else 5
    if total == 11:
        return 7 if (d <= 10 and can_double) else 5
    if total == 10:
        return 7 if (d <= 9 and can_double) else 5
    if total == 9:
        return 7 if (d in (3, 4, 5, 6) and can_double) else 5
    return 5


class BlackjackHeuristicAgent(BaseAgent):
    """Exact 6-deck S17 Basic Strategy with flat 1x bet (or optional Hi-Lo card counting spread)."""

    def __init__(self, use_hilo_spread: bool = False) -> None:
        self.use_hilo_spread = use_hilo_spread
        self.name = "BasicStrat+HiLo" if use_hilo_spread else "Heuristic"

    def act(self, state: Dict[str, Any], deterministic: bool = True) -> int:
        obs = state["obs"]
        mask = state["action_mask"]
        if obs[0] > 0.5:  # Bet phase
            if not self.use_hilo_spread:
                return 0  # Flat 1x bet
            tc = state.get("info", {}).get("true_count", 0.0)
            if tc >= 5.0:
                return 4  # 12x
            if tc >= 4.0:
                return 3  # 8x
            if tc >= 3.0:
                return 2  # 4x
            if tc >= 2.0:
                return 1  # 2x
            return 0      # 1x

        total = int(round(obs[2] * 21.0))
        is_soft = obs[3] > 0.5
        can_double = bool(mask[7])
        can_split = bool(mask[8])
        can_surrender = bool(mask[9])
        pair_val = int(round(obs[10] * 11.0))
        dealer_up = int(np.argmax(obs[12:22]))
        a = blackjack_basic_strategy_action(
            total, is_soft, dealer_up, can_double, can_split, can_surrender, pair_val
        )
        if not mask[a]:
            return 5 if mask[5] else int(np.flatnonzero(mask)[0])
        return a


class InBetweenHeuristicAgent(BaseAgent):
    """Static goalpost-gap heuristic (no card-counting awareness)."""

    name = "Heuristic"

    def act(self, state: Dict[str, Any], deterministic: bool = True) -> int:
        obs = state["obs"]
        mask = state["action_mask"]
        r_lo = int(round(obs[0] * 12.0)) + 1
        r_hi = int(round(obs[1] * 12.0)) + 1
        is_pair = obs[3] > 0.5
        if not is_pair:
            gap = r_hi - r_lo - 1
            if gap >= 10 and mask[3]:
                return 3  # Full pot
            if gap >= 8 and mask[2]:
                return 2  # Half pot
            if gap >= 7 and mask[1]:
                return 1  # Quarter pot
            return 0  # Pass
        else:
            # Static pair rule: bet away from extreme ranks only
            if r_lo <= 2:
                return 6 if mask[6] else 0  # PairHigh Full
            if r_lo <= 4:
                return 5 if mask[5] else 0  # PairHigh Half
            if r_lo >= 12:
                return 9 if mask[9] else 0  # PairLow Full
            if r_lo >= 10:
                return 8 if mask[8] else 0  # PairLow Half
            return 0  # Pass on middle pairs (5..9)


class BankerNiuNiuHeuristicAgent(BaseAgent):
    """Expected-multiplier threshold baseline for Banker Niu Niu."""

    name = "Heuristic"

    def act(self, state: Dict[str, Any], deterministic: bool = True) -> int:
        obs = state["obs"]
        exp_mult = float(obs[20] * 5.0)
        has_guaranteed_niu = obs[25] > 0.5
        p_no_niu = float(obs[15])
        if obs[0] > 0.5:  # Stage 1: Banker bid (0..4)
            if exp_mult >= 2.05 or (has_guaranteed_niu and p_no_niu < 0.05 and exp_mult >= 1.75):
                return 4  # 4x
            if exp_mult >= 1.65:
                return 3  # 3x
            if exp_mult >= 1.40:
                return 2  # 2x
            if exp_mult >= 1.25:
                return 1  # 1x
            return 0      # 0x
        else:  # Stage 2: Non-banker bet (5..8 -> 1x, 2x, 3x, 5x)
            banker_mult = float(obs[26] * 4.0)
            # Adjust aggression downward slightly if banker bid 4x (strong range)
            adj_ev = exp_mult - 0.08 * max(0.0, banker_mult - 1.0)
            if adj_ev >= 1.80:
                return 8  # 5x
            if adj_ev >= 1.50:
                return 7  # 3x
            if adj_ev >= 1.30:
                return 6  # 2x
            return 5      # 1x


class HULHEHeuristicAgent(BaseAgent):
    """Tight-Aggressive (TAG) equity + pot-odds baseline for HULHE."""

    name = "Heuristic"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs = state["obs"]
        mask = state["action_mask"]
        equity = float(obs[9])
        pot_odds = float(obs[24])
        facing_bet = obs[27] > 0.5

        if mask[2] and (equity >= 0.62 or (not deterministic and equity < 0.35 and self.rng.random() < 0.06)):
            return 2  # Value bet/raise or occasional bluff
        if not facing_bet:
            return 1  # Free Check
        if equity >= pot_odds + 0.04:
            return 1  # Call
        return 0 if mask[0] else 1  # Fold


class ShowHandHeuristicAgent(BaseAgent):
    """Hand-strength & visible-board-lead baseline for 28-card HK Show Hand."""

    name = "Heuristic"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs = state["obs"]
        mask = state["action_mask"]
        strength = float(obs[48])
        pot_odds = float(obs[56])
        facing_bet = obs[59] > 0.5

        if strength >= 0.85 and mask[6]:
            return 6  # Show Hand with monster
        if strength >= 0.72:
            for a in (5, 4, 3):
                if mask[a]:
                    return a
        if strength >= 0.55 and not facing_bet and mask[3]:
            return 3
        if not facing_bet:
            return 1  # Check
        if strength >= max(0.32, pot_odds + 0.12):
            return 2  # Call
        return 0 if mask[0] else 2  # Fold


class ZhaJinHuaHeuristicAgent(BaseAgent):
    """Standard Immediate-Look rule baseline for Zha Jin Hua (always looks turn 1)."""

    name = "Heuristic"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs = state["obs"]
        mask = state["action_mask"]
        seen = obs[0] > 0.5
        if not seen:
            return 0  # Immediately Look (forgoes blind half-cost discount)

        pct = float(obs[12])
        can_compare = mask[7]
        rnd_frac = float(obs[30])

        if pct >= 0.88:
            if mask[6]:
                return 6
            if mask[5]:
                return 5
            return 4
        if pct >= 0.74:
            if mask[5] and (deterministic or self.rng.random() < 0.5):
                return 5
            if can_compare and rnd_frac > 0.35:
                return 7
            return 4
        if pct >= 0.48:
            if can_compare:
                return 7  # Compare marginal pairs / high-A hands
            return 4
        return 8  # Fold weak high cards


class LiarsDiceHeuristicAgent(BaseAgent):
    """Expected-value honest/conservative bidder for 10-dice Liar's Dice."""

    name = "Heuristic"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        obs = state["obs"]
        mask = state["action_mask"]
        counts = np.round(obs[0:6] * 5.0).astype(int)
        wild_counts = np.round(obs[6:11] * 5.0).astype(int)
        has_bid = obs[11] > 0.5

        if has_bid:
            q = int(round(obs[12] * 10.0))
            f = int(np.argmax(obs[13:19])) + 1
            is_zhai = obs[19] > 0.5
            own_sup = int(counts[f - 1]) if (is_zhai or f == 1) else int(counts[f - 1] + counts[0])
            exp_opp = (5.0 / 6.0) if (is_zhai or f == 1) else (10.0 / 6.0)
            # Challenge if bid exceeds expected total by > 0.75 dice
            if q > own_sup + exp_opp + 0.75 and mask[CHALLENGE_ACTION]:
                return CHALLENGE_ACTION

        # Otherwise find the lowest legal bid with strongest own support margin
        legal = np.flatnonzero(mask)
        best_action = -1
        best_score = -1e9
        for a in legal:
            if a == CHALLENGE_ACTION:
                continue
            q, f, is_zhai = decode_bid(int(a))
            own_sup = int(counts[f - 1]) if (is_zhai or f == 1) else int(counts[f - 1] + counts[0])
            exp_opp = (5.0 / 6.0) if (is_zhai or f == 1) else (10.0 / 6.0)
            margin = own_sup + exp_opp - q
            # Slight preference for smaller quantity to preserve flexibility
            score = margin - 0.15 * q
            if score > best_score:
                best_score = score
                best_action = int(a)

        if best_action >= 0 and (best_score >= -0.9 or not mask[CHALLENGE_ACTION]):
            return best_action
        return CHALLENGE_ACTION if mask[CHALLENGE_ACTION] else int(legal[0])


def make_heuristic_agent(game_name: str, seed: Optional[int] = None) -> BaseAgent:
    mapping = {
        "blackjack": lambda: BlackjackHeuristicAgent(use_hilo_spread=False),
        "in_between": lambda: InBetweenHeuristicAgent(),
        "banker_niuniu": lambda: BankerNiuNiuHeuristicAgent(),
        "hulhe": lambda: HULHEHeuristicAgent(seed=seed),
        "show_hand": lambda: ShowHandHeuristicAgent(seed=seed),
        "zha_jin_hua": lambda: ZhaJinHuaHeuristicAgent(seed=seed),
        "liars_dice": lambda: LiarsDiceHeuristicAgent(seed=seed),
    }
    if game_name not in mapping:
        raise KeyError(f"No heuristic agent for '{game_name}'")
    return mapping[game_name]()

"""Game 4: Mainstream Online Platform Zha Jin Hua (炸金花, 1v1).

Authentic Rules (Zero Rule Simplification):
  - Full 52-card deck, 3 private hole cards per player, ante = 1 unit each
  - Asymmetric Blind (闷牌) vs Seen (看牌) information & cost mechanics:
      * Both players start Unseen (own 3 cards strictly masked to 0 in observation!)
      * Executing `Look (看牌)` is a free in-turn transition unlocking own 3 cards,
        after which the player pays DOUBLE the current base stake (i.e. Blind pays half!)
      * Base blind stake tiers: [1, 2, 4, 8] -> Seen stake tiers: [2, 4, 8, 16]
  - `Compare (比牌)`: available from Round 2 onwards, costs 2x the player's current call cost
    (2*b if blind, 4*b if seen); ties lost by the initiator of Compare!
  - Round cap = 15 rounds -> mandatory forced showdown (ties split pot)
  - Authentic hand ranking: 豹子 > 同花顺 > 金花 > 顺子 > 对子 > 散牌,
    with authentic special rule: unsuited `2-3-5` beats `豹子`!
  - Strictly zero-sum.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv
from .cards import compare_zjh_hands, evaluate_zjh_hand, zjh_hand_percentile

ANTE = 1.0
STAKE_LEVELS = (1.0, 2.0, 4.0, 8.0)
MAX_ROUNDS = 15


class ZhaJinHuaEnv(BaseGameEnv):
    """Online Standard Zha Jin Hua (炸金花) with Blind/Seen Asymmetric Costs & 2-3-5 Special Rule."""

    name = "zha_jin_hua"
    display_name = "炸金花 (闷看比牌)"
    paradigm = "Paradigm III: Imperfect-Information Game"
    num_players = 2
    obs_dim = 36
    action_dim = 9
    action_names = [
        "Look",
        "Blind_Call", "Blind_Raise1", "Blind_Raise2",
        "Seen_Call", "Seen_Raise1", "Seen_Raise2",
        "Compare", "Fold",
    ]
    is_zero_sum = True
    reward_scale = 12.0

    def __init__(self, seed: Optional[int] = None, enable_235: bool = True, max_rounds: int = MAX_ROUNDS) -> None:
        super().__init__(seed=seed)
        self.enable_235 = enable_235
        self.max_rounds = max_rounds
        self.deck: np.ndarray = np.empty(52, dtype=np.int16)
        self.hands: List[List[int]] = [[], []]
        self.seen: List[bool] = [False, False]
        self.look_round: List[int] = [-1, -1]
        self.stake_idx: int = 0
        self.contrib: np.ndarray = np.zeros(2, dtype=np.float64)
        self.bet_turns: int = 0  # counts actual betting actions (excluding Look)
        self.raise_counts: np.ndarray = np.zeros(2, dtype=np.float32)
        self.blind_turns: np.ndarray = np.zeros(2, dtype=np.float32)

    @property
    def current_round(self) -> int:
        return self.bet_turns // 2 + 1

    def _call_cost(self, player: int, stake_idx: Optional[int] = None) -> float:
        idx = self.stake_idx if stake_idx is None else stake_idx
        base = STAKE_LEVELS[idx]
        return 2.0 * base if self.seen[player] else base

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self.deck = np.arange(52, dtype=np.int16)
        self.rng.shuffle(self.deck)
        self.hands = [
            [int(self.deck[0]), int(self.deck[1]), int(self.deck[2])],
            [int(self.deck[3]), int(self.deck[4]), int(self.deck[5])],
        ]
        self.seen = [False, False]
        self.look_round = [-1, -1]
        self.stake_idx = 0
        self.contrib = np.array([ANTE, ANTE], dtype=np.float64)
        self.bet_turns = 0
        self.raise_counts = np.zeros(2, dtype=np.float32)
        self.blind_turns = np.zeros(2, dtype=np.float32)
        self.done = False
        self.current_player = int(self.rng.integers(0, 2))
        self.cumulative_payoffs = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        return self.get_state(self.current_player)

    def _resolve_win(self, winner: int) -> np.ndarray:
        loser = 1 - winner
        rewards = np.zeros(2, dtype=np.float32)
        rewards[winner] = float(self.contrib[loser])
        rewards[loser] = -float(self.contrib[loser])
        self.done = True
        self.current_player = -1
        return rewards

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        p = self.current_player
        opp = 1 - p
        rnd = self.current_round
        pct = zjh_hand_percentile(self.hands[p])
        rewards = np.zeros(2, dtype=np.float32)
        info: Dict[str, Any] = {
            "player": p,
            "round": rnd,
            "was_seen": self.seen[p],
            "opp_seen": self.seen[opp],
            "action_name": self.action_names[action],
            "hand_percentile": pct,
            "pot_before": float(self.contrib[0] + self.contrib[1]),
        }

        if action == 0:  # Look (看牌): free observation reveal, player stays on turn
            self.seen[p] = True
            self.look_round[p] = rnd
            info["event"] = "look"
            # Current player does NOT switch; must take a seen action immediately
            return self.get_state(p), rewards, False, info

        if action == 8:  # Fold
            rewards = self._resolve_win(opp)
            info.update({"outcome": f"fold_p{p}", "pot": float(self.contrib[0] + self.contrib[1])})
        elif action == 7:  # Compare (比牌): costs 2x current call cost; initiator loses ties
            cost = 2.0 * self._call_cost(p)
            self.contrib[p] += cost
            cmp_res = compare_zjh_hands(self.hands[p], self.hands[opp], enable_235=self.enable_235)
            winner = p if cmp_res > 0 else opp  # ties lost by initiator!
            rewards = self._resolve_win(winner)
            info.update({
                "outcome": f"compare_win_p{winner}",
                "compare_initiator": p,
                "compare_cost": cost,
                "pot": float(self.contrib[0] + self.contrib[1]),
            })
        else:
            # Betting action: Blind/Seen Call or Raise
            if action == 1:  # Blind_Call
                cost = self._call_cost(p)
                self.blind_turns[p] += 1.0
            elif action == 2:  # Blind_Raise1
                self.stake_idx += 1
                cost = self._call_cost(p)
                self.raise_counts[p] += 1.0
                self.blind_turns[p] += 1.0
            elif action == 3:  # Blind_Raise2
                self.stake_idx += 2
                cost = self._call_cost(p)
                self.raise_counts[p] += 1.0
                self.blind_turns[p] += 1.0
            elif action == 4:  # Seen_Call
                cost = self._call_cost(p)
            elif action == 5:  # Seen_Raise1
                self.stake_idx += 1
                cost = self._call_cost(p)
                self.raise_counts[p] += 1.0
            elif action == 6:  # Seen_Raise2
                self.stake_idx += 2
                cost = self._call_cost(p)
                self.raise_counts[p] += 1.0
            else:
                raise RuntimeError(f"Unhandled action {action}")

            self.contrib[p] += cost
            self.bet_turns += 1

            # Check round cap forced showdown (15 full rounds = 30 bet actions)
            if self.bet_turns >= 2 * self.max_rounds:
                cmp_res = compare_zjh_hands(self.hands[0], self.hands[1], enable_235=self.enable_235)
                if cmp_res > 0:
                    rewards = self._resolve_win(0)
                    info["outcome"] = "forced_showdown_p0"
                elif cmp_res < 0:
                    rewards = self._resolve_win(1)
                    info["outcome"] = "forced_showdown_p1"
                else:
                    # Forced showdown tie splits pot 50/50
                    pot = float(self.contrib[0] + self.contrib[1])
                    rewards[0] = 0.5 * pot - float(self.contrib[0])
                    rewards[1] = 0.5 * pot - float(self.contrib[1])
                    self.done = True
                    self.current_player = -1
                    info["outcome"] = "forced_showdown_tie"
                info["pot"] = float(self.contrib[0] + self.contrib[1])
            else:
                self.current_player = opp

        self.cumulative_payoffs += rewards
        next_p = self.current_player if not self.done else 0
        return self.get_state(next_p), rewards, self.done, info

    def _get_action_mask(self, player: int) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done or player != self.current_player:
            return mask
        n_levels = len(STAKE_LEVELS)
        if not self.seen[player]:
            mask[0] = True  # Look (看牌)
            mask[1] = True  # Blind_Call
            if self.stake_idx + 1 < n_levels:
                mask[2] = True  # Blind_Raise1
            if self.stake_idx + 2 < n_levels:
                mask[3] = True  # Blind_Raise2
        else:
            mask[4] = True  # Seen_Call
            if self.stake_idx + 1 < n_levels:
                mask[5] = True  # Seen_Raise1
            if self.stake_idx + 2 < n_levels:
                mask[6] = True  # Seen_Raise2
        # Compare available from Round 2 onwards (bet_turns >= 2)
        if self.bet_turns >= 2:
            mask[7] = True
        mask[8] = True  # Fold always legal
        return mask

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        if player is None:
            player = max(0, self.current_player)
        opp = 1 - player
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        # [0..1] observation states
        obs[0] = 1.0 if self.seen[player] else 0.0
        obs[1] = 1.0 if self.seen[opp] else 0.0

        # [2..19] private 3-card features: STRICTLY ZEROED when player is Blind (闷牌)!
        if self.seen[player]:
            cat, r1, r2, r3, is_235 = evaluate_zjh_hand(self.hands[player])
            obs[2 + cat] = 1.0  # [2..7] category one-hot (6 categories)
            obs[8] = max(0, r1) / 12.0
            obs[9] = max(0, r2) / 12.0
            obs[10] = max(0, r3) / 12.0
            obs[11] = 1.0 if is_235 else 0.0
            obs[12] = zjh_hand_percentile(self.hands[player])
            # Individual sorted card ranks & suitedness
            rs = sorted((c >> 2 for c in self.hands[player]), reverse=True)
            suits = [c & 3 for c in self.hands[player]]
            obs[13] = rs[0] / 12.0
            obs[14] = rs[1] / 12.0
            obs[15] = rs[2] / 12.0
            obs[16] = 1.0 if len(set(suits)) == 1 else 0.0
            obs[17] = 1.0 if len(set(suits)) == 2 else 0.0
            obs[18] = (rs[0] - rs[2]) / 12.0
            obs[19] = 1.0 if rs[0] == 12 else 0.0  # holds Ace

        # [20..35] public betting & round context
        pot = float(self.contrib[0] + self.contrib[1])
        call_cost = self._call_cost(player)
        obs[20 + self.stake_idx] = 1.0  # [20..23] stake tier one-hot
        obs[24] = call_cost / 16.0
        obs[25] = (2.0 * call_cost) / 32.0  # compare cost
        obs[26] = float(np.log1p(pot)) / 6.0
        obs[27] = float(np.log1p(self.contrib[player])) / 5.5
        obs[28] = float(np.log1p(self.contrib[opp])) / 5.5
        obs[29] = call_cost / (pot + call_cost + 1e-6)  # call pot odds
        obs[30] = self.current_round / float(self.max_rounds)
        obs[31] = 1.0 if self.bet_turns >= 2 else 0.0  # can_compare flag
        obs[32] = min(self.raise_counts[player], 6.0) / 6.0
        obs[33] = min(self.raise_counts[opp], 6.0) / 6.0
        obs[34] = min(self.blind_turns[player], 10.0) / 10.0
        obs[35] = min(self.blind_turns[opp], 10.0) / 10.0

        return {
            "obs": obs,
            "action_mask": self._get_action_mask(player),
            "current_player": self.current_player,
            "done": self.done,
            "info": {
                "round": self.current_round,
                "pot": pot,
                "seen": tuple(self.seen),
                "stake_level": STAKE_LEVELS[self.stake_idx],
            },
        }

    def clone(self) -> "ZhaJinHuaEnv":
        env = ZhaJinHuaEnv(enable_235=self.enable_235, max_rounds=self.max_rounds)
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.deck = self.deck.copy()
        env.hands = [list(self.hands[0]), list(self.hands[1])]
        env.seen = list(self.seen)
        env.look_round = list(self.look_round)
        env.stake_idx = self.stake_idx
        env.contrib = self.contrib.copy()
        env.bet_turns = self.bet_turns
        env.raise_counts = self.raise_counts.copy()
        env.blind_turns = self.blind_turns.copy()
        return env

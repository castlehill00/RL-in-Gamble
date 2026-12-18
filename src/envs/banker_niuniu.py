"""Game 7: Banker Niu Niu / Open-4-Card Grab Banker (明牌抢庄牛牛, 1v1).

Authentic Rules (Zero Rule Simplification):
  - 52-card deck (no jokers)
  - Deal 4 private visible cards to each player (opponent's 4 cards remain hidden)
  - Stage 1 (Banker Bidding): Both players blindly select banker multiplier in [0x, 1x, 2x, 3x, 4x].
    Higher bid becomes Banker (M_banker = max bid); equal high bid breaks tie randomly
    (if both choose 0x / 不抢, random Banker with M_banker = 1x).
  - Stage 2 (Non-Banker Bet Multiplier): Non-banker (闲家) observes Banker outcome & M_banker,
    and chooses bet multiplier in [1x, 2x, 3x, 5x] (M_player).
  - Stage 3 (5th Card & Multiplied Showdown): Deal 5th card to each player; evaluate best 3-card
    mod-10 split:
      * 五花牛 (all 5 in J/Q/K): 5x
      * 牛牛: 3x
      * 牛七 ~ 牛九: 2x
      * 无牛 ~ 牛六: 1x
    Tie-break by highest single card (K > Q > ... > 2 > A, then ♠ > ♥ > ♣ > ♦).
    Winner receives +(1 * M_banker * M_player * M_hand_winner) from loser (strictly zero-sum).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv
from .cards import evaluate_niuniu_5, niuniu_4card_stats, niuniu_face_rank, niuniu_pip

BANKER_BIDS = (0, 1, 2, 3, 4)
PLAYER_BETS = (1, 2, 3, 5)


class BankerNiuNiuEnv(BaseGameEnv):
    """1v1 Open-4-Card Grab Banker Niu Niu (明牌抢庄牛牛)."""

    name = "banker_niuniu"
    display_name = "明牌抢庄牛牛"
    paradigm = "Paradigm II: Combinatorial Multiplier Game"
    num_players = 2
    obs_dim = 32
    action_dim = 9
    action_names = [
        "Bid_0x", "Bid_1x", "Bid_2x", "Bid_3x", "Bid_4x",
        "Bet_1x", "Bet_2x", "Bet_3x", "Bet_5x",
    ]
    is_zero_sum = True
    reward_scale = 12.0

    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self.deck: np.ndarray = np.empty(52, dtype=np.int16)
        self.hands: List[List[int]] = [[], []]
        self.stats4: List[Tuple[float, ...]] = [(0.0,) * 6, (0.0,) * 6]
        self.stage: int = 0  # 0: P0 bid, 1: P1 bid, 2: non-banker bet, 3: done
        self.bids: List[int] = [-1, -1]
        self.banker: int = -1
        self.banker_mult: int = 1
        self.player_mult: int = 1

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self.deck = np.arange(52, dtype=np.int16)
        self.rng.shuffle(self.deck)
        self.hands = [
            [int(self.deck[0]), int(self.deck[1]), int(self.deck[2]), int(self.deck[3])],
            [int(self.deck[4]), int(self.deck[5]), int(self.deck[6]), int(self.deck[7])],
        ]
        self.stats4 = [
            niuniu_4card_stats(self.hands[0]),
            niuniu_4card_stats(self.hands[1]),
        ]
        self.stage = 0
        self.bids = [-1, -1]
        self.banker = -1
        self.banker_mult = 1
        self.player_mult = 1
        self.done = False
        self.current_player = 0
        self.cumulative_payoffs = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        return self.get_state(0)

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        rewards = np.zeros(2, dtype=np.float32)
        info: Dict[str, Any] = {
            "stage_before": self.stage,
            "player": self.current_player,
            "action_name": self.action_names[action],
            "expected_mult_4card": self.stats4[self.current_player][5],
            "p_niu7plus_4card": float(sum(self.stats4[self.current_player][2:5])),
        }

        if self.stage == 0:
            self.bids[0] = BANKER_BIDS[action]
            self.stage = 1
            self.current_player = 1
        elif self.stage == 1:
            self.bids[1] = BANKER_BIDS[action]
            b0, b1 = self.bids[0], self.bids[1]
            if b0 > b1:
                self.banker = 0
                self.banker_mult = b0
            elif b1 > b0:
                self.banker = 1
                self.banker_mult = b1
            else:
                self.banker = int(self.rng.integers(0, 2))
                self.banker_mult = max(1, b0)
            self.stage = 2
            self.current_player = 1 - self.banker  # Non-banker (闲家) acts in Stage 2
            info["banker"] = self.banker
            info["banker_mult"] = self.banker_mult
        elif self.stage == 2:
            self.player_mult = PLAYER_BETS[action - 5]
            # Deal 5th card to each player and evaluate
            self.hands[0].append(int(self.deck[8]))
            self.hands[1].append(int(self.deck[9]))
            e0 = evaluate_niuniu_5(self.hands[0])
            e1 = evaluate_niuniu_5(self.hands[1])
            if e0[:3] > e1[:3]:
                winner = 0
                hand_mult = e0[3]
            else:
                winner = 1
                hand_mult = e1[3]
            payoff = float(self.banker_mult * self.player_mult * hand_mult)
            rewards[winner] = payoff
            rewards[1 - winner] = -payoff
            self.cumulative_payoffs += rewards
            self.stage = 3
            self.done = True
            self.current_player = -1
            info.update({
                "winner": winner,
                "banker": self.banker,
                "banker_mult": self.banker_mult,
                "player_mult": self.player_mult,
                "hand_mult": hand_mult,
                "niu_ranks": (e0[0], e1[0]),
                "payoff_abs": payoff,
                "bids": tuple(self.bids),
            })

        next_p = self.current_player if not self.done else 0
        return self.get_state(next_p), rewards, self.done, info

    def _get_action_mask(self, player: int) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done or player != self.current_player:
            return mask
        if self.stage in (0, 1):
            mask[0:5] = True
        elif self.stage == 2:
            mask[5:9] = True
        return mask

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        if player is None:
            player = max(0, self.current_player)
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        # [0..1] stage one-hot (stage 0/1 = bidding; stage 2 = non-banker bet)
        obs[0] = 1.0 if self.stage in (0, 1) else 0.0
        obs[1] = 1.0 if self.stage == 2 else 0.0

        # [2..14] 4-card rank histogram (13 dims: A=0 .. K=12, normalized by 4)
        c4 = self.hands[player][:4]
        faces = [niuniu_face_rank(c) for c in c4]
        pips = [niuniu_pip(c) for c in c4]
        for f in faces:
            obs[2 + (f - 1)] += 0.25

        # [15..20] exact 4-card conditional 5th-card probability distribution & expected mult
        s = self.stats4[player]
        obs[15] = s[0]  # p_no_niu
        obs[16] = s[1]  # p_niu_1_6
        obs[17] = s[2]  # p_niu_7_9
        obs[18] = s[3]  # p_niuniu
        obs[19] = s[4]  # p_wuhuaniu
        obs[20] = s[5] / 5.0  # expected_mult normalized

        # [21..25] additional 4-card structural features
        obs[21] = max(faces) / 13.0
        obs[22] = sum(1 for f in faces if f >= 11) / 4.0  # face card fraction (J/Q/K)
        obs[23] = sum(1 for p in pips if p == 10) / 4.0   # 10-pip fraction
        obs[24] = (sum(pips) % 10) / 9.0
        # Whether any 3 of the 4 cards already sum to 0 mod 10 (guaranteed Niu!)
        has3 = any((pips[i] + pips[j] + pips[k]) % 10 == 0 for i in range(4) for j in range(i + 1, 4) for k in range(j + 1, 4))
        obs[25] = 1.0 if has3 else 0.0

        # [26..31] Stage-2 public info (strictly masked during Stage 0/1 so bidding is truly blind!)
        if self.stage >= 2:
            obs[26] = self.banker_mult / 4.0
            obs[27] = self.bids[player] / 4.0 if self.bids[player] >= 0 else 0.0
            obs[28] = 1.0 if self.bids[0] == self.bids[1] else 0.0  # won/lost by tiebreak
            obs[29] = 1.0 if player == self.banker else 0.0
            obs[30] = self.bids[1 - player] / 4.0 if self.bids[1 - player] >= 0 else 0.0
            obs[31] = 1.0 if self.bids[1 - player] == 4 else 0.0

        return {
            "obs": obs,
            "action_mask": self._get_action_mask(player),
            "current_player": self.current_player,
            "done": self.done,
            "info": {
                "stage": self.stage,
                "expected_mult": s[5],
                "banker": self.banker,
                "banker_mult": self.banker_mult,
            },
        }

    def clone(self) -> "BankerNiuNiuEnv":
        env = BankerNiuNiuEnv()
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.deck = self.deck.copy()
        env.hands = [list(self.hands[0]), list(self.hands[1])]
        env.stats4 = list(self.stats4)
        env.stage = self.stage
        env.bids = list(self.bids)
        env.banker = self.banker
        env.banker_mult = self.banker_mult
        env.player_mult = self.player_mult
        return env

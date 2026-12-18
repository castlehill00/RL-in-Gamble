"""Game 2: WSOP Official Heads-Up Limit Texas Hold'em (单挑限注德州扑克).

Authentic Rules (Zero Rule Simplification):
  - Full 52-card deck, 2 players (Button/Small Blind = 1, Big Blind = 2)
  - 4 betting rounds: Preflop (0), Flop (1), Turn (2), River (3)
  - Small Bet = 2 on Preflop & Flop; Big Bet = 4 on Turn & River
  - Official Cap: max 4 bets/raises per street
  - Button/SB acts first preflop (BB gets option if SB limps); BB acts first postflop
  - Full action space: [Fold, Check/Call, Bet/Raise] with dynamic legality mask
  - Strictly zero-sum
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv
from .cards import evaluate_holdem, holdem_mc_equity, holdem_preflop_strength

SMALL_BLIND = 1.0
BIG_BLIND = 2.0
SMALL_BET = 2.0
BIG_BET = 4.0
MAX_RAISES_PER_STREET = 4


class HULHEEnv(BaseGameEnv):
    """WSOP Heads-Up Limit Hold'em with 4-raise cap per street."""

    name = "hulhe"
    display_name = "单挑限注德扑 (HULHE)"
    paradigm = "Paradigm III: Imperfect-Information Game"
    num_players = 2
    obs_dim = 48
    action_dim = 3
    action_names = ["Fold", "Check/Call", "Bet/Raise"]
    is_zero_sum = True
    reward_scale = 8.0

    def __init__(self, seed: Optional[int] = None, equity_samples: int = 24) -> None:
        super().__init__(seed=seed)
        self.equity_samples = equity_samples
        self.deck: np.ndarray = np.empty(52, dtype=np.int16)
        self.hole: List[Tuple[int, int]] = [(0, 1), (2, 3)]
        self.board_all: List[int] = []
        self.button: int = 0  # SB = button, BB = 1 - button
        self.street: int = 0  # 0=Preflop, 1=Flop, 2=Turn, 3=River
        self.contrib: np.ndarray = np.zeros(2, dtype=np.float64)
        self.street_contrib: np.ndarray = np.zeros(2, dtype=np.float64)
        self.raises_this_street: int = 0
        self.acted_this_street: List[bool] = [False, False]
        self.action_history_counts: np.ndarray = np.zeros((4, 2, 3), dtype=np.float32)  # street x player x action
        # Cached equity per (street, player) for fast zero-leakage observation construction
        self._cached_equity: Dict[Tuple[int, int], float] = {}

    def _visible_board(self) -> List[int]:
        if self.street == 0:
            return []
        if self.street == 1:
            return self.board_all[:3]
        if self.street == 2:
            return self.board_all[:4]
        return self.board_all[:5]

    def _street_bet_size(self) -> float:
        return SMALL_BET if self.street <= 1 else BIG_BET

    def _get_player_equity(self, player: int) -> float:
        key = (self.street, player)
        if key not in self._cached_equity:
            board = self._visible_board()
            if self.street == 0:
                eq = holdem_preflop_strength(self.hole[player][0], self.hole[player][1])
            else:
                # Deterministic local RNG seeded purely by visible hole+board cards
                card_seed = (
                    self.hole[player][0] * 1000003
                    + self.hole[player][1] * 10007
                    + sum((c + 1) * (31 ** (i + 1)) for i, c in enumerate(board))
                ) & 0x7FFFFFFF
                local_rng = np.random.default_rng(card_seed)
                eq = holdem_mc_equity(self.hole[player], board, local_rng, n_samples=self.equity_samples)
            self._cached_equity[key] = float(eq)
        return self._cached_equity[key]

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self.deck = np.arange(52, dtype=np.int16)
        self.rng.shuffle(self.deck)
        self.hole = [
            (int(self.deck[0]), int(self.deck[1])),
            (int(self.deck[2]), int(self.deck[3])),
        ]
        self.board_all = [int(self.deck[4 + i]) for i in range(5)]
        self.button = int(self.rng.integers(0, 2))
        sb = self.button
        bb = 1 - self.button

        self.street = 0
        self.contrib = np.zeros(2, dtype=np.float64)
        self.street_contrib = np.zeros(2, dtype=np.float64)
        self.contrib[sb] = SMALL_BLIND
        self.contrib[bb] = BIG_BLIND
        self.street_contrib[sb] = SMALL_BLIND
        self.street_contrib[bb] = BIG_BLIND

        self.raises_this_street = 0
        self.acted_this_street = [False, False]
        self.action_history_counts = np.zeros((4, 2, 3), dtype=np.float32)
        self._cached_equity = {}

        self.done = False
        self.current_player = sb  # Button/SB acts first preflop
        self.cumulative_payoffs = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        return self.get_state(self.current_player)

    def _settle_showdown(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        s0 = evaluate_holdem((*self.hole[0], *self.board_all))
        s1 = evaluate_holdem((*self.hole[1], *self.board_all))
        pot = float(self.contrib[0] + self.contrib[1])
        rewards = np.zeros(2, dtype=np.float32)
        if s0 > s1:
            rewards[0] = float(self.contrib[1])
            rewards[1] = -float(self.contrib[1])
            outcome = "showdown_p0"
        elif s1 > s0:
            rewards[0] = -float(self.contrib[0])
            rewards[1] = float(self.contrib[0])
            outcome = "showdown_p1"
        else:
            # Exact split pot -> each player nets 0 since contrib[0] == contrib[1]
            outcome = "showdown_tie"
        self.done = True
        self.current_player = -1
        return rewards, {"outcome": outcome, "pot": pot, "final_street": self.street}

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        p = self.current_player
        opp = 1 - p
        to_call = float(self.street_contrib[opp] - self.street_contrib[p])
        bet_size = self._street_bet_size()
        eq_before = self._get_player_equity(p)

        rewards = np.zeros(2, dtype=np.float32)
        info: Dict[str, Any] = {
            "player": p,
            "street": self.street,
            "action_name": self.action_names[action],
            "to_call": to_call,
            "pot_before": float(self.contrib[0] + self.contrib[1]),
            "hand_equity": eq_before,
        }

        self.action_history_counts[self.street, p, action] += 1.0

        if action == 0:  # Fold
            rewards[opp] = float(self.contrib[p])
            rewards[p] = -float(self.contrib[p])
            self.done = True
            self.current_player = -1
            info.update({
                "outcome": f"fold_p{p}",
                "pot": float(self.contrib[0] + self.contrib[1]),
                "final_street": self.street,
            })
        elif action == 1:  # Check / Call
            if to_call > 0:
                self.contrib[p] += to_call
                self.street_contrib[p] += to_call
            self.acted_this_street[p] = True

            if self.acted_this_street[0] and self.acted_this_street[1] and self.street_contrib[0] == self.street_contrib[1]:
                if self.street == 3:
                    rewards, sd_info = self._settle_showdown()
                    info.update(sd_info)
                else:
                    self.street += 1
                    self.street_contrib[:] = 0.0
                    self.raises_this_street = 0
                    self.acted_this_street = [False, False]
                    # Postflop: non-button (BB) acts first
                    self.current_player = 1 - self.button
            else:
                self.current_player = opp
        elif action == 2:  # Bet / Raise
            add = to_call + bet_size
            self.contrib[p] += add
            self.street_contrib[p] += add
            self.raises_this_street += 1
            self.acted_this_street[p] = True
            # Opponent must respond to the new raise
            self.acted_this_street[opp] = False
            self.current_player = opp

        self.cumulative_payoffs += rewards
        next_p = self.current_player if not self.done else 0
        return self.get_state(next_p), rewards, self.done, info

    def _get_action_mask(self, player: int) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done or player != self.current_player:
            return mask
        to_call = self.street_contrib[1 - player] - self.street_contrib[player]
        mask[0] = to_call > 0.0  # Fold only legal when facing a bet
        mask[1] = True           # Check or Call always legal
        mask[2] = self.raises_this_street < MAX_RAISES_PER_STREET
        return mask

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        if player is None:
            player = max(0, self.current_player)
        opp = 1 - player
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        # [0..3] street one-hot
        obs[self.street] = 1.0
        # [4..10] hole card features
        c0, c1 = self.hole[player]
        r0, s0 = c0 >> 2, c0 & 3
        r1, s1 = c1 >> 2, c1 & 3
        hi, lo = (r0, r1) if r0 >= r1 else (r1, r0)
        obs[4] = hi / 12.0
        obs[5] = lo / 12.0
        obs[6] = 1.0 if hi == lo else 0.0
        obs[7] = 1.0 if s0 == s1 else 0.0
        obs[8] = (hi - lo) / 12.0
        obs[9] = self._get_player_equity(player)
        obs[10] = 1.0 if player == self.button else 0.0

        # [11..19] visible board texture & made hand category features
        board = self._visible_board()
        if board:
            b_ranks = [c >> 2 for c in board]
            b_suits = [c & 3 for c in board]
            obs[11] = max(b_ranks) / 12.0
            obs[12] = min(b_ranks) / 12.0
            obs[13] = float(len(set(b_ranks)) < len(b_ranks))  # paired board
            suit_max = max(b_suits.count(s) for s in range(4))
            obs[14] = suit_max / 5.0                           # flush draw/made board wetness
            obs[15] = (max(b_ranks) - min(b_ranks)) / 12.0
            # Current made hand category (0..8) when >= 5 total cards visible
            score = evaluate_holdem((c0, c1, *board))
            cat = score >> 20
            obs[16] = cat / 8.0
            # Hole flush draw indicator (4 cards of same suit)
            all_suits = [s0, s1] + b_suits
            obs[17] = 1.0 if max(all_suits.count(s) for s in range(4)) >= 4 else 0.0
            # Top pair or overpair indicator
            obs[18] = 1.0 if (hi == max(b_ranks) or lo == max(b_ranks) or (hi == lo and hi > max(b_ranks))) else 0.0
            obs[19] = len(board) / 5.0

        # [20..27] pot, bet, and pot-odds features
        pot = float(self.contrib[0] + self.contrib[1])
        to_call = float(max(0.0, self.street_contrib[opp] - self.street_contrib[player]))
        bet_sz = self._street_bet_size()
        obs[20] = pot / 64.0
        obs[21] = self.contrib[player] / 32.0
        obs[22] = self.contrib[opp] / 32.0
        obs[23] = to_call / 4.0
        obs[24] = to_call / (pot + to_call + 1e-6)  # exact pot odds!
        obs[25] = self.raises_this_street / float(MAX_RAISES_PER_STREET)
        obs[26] = bet_sz / 4.0
        obs[27] = 1.0 if to_call > 0 else 0.0

        # [28..47] action history counts across 4 streets (own & opp call/raise counts: 4*4 = 16 + 4 summary)
        idx = 28
        for st in range(4):
            obs[idx] = self.action_history_counts[st, player, 1] / 4.0
            obs[idx + 1] = self.action_history_counts[st, player, 2] / 4.0
            obs[idx + 2] = self.action_history_counts[st, opp, 1] / 4.0
            obs[idx + 3] = self.action_history_counts[st, opp, 2] / 4.0
            idx += 4
        # [44..47] total aggression summaries
        obs[44] = float(np.sum(self.action_history_counts[:, player, 2])) / 8.0
        obs[45] = float(np.sum(self.action_history_counts[:, opp, 2])) / 8.0
        obs[46] = float(self.acted_this_street[player])
        obs[47] = float(self.acted_this_street[opp])

        return {
            "obs": obs,
            "action_mask": self._get_action_mask(player),
            "current_player": self.current_player,
            "done": self.done,
            "info": {"street": self.street, "pot": pot, "equity": obs[9]},
        }

    def clone(self) -> "HULHEEnv":
        env = HULHEEnv(equity_samples=self.equity_samples)
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.deck = self.deck.copy()
        env.hole = list(self.hole)
        env.board_all = list(self.board_all)
        env.button = self.button
        env.street = self.street
        env.contrib = self.contrib.copy()
        env.street_contrib = self.street_contrib.copy()
        env.raises_this_street = self.raises_this_street
        env.acted_this_street = list(self.acted_this_street)
        env.action_history_counts = self.action_history_counts.copy()
        env._cached_equity = dict(self._cached_equity)
        return env

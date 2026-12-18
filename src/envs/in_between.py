"""Game 6: Hong Kong / Macau Standard In-Between / Shoot the Goal (射龙门).

Authentic Rules (Zero Rule Simplification):
  - Full 52-card deck dealt continuously without reshuffling (17 consecutive 3-card rounds)
  - Both players ante into a shared pot; if pot runs dry (< 2 units), both re-ante
  - Players alternate facing 2 goalpost cards (r1 <= r2, ranks A=1..K=13):
      * Non-pair (r1 != r2): Pass, or bet [1/4 Pot, 1/2 Pot, Full Pot] on r1 < r3 < r2.
        Win +bet from pot; miss -bet to pot; Hit Post (r3 == r1 or r3 == r2) pays -2*bet to pot!
      * Pair (r1 == r2): Pass, or Buy High / Buy Low at [1/4 Pot, 1/2 Pot, Full Pot].
        Correct direction +bet; wrong direction -bet; Hit Post (r3 == r1) pays -3*bet to pot!
  - At deck exhaustion (< 3 cards left), remaining pot is split 50/50 -> strictly zero-sum!
  - Mark-to-market equity delta rewards (cash_i + 0.5*pot) give exact zero-sum dense step signal.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv

POT_FRACS = (0.25, 0.50, 1.00)
ANTE_AMOUNT = 4.0


def _inbetween_rank(card52: int) -> int:
    """Map 52-card index to In-Between rank 1..13 (A=1, 2=2, ..., K=13)."""
    r = card52 >> 2  # 0=2 .. 11=K, 12=A
    return 1 if r == 12 else r + 2


class InBetweenEnv(BaseGameEnv):
    """52-Card Continuous-Shoe 1v1 In-Between (射龙门) with Pair High/Low & 2x/3x Post Penalties."""

    name = "in_between"
    display_name = "射龙门 (连续发牌)"
    paradigm = "Paradigm I: Deck-Memory Stochastic MDP"
    num_players = 2
    obs_dim = 26
    action_dim = 10
    action_names = [
        "Pass",
        "Bet_Quarter", "Bet_Half", "Bet_Full",
        "PairHigh_Quarter", "PairHigh_Half", "PairHigh_Full",
        "PairLow_Quarter", "PairLow_Half", "PairLow_Full",
    ]
    is_zero_sum = True
    reward_scale = 8.0

    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self.deck: np.ndarray = np.empty(52, dtype=np.int16)
        self.deck_pos: int = 0
        self.rem_rank_counts: np.ndarray = np.full(13, 4.0, dtype=np.float32)
        self.pot: float = 0.0
        self.cash: np.ndarray = np.zeros(2, dtype=np.float64)
        self.posts: Tuple[int, int] = (1, 13)  # sorted ranks (r_lo, r_hi) in 1..13
        self.round_idx: int = 0
        self.starting_player: int = 0

    def _draw_rank(self) -> int:
        c = int(self.deck[self.deck_pos])
        self.deck_pos += 1
        r = _inbetween_rank(c)
        self.rem_rank_counts[r - 1] -= 1.0
        return r

    def _ensure_pot_and_deal_posts(self) -> None:
        if self.pot < 2.0:
            self.cash[0] -= ANTE_AMOUNT
            self.cash[1] -= ANTE_AMOUNT
            self.pot += 2.0 * ANTE_AMOUNT
        r1 = self._draw_rank()
        r2 = self._draw_rank()
        self.posts = (r1, r2) if r1 <= r2 else (r2, r1)

    def _equity(self) -> np.ndarray:
        return self.cash + 0.5 * self.pot

    def exact_probabilities(self) -> Dict[str, float]:
        """Exact conditional win/lose/post probabilities given remaining shoe (for EDA & baseline)."""
        rem_total = max(1.0, float(np.sum(self.rem_rank_counts)))
        r_lo, r_hi = self.posts
        if r_lo != r_hi:
            win_cards = float(np.sum(self.rem_rank_counts[r_lo : r_hi - 1])) if r_hi - r_lo > 1 else 0.0
            post_cards = float(self.rem_rank_counts[r_lo - 1] + self.rem_rank_counts[r_hi - 1])
            out_cards = rem_total - win_cards - post_cards
            p_win = win_cards / rem_total
            p_post = post_cards / rem_total
            p_out = out_cards / rem_total
            ev_per_unit = p_win - p_out - 2.0 * p_post
            return {
                "is_pair": 0.0,
                "p_win": p_win,
                "p_post": p_post,
                "p_out": p_out,
                "ev_per_unit": ev_per_unit,
                "best_dir": 0.0,
            }
        else:
            high_cards = float(np.sum(self.rem_rank_counts[r_lo:]))
            low_cards = float(np.sum(self.rem_rank_counts[: r_lo - 1]))
            post_cards = float(self.rem_rank_counts[r_lo - 1])
            p_high = high_cards / rem_total
            p_low = low_cards / rem_total
            p_post = post_cards / rem_total
            ev_high = p_high - p_low - 3.0 * p_post
            ev_low = p_low - p_high - 3.0 * p_post
            return {
                "is_pair": 1.0,
                "p_high": p_high,
                "p_low": p_low,
                "p_post": p_post,
                "ev_high": ev_high,
                "ev_low": ev_low,
                "ev_per_unit": max(ev_high, ev_low),
                "best_dir": 1.0 if ev_high >= ev_low else -1.0,
            }

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self.deck = np.arange(52, dtype=np.int16)
        self.rng.shuffle(self.deck)
        self.deck_pos = 0
        self.rem_rank_counts = np.full(13, 4.0, dtype=np.float32)
        self.pot = 0.0
        self.cash = np.zeros(2, dtype=np.float64)
        self.done = False
        self.step_count = 0
        self.round_idx = 0
        self.starting_player = int(self.rng.integers(0, 2))
        self.current_player = self.starting_player
        self.cumulative_payoffs = np.zeros(2, dtype=np.float64)
        self._ensure_pot_and_deal_posts()
        return self.get_state(self.current_player)

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        p = self.current_player
        eq_before = self._equity()
        r_lo, r_hi = self.posts
        is_pair = r_lo == r_hi
        probs_before = self.exact_probabilities()
        pot_before = self.pot

        raw_pnl = 0.0
        bet = 0.0
        outcome = "pass"
        r3 = -1

        if action == 0:  # Pass (still burns 3rd card? Standard party rule: pass skips turn, 2 posts discarded)
            # In authentic continuous shoe, the 2 dealt goalposts are already consumed from the shoe.
            outcome = "pass"
        else:
            r3 = self._draw_rank()
            if not is_pair:
                frac = POT_FRACS[action - 1]
                bet = max(1.0, round(self.pot * frac, 2))
                bet = min(bet, self.pot)
                if r_lo < r3 < r_hi:
                    raw_pnl = bet
                    outcome = "goal"
                elif r3 == r_lo or r3 == r_hi:
                    raw_pnl = -2.0 * bet  # Authentic 2x hit-post penalty!
                    outcome = "hit_post_2x"
                else:
                    raw_pnl = -bet
                    outcome = "miss"
            else:
                if action in (4, 5, 6):
                    frac = POT_FRACS[action - 4]
                    direction = "high"
                else:
                    frac = POT_FRACS[action - 7]
                    direction = "low"
                bet = max(1.0, round(self.pot * frac, 2))
                bet = min(bet, self.pot)
                if r3 == r_lo:
                    raw_pnl = -3.0 * bet  # Authentic 3x pair hit-post penalty!
                    outcome = "pair_hit_post_3x"
                elif (direction == "high" and r3 > r_lo) or (direction == "low" and r3 < r_lo):
                    raw_pnl = bet
                    outcome = f"pair_{direction}_win"
                else:
                    raw_pnl = -bet
                    outcome = f"pair_{direction}_lose"

            self.cash[p] += raw_pnl
            self.pot -= raw_pnl  # win removes from pot; lose/hit-post adds to pot!

        eq_after = self._equity()
        step_rewards = (eq_after - eq_before).astype(np.float32)
        self.cumulative_payoffs += step_rewards

        info = {
            "player": p,
            "posts": (r_lo, r_hi),
            "is_pair": is_pair,
            "gap": max(0, r_hi - r_lo - 1),
            "action_name": self.action_names[action],
            "bet": bet,
            "pot_before": pot_before,
            "pot_after": self.pot,
            "r3": r3,
            "raw_hand_pnl": raw_pnl,
            "outcome": outcome,
            "exact_ev_per_unit": probs_before["ev_per_unit"],
            "exact_p_win": probs_before.get("p_win", max(probs_before.get("p_high", 0.0), probs_before.get("p_low", 0.0))),
            "exact_p_post": probs_before["p_post"],
            "cards_remaining": 52 - self.deck_pos,
        }

        self.round_idx += 1
        # Need at least 3 cards remaining for next round (2 posts + potential 3rd card)
        if 52 - self.deck_pos < 3:
            self.done = True
            self.current_player = -1
            # Remaining pot split 50/50 already reflected in mark-to-market equity!
        else:
            self.current_player = 1 - p
            self._ensure_pot_and_deal_posts()

        return self.get_state(self.current_player if not self.done else 0), step_rewards, self.done, info

    def _get_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done:
            return mask
        mask[0] = True  # Pass always legal
        r_lo, r_hi = self.posts
        if r_lo != r_hi:
            mask[1:4] = True
        else:
            mask[4:10] = True
        return mask

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        if player is None:
            player = max(0, self.current_player)
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        r_lo, r_hi = self.posts
        is_pair = r_lo == r_hi
        rem_total = max(1.0, float(np.sum(self.rem_rank_counts)))

        # [0..6] goalpost & game state features
        obs[0] = (r_lo - 1) / 12.0
        obs[1] = (r_hi - 1) / 12.0
        obs[2] = max(0, r_hi - r_lo - 1) / 11.0
        obs[3] = 1.0 if is_pair else 0.0
        obs[4] = float(np.log1p(max(0.0, self.pot))) / 5.0
        obs[5] = rem_total / 52.0
        obs[6] = float(np.clip((self.cash[player] - self.cash[1 - player]) / 50.0, -2.0, 2.0))

        # [7..19] exact remaining rank counts (13 dims normalized by 4.0) — pure observable card memory!
        obs[7:20] = self.rem_rank_counts / 4.0

        # [20..25] structural summary ratios computable from visible shoe & posts
        probs = self.exact_probabilities()
        if not is_pair:
            obs[20] = probs["p_win"]
            obs[21] = probs["p_post"]
            obs[22] = probs["p_out"]
            obs[23] = probs["ev_per_unit"]
        else:
            obs[20] = probs["p_high"]
            obs[21] = probs["p_low"]
            obs[22] = probs["p_post"]
            obs[23] = probs["ev_high"]
            obs[24] = probs["ev_low"]
        obs[25] = 1.0 if player == self.starting_player else 0.0

        mask = self._get_action_mask() if (not self.done and player == self.current_player) else np.zeros(self.action_dim, dtype=bool)
        return {
            "obs": obs,
            "action_mask": mask,
            "current_player": self.current_player,
            "done": self.done,
            "info": {"pot": self.pot, "posts": self.posts, "cards_remaining": 52 - self.deck_pos},
        }

    def clone(self) -> "InBetweenEnv":
        env = InBetweenEnv()
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.deck = self.deck.copy()
        env.deck_pos = self.deck_pos
        env.rem_rank_counts = self.rem_rank_counts.copy()
        env.pot = self.pot
        env.cash = self.cash.copy()
        env.posts = self.posts
        env.round_idx = self.round_idx
        env.starting_player = self.starting_player
        return env

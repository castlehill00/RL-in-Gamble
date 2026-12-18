"""Game 1: Las Vegas / Macau Standard 6-Deck Blackjack (Zero Rule Simplification).

Authentic Rules:
  - 6-deck shoe (312 cards), cut card at ~75% depth (234 cards dealt -> reshuffle after hand)
  - Multi-hand shoe episode so genuine card-counting memory across hands is learnable
  - Pre-hand discrete bet sizing: [1x, 2x, 4x, 8x, 12x]
  - Natural Blackjack pays 3:2 (dealer peeks on A / 10-value; tie is Push)
  - Dealer stands on all 17s including Soft 17 (S17)
  - Full in-hand action space: Hit, Stand, Double (incl. Double After Split, DAS),
    Split (same point value, up to 4 hands; Split Aces receive 1 card and auto-stand),
    Late Surrender (initial un-split 2-card hand -> forfeit 0.5x bet)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv

BET_TIERS = (1.0, 2.0, 4.0, 8.0, 12.0)
# Rank groups 0..9: 0=Ace, 1=2, ..., 8=9, 9=10/J/Q/K
INIT_RANK_COUNTS = np.array([24, 24, 24, 24, 24, 24, 24, 24, 24, 96], dtype=np.float32)
INIT_RANK_PROBS = INIT_RANK_COUNTS / 312.0


def _card_rank_group(card: int) -> int:
    """Map card in 0..51 (within a deck) to rank group 0..9 (0=A, 1=2..8=9, 9=T/J/Q/K)."""
    r = (card % 52) >> 2  # 0=2 .. 8=T, 9=J, 10=Q, 11=K, 12=A
    if r == 12:
        return 0  # Ace
    if r >= 8:
        return 9  # 10, J, Q, K
    return r + 1  # 2->1, ..., 9->8


def _card_bj_value(rank_group: int) -> int:
    if rank_group == 0:
        return 11
    if rank_group == 9:
        return 10
    return rank_group + 1


def _hand_value(cards: List[int]) -> Tuple[int, bool]:
    """Return (best_total, is_soft) for a Blackjack hand of rank_groups."""
    total = 0
    aces = 0
    for rg in cards:
        if rg == 0:
            total += 11
            aces += 1
        elif rg == 9:
            total += 10
        else:
            total += rg + 1
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    return total, (aces > 0)


class BlackjackEnv(BaseGameEnv):
    """6-Deck S17 Blackjack with bet sizing, Split/DAS, Double, and Late Surrender."""

    name = "blackjack"
    display_name = "21点 (6副牌S17)"
    paradigm = "Paradigm I: Deck-Memory Stochastic MDP"
    num_players = 1
    obs_dim = 32
    action_dim = 10
    action_names = [
        "Bet_1x", "Bet_2x", "Bet_4x", "Bet_8x", "Bet_12x",
        "Hit", "Stand", "Double", "Split", "Surrender",
    ]
    is_zero_sum = False
    reward_scale = 4.0

    def __init__(self, seed: Optional[int] = None, cut_depth: float = 0.75) -> None:
        super().__init__(seed=seed)
        self.num_decks = 6
        self.shoe_size = 52 * self.num_decks
        self.cut_card = int(round(self.shoe_size * cut_depth))  # 234 cards

        self.shoe: np.ndarray = np.empty(0, dtype=np.int16)
        self.shoe_pos: int = 0
        self.seen_counts: np.ndarray = np.zeros(10, dtype=np.float32)

        self.phase: str = "bet"  # "bet" or "play"
        self.dealer_cards: List[int] = []
        self.dealer_hole_revealed: bool = False
        self.player_hands: List[List[int]] = []
        self.hand_bets: List[float] = []
        self.hand_surrendered: List[bool] = []
        self.hand_from_split: List[bool] = []
        self.active_hand_idx: int = 0
        self.hands_played: int = 0
        self.last_bet_tier: int = 0
        self.last_hand_info: Dict[str, Any] = {}

    def _draw_card(self, visible: bool = True) -> int:
        if self.shoe_pos >= len(self.shoe):
            # Emergency reshuffle safety (practically never reached with 78-card buffer)
            self._init_shoe()
        rg = int(self.shoe[self.shoe_pos])
        self.shoe_pos += 1
        if visible:
            self.seen_counts[rg] += 1.0
        return rg

    def _init_shoe(self) -> None:
        raw = np.arange(self.shoe_size, dtype=np.int16)
        self.rng.shuffle(raw)
        self.shoe = np.array([_card_rank_group(int(c)) for c in raw], dtype=np.int16)
        self.shoe_pos = 0
        self.seen_counts = np.zeros(10, dtype=np.float32)

    def hi_lo_true_count(self) -> float:
        """Observable Hi-Lo True Count (for post-hoc EDA & explainability; NOT fed directly to NN)."""
        # Low cards 2..6 -> rank groups 1..5 (+1); High cards 10..A -> rank groups 9, 0 (-1)
        seen_low = float(np.sum(self.seen_counts[1:6]))
        seen_high = float(self.seen_counts[0] + self.seen_counts[9])
        running_count = seen_low - seen_high
        rem_cards = max(13.0, self.shoe_size - float(np.sum(self.seen_counts)))
        rem_decks = rem_cards / 52.0
        return running_count / rem_decks

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self._init_shoe()
        self.done = False
        self.current_player = 0
        self.cumulative_payoffs = np.zeros(1, dtype=np.float64)
        self.step_count = 0
        self.hands_played = 0
        self.phase = "bet"
        self.dealer_cards = []
        self.dealer_hole_revealed = False
        self.player_hands = []
        self.hand_bets = []
        self.hand_surrendered = []
        self.hand_from_split = []
        self.active_hand_idx = 0
        self.last_hand_info = {}
        return self.get_state(0)

    def _reveal_dealer_hole(self) -> None:
        if not self.dealer_hole_revealed and len(self.dealer_cards) >= 2:
            self.seen_counts[self.dealer_cards[1]] += 1.0
            self.dealer_hole_revealed = True

    def _finish_hand_and_settle(self) -> Tuple[float, Dict[str, Any]]:
        """Run S17 dealer draw if needed, settle all player hands, check cut card."""
        self._reveal_dealer_hole()
        need_dealer = False
        for h, surr in zip(self.player_hands, self.hand_surrendered):
            if not surr:
                tot, _ = _hand_value(h)
                if tot <= 21:
                    need_dealer = True
                    break

        if need_dealer:
            while True:
                d_tot, _ = _hand_value(self.dealer_cards)
                # S17: Dealer stands on ALL 17s (both hard 17 and soft 17)
                if d_tot >= 17:
                    break
                self.dealer_cards.append(self._draw_card(visible=True))

        d_tot, _ = _hand_value(self.dealer_cards)
        total_pnl = 0.0
        for h, bet, surr in zip(self.player_hands, self.hand_bets, self.hand_surrendered):
            if surr:
                total_pnl -= 0.5 * bet
                continue
            p_tot, _ = _hand_value(h)
            if p_tot > 21:
                total_pnl -= bet
            elif d_tot > 21 or p_tot > d_tot:
                total_pnl += bet
            elif p_tot < d_tot:
                total_pnl -= bet
            # else push -> 0.0

        self.hands_played += 1
        hand_summary = {
            "hand_settled": True,
            "hand_pnl": total_pnl,
            "bet_size": float(BET_TIERS[self.last_bet_tier]),
            "dealer_total": d_tot,
            "num_split_hands": len(self.player_hands),
            "true_count": self.hi_lo_true_count(),
            "cards_dealt": self.shoe_pos,
        }
        self.phase = "bet"
        if self.shoe_pos >= self.cut_card:
            self.done = True
            self.current_player = -1
        return total_pnl, hand_summary

    def _advance_hand_or_settle(self) -> Tuple[float, Dict[str, Any]]:
        """Advance to next playable split hand, or settle the round."""
        while self.active_hand_idx < len(self.player_hands):
            hand = self.player_hands[self.active_hand_idx]
            tot, _ = _hand_value(hand)
            # Auto-stand if 21 or bust, or split Aces (2 cards where first is Ace and from split)
            is_split_ace = self.hand_from_split[self.active_hand_idx] and hand[0] == 0
            if tot >= 21 or is_split_ace:
                self.active_hand_idx += 1
            else:
                return 0.0, {"hand_settled": False}
        return self._finish_hand_and_settle()

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        reward = 0.0
        info: Dict[str, Any] = {
            "phase_before": self.phase,
            "true_count_before": self.hi_lo_true_count(),
            "action_name": self.action_names[action],
            "hand_settled": False,
        }

        if self.phase == "bet":
            self.last_bet_tier = action
            bet = float(BET_TIERS[action])
            info["bet_size"] = bet
            # Deal initial 4 cards: P1, D_up, P2, D_hole (hole unseen until reveal)
            p1 = self._draw_card(visible=True)
            d_up = self._draw_card(visible=True)
            p2 = self._draw_card(visible=True)
            d_hole = self._draw_card(visible=False)

            self.dealer_cards = [d_up, d_hole]
            self.dealer_hole_revealed = False
            self.player_hands = [[p1, p2]]
            self.hand_bets = [bet]
            self.hand_surrendered = [False]
            self.hand_from_split = [False]
            self.active_hand_idx = 0

            p_tot, _ = _hand_value(self.player_hands[0])
            d_tot, _ = _hand_value(self.dealer_cards)
            p_bj = p_tot == 21
            d_bj = d_tot == 21

            if p_bj or d_bj:
                self._reveal_dealer_hole()
                if p_bj and d_bj:
                    reward = 0.0
                    outcome = "push_bj"
                elif p_bj:
                    reward = 1.5 * bet  # Authentic 3:2 natural Blackjack payout
                    outcome = "player_natural_bj"
                else:
                    reward = -bet
                    outcome = "dealer_natural_bj"
                self.hands_played += 1
                info.update({
                    "hand_settled": True,
                    "hand_pnl": reward,
                    "outcome": outcome,
                    "true_count": self.hi_lo_true_count(),
                    "cards_dealt": self.shoe_pos,
                })
                self.phase = "bet"
                if self.shoe_pos >= self.cut_card:
                    self.done = True
                    self.current_player = -1
            else:
                self.phase = "play"
        else:
            # In-hand actions: 5=Hit, 6=Stand, 7=Double, 8=Split, 9=Surrender
            idx = self.active_hand_idx
            hand = self.player_hands[idx]
            p_tot_before, is_soft_before = _hand_value(hand)
            info["player_total_before"] = p_tot_before
            info["player_soft_before"] = is_soft_before
            info["dealer_upcard"] = self.dealer_cards[0]
            info["is_pair_before"] = (
                len(hand) == 2 and _card_bj_value(hand[0]) == _card_bj_value(hand[1])
            )

            if action == 5:  # Hit
                hand.append(self._draw_card(visible=True))
                tot, _ = _hand_value(hand)
                if tot >= 21:
                    self.active_hand_idx += 1
                    reward, settle_info = self._advance_hand_or_settle()
                    info.update(settle_info)
            elif action == 6:  # Stand
                self.active_hand_idx += 1
                reward, settle_info = self._advance_hand_or_settle()
                info.update(settle_info)
            elif action == 7:  # Double
                self.hand_bets[idx] *= 2.0
                hand.append(self._draw_card(visible=True))
                self.active_hand_idx += 1
                reward, settle_info = self._advance_hand_or_settle()
                info.update(settle_info)
            elif action == 8:  # Split
                c0, c1 = hand[0], hand[1]
                orig_bet = self.hand_bets[idx]
                new_h0 = [c0, self._draw_card(visible=True)]
                new_h1 = [c1, self._draw_card(visible=True)]
                self.player_hands[idx] = new_h0
                self.hand_from_split[idx] = True
                self.player_hands.insert(idx + 1, new_h1)
                self.hand_bets.insert(idx + 1, orig_bet)
                self.hand_surrendered.insert(idx + 1, False)
                self.hand_from_split.insert(idx + 1, True)
                # Advance immediately if split Aces or 21
                reward, settle_info = self._advance_hand_or_settle()
                info.update(settle_info)
            elif action == 9:  # Late Surrender
                self.hand_surrendered[idx] = True
                self.active_hand_idx += 1
                reward, settle_info = self._advance_hand_or_settle()
                info.update(settle_info)

        rewards = np.array([reward], dtype=np.float32)
        self.cumulative_payoffs[0] += reward
        self.last_hand_info = info
        return self.get_state(0), rewards, self.done, info

    def _get_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done:
            return mask
        if self.phase == "bet":
            mask[0:5] = True
            return mask
        # Play phase
        idx = self.active_hand_idx
        hand = self.player_hands[idx]
        mask[5] = True  # Hit
        mask[6] = True  # Stand
        if len(hand) == 2:
            mask[7] = True  # Double (allowed on initial 2 cards & DAS)
            if (
                _card_bj_value(hand[0]) == _card_bj_value(hand[1])
                and len(self.player_hands) < 4
            ):
                mask[8] = True  # Split
            if len(self.player_hands) == 1 and not self.hand_from_split[0]:
                mask[9] = True  # Late Surrender on initial un-split 2-card hand
        return mask

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        # [0..1] phase one-hot
        obs[0] = 1.0 if self.phase == "bet" else 0.0
        obs[1] = 1.0 if self.phase == "play" else 0.0

        # [2..11] play-phase hand features
        mask = self._get_action_mask()
        if self.phase == "play" and not self.done:
            idx = self.active_hand_idx
            hand = self.player_hands[idx]
            tot, is_soft = _hand_value(hand)
            obs[2] = tot / 21.0
            obs[3] = 1.0 if is_soft else 0.0
            obs[4] = 1.0 if mask[7] else 0.0  # can_double
            obs[5] = 1.0 if mask[8] else 0.0  # can_split
            obs[6] = 1.0 if mask[9] else 0.0  # can_surrender
            obs[7] = len(self.player_hands) / 4.0
            obs[8] = self.hand_bets[idx] / 24.0
            obs[9] = min(len(hand), 6) / 6.0
            obs[10] = _card_bj_value(hand[0]) / 11.0 if len(hand) == 2 else 0.0
            obs[11] = 1.0 if self.hand_from_split[idx] else 0.0
            # [12..21] dealer upcard one-hot (10 rank groups)
            obs[12 + self.dealer_cards[0]] = 1.0

        # [22..31] pure observable shoe remaining-rank density shift (zero hand-crafted Hi-Lo!)
        rem_counts = np.maximum(0.0, INIT_RANK_COUNTS - self.seen_counts)
        rem_total = max(1.0, float(np.sum(rem_counts)))
        density_shift = (rem_counts / rem_total - INIT_RANK_PROBS) * 10.0
        obs[22:32] = density_shift
        # Note: pack shoe penetration into obs[11] during bet phase as well
        if self.phase == "bet":
            obs[11] = min(1.0, self.shoe_pos / float(self.cut_card))

        return {
            "obs": obs,
            "action_mask": mask,
            "current_player": self.current_player,
            "done": self.done,
            "info": {
                "true_count": self.hi_lo_true_count(),
                "cards_dealt": self.shoe_pos,
                "hands_played": self.hands_played,
            },
        }

    def clone(self) -> "BlackjackEnv":
        env = BlackjackEnv(cut_depth=self.cut_card / self.shoe_size)
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.shoe = self.shoe.copy()
        env.shoe_pos = self.shoe_pos
        env.seen_counts = self.seen_counts.copy()
        env.phase = self.phase
        env.dealer_cards = list(self.dealer_cards)
        env.dealer_hole_revealed = self.dealer_hole_revealed
        env.player_hands = [list(h) for h in self.player_hands]
        env.hand_bets = list(self.hand_bets)
        env.hand_surrendered = list(self.hand_surrendered)
        env.hand_from_split = list(self.hand_from_split)
        env.active_hand_idx = self.active_hand_idx
        env.hands_played = self.hands_played
        env.last_bet_tier = self.last_bet_tier
        return env

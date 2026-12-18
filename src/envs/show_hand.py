"""Game 3: Authentic 28-Card Hong Kong Show Hand (传统港式梭哈).

Authentic Rules (Zero Rule Simplification):
  - Authentic 28-card deck: Ranks {8, 9, 10, J, Q, K, A} x 4 suits (♠ > ♥ > ♣ > ♦)
  - True 28-card combinatorial hand order: Straight Flush > Quads > Flush > Full House
    > Straight (incl. A-8-9-10-J) > Trips > Two Pair > Pair > High Card; strict suit tie-break
  - Symmetrical effective stacks (50 units), ante = 1 unit each
  - 4 betting streets: deal 1 hole + 1 upcard (Street 0), then +1 upcard on Streets 1, 2, 3
  - On EVERY street, the player with the strictly higher visible upcard combination speaks FIRST
  - Full action space (7 actions): [Fold, Check, Call, Raise_1x(2), Raise_2x(4), Raise_4x(8), ShowHand(All-in)]
  - Show Hand (All-in) allowed on final street (Street 3) or when remaining stack <= 20 units
  - Strictly zero-sum
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv
from .cards import evaluate_showhand_5, evaluate_showhand_partial

EFFECTIVE_STACK = 50.0
ANTE = 1.0
RAISE_AMOUNTS = {3: 2.0, 4: 4.0, 5: 8.0}
MAX_RAISES_PER_STREET = 3


class ShowHandEnv(BaseGameEnv):
    """Authentic 28-Card Hong Kong Show Hand (港式梭哈)."""

    name = "show_hand"
    display_name = "港式梭哈 (28张真规)"
    paradigm = "Paradigm III: Imperfect-Information Game"
    num_players = 2
    obs_dim = 64
    action_dim = 7
    action_names = [
        "Fold", "Check", "Call", "Raise_Small", "Raise_Med", "Raise_Large", "Show_Hand"
    ]
    is_zero_sum = True
    reward_scale = 12.0

    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self.deck: np.ndarray = np.empty(28, dtype=np.int16)
        self.hands: List[List[int]] = [[], []]  # index 0 = hole card, indices 1..4 = upcards
        self.street: int = 0  # 0..3 -> visible upcard count = street + 1
        self.contrib: np.ndarray = np.zeros(2, dtype=np.float64)
        self.street_contrib: np.ndarray = np.zeros(2, dtype=np.float64)
        self.raises_this_street: int = 0
        self.acted_this_street: List[bool] = [False, False]
        self.all_in_triggered: bool = False
        self.street_speaker: int = 0
        self.aggression_counts: np.ndarray = np.zeros(2, dtype=np.float32)

    def _visible_upcards(self, player: int) -> List[int]:
        return self.hands[player][1 : self.street + 2]

    def _known_own_cards(self, player: int) -> List[int]:
        return self.hands[player][: self.street + 2]

    def _decide_street_speaker(self) -> int:
        k0 = evaluate_showhand_partial(self._visible_upcards(0))
        k1 = evaluate_showhand_partial(self._visible_upcards(1))
        return 0 if k0 > k1 else 1

    def _own_hand_strength_proxy(self, player: int) -> float:
        """Fast normalized strength of player's currently known cards (hole + visible upcards)."""
        cards = self._known_own_cards(player)
        if len(cards) == 5:
            val = evaluate_showhand_5(cards)
            return min(1.0, (val[0] + val[1] / 7.0) / 8.5)
        val = evaluate_showhand_partial(cards)
        cat = val[0]
        # Map partial categories (0=high, 1=pair, 2=2pair, 3=trips, 7=quads) into [0, 1]
        base = {0: 0.15, 1: 0.45, 2: 0.72, 3: 0.85, 7: 0.98}.get(cat, 0.2)
        bonus = (val[1] / 6.0) * 0.18 if len(val) > 1 else 0.0
        # Flush / Straight draw potential on 3-4 cards
        suits = [c & 3 for c in cards]
        if len(cards) >= 3 and len(set(suits)) == 1:
            bonus += 0.12
        return float(np.clip(base + bonus, 0.05, 0.99))

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self.deck = np.arange(28, dtype=np.int16)
        self.rng.shuffle(self.deck)
        # Pre-deal 5 cards per player; only cards [:street+2] are revealed/accessible!
        self.hands = [
            [int(self.deck[2 * i]) for i in range(5)],
            [int(self.deck[2 * i + 1]) for i in range(5)],
        ]
        self.street = 0
        self.contrib = np.array([ANTE, ANTE], dtype=np.float64)
        self.street_contrib = np.zeros(2, dtype=np.float64)
        self.raises_this_street = 0
        self.acted_this_street = [False, False]
        self.all_in_triggered = False
        self.aggression_counts = np.zeros(2, dtype=np.float32)

        self.done = False
        self.street_speaker = self._decide_street_speaker()
        self.current_player = self.street_speaker
        self.cumulative_payoffs = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        return self.get_state(self.current_player)

    def _settle_showdown(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        k0 = evaluate_showhand_5(self.hands[0])
        k1 = evaluate_showhand_5(self.hands[1])
        rewards = np.zeros(2, dtype=np.float32)
        if k0 > k1:
            winner = 0
        else:
            winner = 1
        loser = 1 - winner
        rewards[winner] = float(self.contrib[loser])
        rewards[loser] = -float(self.contrib[loser])
        self.done = True
        self.current_player = -1
        return rewards, {
            "outcome": f"showdown_p{winner}",
            "winner": winner,
            "pot": float(self.contrib[0] + self.contrib[1]),
            "hand_cats": (k0[0], k1[0]),
            "all_in": self.all_in_triggered,
            "final_street": self.street,
        }

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        p = self.current_player
        opp = 1 - p
        to_call = float(max(0.0, self.street_contrib[opp] - self.street_contrib[p]))
        rem_stack = float(EFFECTIVE_STACK - self.contrib[p])
        strength_before = self._own_hand_strength_proxy(p)

        rewards = np.zeros(2, dtype=np.float32)
        info: Dict[str, Any] = {
            "player": p,
            "street": self.street,
            "action_name": self.action_names[action],
            "pot_before": float(self.contrib[0] + self.contrib[1]),
            "hand_strength": strength_before,
            "was_upcard_leader": p == self.street_speaker,
        }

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
        elif action == 1:  # Check
            self.acted_this_street[p] = True
            if self.acted_this_street[0] and self.acted_this_street[1]:
                if self.street == 3:
                    rewards, sd_info = self._settle_showdown()
                    info.update(sd_info)
                else:
                    self._advance_street()
            else:
                self.current_player = opp
        elif action == 2:  # Call
            pay = min(to_call, rem_stack)
            self.contrib[p] += pay
            self.street_contrib[p] += pay
            self.acted_this_street[p] = True
            if self.all_in_triggered or self.contrib[p] >= EFFECTIVE_STACK - 1e-9 or self.street == 3:
                # If all-in matched or river call -> immediate showdown!
                rewards, sd_info = self._settle_showdown()
                info.update(sd_info)
            else:
                self._advance_street()
        elif action in (3, 4, 5):  # Fixed Raise Tiers
            raise_by = RAISE_AMOUNTS[action]
            add = min(to_call + raise_by, rem_stack)
            self.contrib[p] += add
            self.street_contrib[p] += add
            self.raises_this_street += 1
            self.aggression_counts[p] += 1.0
            if self.contrib[p] >= EFFECTIVE_STACK - 1e-9:
                self.all_in_triggered = True
            self.acted_this_street[p] = True
            self.acted_this_street[opp] = False
            self.current_player = opp
        elif action == 6:  # Show Hand (All-In)
            add = rem_stack
            self.contrib[p] += add
            self.street_contrib[p] += add
            self.all_in_triggered = True
            self.raises_this_street += 1
            self.aggression_counts[p] += 2.0
            self.acted_this_street[p] = True
            self.acted_this_street[opp] = False
            self.current_player = opp

        self.cumulative_payoffs += rewards
        next_p = self.current_player if not self.done else 0
        return self.get_state(next_p), rewards, self.done, info

    def _advance_street(self) -> None:
        self.street += 1
        self.street_contrib[:] = 0.0
        self.raises_this_street = 0
        self.acted_this_street = [False, False]
        self.street_speaker = self._decide_street_speaker()
        self.current_player = self.street_speaker

    def _get_action_mask(self, player: int) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done or player != self.current_player:
            return mask
        opp = 1 - player
        to_call = max(0.0, self.street_contrib[opp] - self.street_contrib[player])
        rem_stack = EFFECTIVE_STACK - self.contrib[player]
        opp_rem = EFFECTIVE_STACK - self.contrib[opp]

        if to_call > 0.0:
            mask[0] = True  # Fold
            mask[2] = True  # Call
        else:
            mask[1] = True  # Check

        # Can raise only if opponent still has chips, raise cap not reached, and not facing all-in
        if not self.all_in_triggered and self.raises_this_street < MAX_RAISES_PER_STREET and opp_rem > 0.0:
            for act, amt in RAISE_AMOUNTS.items():
                if rem_stack > to_call + amt and opp_rem >= amt:
                    mask[act] = True
            # Show Hand (All-in) legal on final round (street == 3) or when stacks allow (street >= 2 or rem_stack <= 20)
            if (self.street >= 2 or rem_stack <= 20.0) and rem_stack > to_call + 1e-6:
                mask[6] = True
        return mask

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        if player is None:
            player = max(0, self.current_player)
        opp = 1 - player
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        # [0..3] street one-hot
        obs[self.street] = 1.0
        # [4..10] own hole card rank one-hot (7 ranks: 8..A) + [11..14] suit one-hot
        hole_c = self.hands[player][0]
        obs[4 + (hole_c >> 2)] = 1.0
        obs[11 + (hole_c & 3)] = 1.0

        # [15..25] own visible upcards rank histogram (7) + suit histogram (4)
        own_up = self._visible_upcards(player)
        for c in own_up:
            obs[15 + (c >> 2)] += 0.25
            obs[22 + (c & 3)] += 0.25

        # [26..36] opponent visible upcards rank histogram (7) + suit histogram (4)
        opp_up = self._visible_upcards(opp)
        for c in opp_up:
            obs[26 + (c >> 2)] += 0.25
            obs[33 + (c & 3)] += 0.25

        # [37..47] combined own known cards (hole + upcards) rank/suit histogram
        for c in self._known_own_cards(player):
            obs[37 + (c >> 2)] += 0.2
            obs[44 + (c & 3)] += 0.2

        # [48..63] strategic & betting features
        pot = float(self.contrib[0] + self.contrib[1])
        to_call = float(max(0.0, self.street_contrib[opp] - self.street_contrib[player]))
        my_up_val = evaluate_showhand_partial(own_up)
        opp_up_val = evaluate_showhand_partial(opp_up)
        obs[48] = self._own_hand_strength_proxy(player)
        obs[49] = 1.0 if my_up_val > opp_up_val else 0.0  # visible board lead
        obs[50] = my_up_val[0] / 7.0
        obs[51] = opp_up_val[0] / 7.0
        obs[52] = pot / (2.0 * EFFECTIVE_STACK)
        obs[53] = self.contrib[player] / EFFECTIVE_STACK
        obs[54] = self.contrib[opp] / EFFECTIVE_STACK
        obs[55] = to_call / EFFECTIVE_STACK
        obs[56] = to_call / (pot + to_call + 1e-6)  # pot odds
        obs[57] = self.raises_this_street / float(MAX_RAISES_PER_STREET)
        obs[58] = 1.0 if self.all_in_triggered else 0.0
        obs[59] = 1.0 if to_call > 0 else 0.0
        obs[60] = min(self.aggression_counts[player], 8.0) / 8.0
        obs[61] = min(self.aggression_counts[opp], 8.0) / 8.0
        obs[62] = 1.0 if player == self.street_speaker else 0.0
        # Live flush potential indicator for own cards
        own_suits = [c & 3 for c in self._known_own_cards(player)]
        obs[63] = 1.0 if len(set(own_suits)) == 1 else 0.0

        return {
            "obs": obs,
            "action_mask": self._get_action_mask(player),
            "current_player": self.current_player,
            "done": self.done,
            "info": {"street": self.street, "pot": pot, "strength": obs[48]},
        }

    def clone(self) -> "ShowHandEnv":
        env = ShowHandEnv()
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.deck = self.deck.copy()
        env.hands = [list(self.hands[0]), list(self.hands[1])]
        env.street = self.street
        env.contrib = self.contrib.copy()
        env.street_contrib = self.street_contrib.copy()
        env.raises_this_street = self.raises_this_street
        env.acted_this_street = list(self.acted_this_street)
        env.all_in_triggered = self.all_in_triggered
        env.street_speaker = self.street_speaker
        env.aggression_counts = self.aggression_counts.copy()
        return env

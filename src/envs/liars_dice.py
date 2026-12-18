"""Game 5: Authentic Bar / KTV 5-Dice Liar's Dice (大话骰 / 吹牛, 1v1 = 10 Dice Total).

Authentic Rules (Zero Rule Simplification):
  - 2 players x 5 dice each = 10 dice total (faces 1..6)
  - Default mode is Non-Zhai (非斋/飞): face `1` acts as a wildcard for faces `2..6`
  - Any player may call "Zhai" (叫斋), disabling 1-wildcards (1s only count as 1s)
  - Strict lexicographic total order over (quantity q, is_zhai in {0, 1}, face f):
      * Non-Zhai (q, 0, f) -> Non-Zhai (q', 0, f'): q' > q or (q' == q and f' > f)
      * Non-Zhai (q, 0, f) -> Zhai (q', 1, f'): q' >= q (locking Zhai at same or higher quantity)
      * Zhai (q, 1, f) -> Zhai (q', 1, f'): q' > q or (q' == q and f' > f)
      * Zhai (q, 1, f) -> Non-Zhai (q', 0, f'): q' >= q + 1 (re-entering Non-Zhai must raise quantity!)
    This guarantees 100% authentic KTV rule semantics AND strictly finite acyclic game trees.
  - Action 110 = Challenge (开盅): count matching dice across all 10 dice;
    if actual >= q, last bidder wins (+1), else challenger wins (+1). Strictly zero-sum.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base import BaseGameEnv

# Action indexing (111 discrete actions):
#   0..49  : Non-Zhai (q in 1..10, f in 2..6) -> idx = (q - 1) * 5 + (f - 2)
#   50..109: Zhai     (q in 1..10, f in 1..6) -> idx = 50 + (q - 1) * 6 + (f - 1)
#   110    : Challenge (开盅)
CHALLENGE_ACTION = 110


def decode_bid(action: int) -> Tuple[int, int, bool]:
    """Decode bid action (0..109) into (quantity 1..10, face 1..6, is_zhai)."""
    if action < 50:
        q = action // 5 + 1
        f = action % 5 + 2
        return (q, f, False)
    rem = action - 50
    q = rem // 6 + 1
    f = rem % 6 + 1
    return (q, f, True)


def encode_bid(q: int, f: int, is_zhai: bool) -> int:
    if not is_zhai:
        if f < 2 or f > 6 or q < 1 or q > 10:
            raise ValueError(f"Invalid non-zhai bid: q={q}, f={f}")
        return (q - 1) * 5 + (f - 2)
    if f < 1 or f > 6 or q < 1 or q > 10:
        raise ValueError(f"Invalid zhai bid: q={q}, f={f}")
    return 50 + (q - 1) * 6 + (f - 1)


def _bid_order_key(action: int) -> Tuple[int, int, int]:
    q, f, is_zhai = decode_bid(action)
    return (q, 1 if is_zhai else 0, f)


# Precompute order keys & action names
_BID_KEYS = [_bid_order_key(a) for a in range(110)]
_ACTION_NAMES: List[str] = []
for _a in range(110):
    _q, _f, _z = decode_bid(_a)
    _ACTION_NAMES.append(f"{_q}x{_f}_{'Zhai' if _z else 'Wild'}")
_ACTION_NAMES.append("Challenge")

# Precompute legality matrix: _LEGAL_NEXT[prev_action] -> bool mask of length 111
_LEGAL_NEXT = np.zeros((111, 111), dtype=bool)
for _prev in range(110):
    pk = _BID_KEYS[_prev]
    for _nxt in range(110):
        if _BID_KEYS[_nxt] > pk:
            _LEGAL_NEXT[_prev, _nxt] = True
    _LEGAL_NEXT[_prev, CHALLENGE_ACTION] = True


class LiarsDiceEnv(BaseGameEnv):
    """Bar/KTV 5-Dice per Player (10 Total) Liar's Dice with Wild-1 & Zhai Mode Switching."""

    name = "liars_dice"
    display_name = "大话骰 (10骰含斋)"
    paradigm = "Paradigm III: Imperfect-Information Game"
    num_players = 2
    obs_dim = 36
    action_dim = 111
    action_names = _ACTION_NAMES
    is_zero_sum = True
    reward_scale = 1.0

    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self.dice: np.ndarray = np.zeros((2, 5), dtype=np.int8)
        self.dice_counts: np.ndarray = np.zeros((2, 6), dtype=np.int8)
        self.last_action: int = -1
        self.last_bidder: int = -1
        self.bid_history: List[Tuple[int, int]] = []  # (player, action)
        self.opp_called_faces: np.ndarray = np.zeros((2, 6), dtype=np.float32)
        self.zhai_ever_called: bool = False

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self.dice = self.rng.integers(1, 7, size=(2, 5), dtype=np.int8)
        self.dice_counts = np.zeros((2, 6), dtype=np.int8)
        for p in (0, 1):
            for d in self.dice[p]:
                self.dice_counts[p, d - 1] += 1
        self.last_action = -1
        self.last_bidder = -1
        self.bid_history = []
        self.opp_called_faces = np.zeros((2, 6), dtype=np.float32)
        self.zhai_ever_called = False
        self.done = False
        self.current_player = int(self.rng.integers(0, 2))
        self.cumulative_payoffs = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        return self.get_state(self.current_player)

    def own_support(self, player: int, face: int, is_zhai: bool) -> int:
        """How many of `player`'s own 5 dice match (face, is_zhai)."""
        if is_zhai or face == 1:
            return int(self.dice_counts[player, face - 1])
        return int(self.dice_counts[player, face - 1] + self.dice_counts[player, 0])

    def total_matching(self, face: int, is_zhai: bool) -> int:
        return self.own_support(0, face, is_zhai) + self.own_support(1, face, is_zhai)

    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        self._validate_action(action)
        self.step_count += 1
        p = self.current_player
        rewards = np.zeros(2, dtype=np.float32)
        info: Dict[str, Any] = {
            "player": p,
            "action": action,
            "action_name": self.action_names[action],
            "bid_turn": len(self.bid_history),
        }

        if action == CHALLENGE_ACTION:
            q, f, is_zhai = decode_bid(self.last_action)
            actual = self.total_matching(f, is_zhai)
            if actual >= q:
                winner = self.last_bidder
                challenge_success = False
            else:
                winner = p
                challenge_success = True
            rewards[winner] = 1.0
            rewards[1 - winner] = -1.0
            self.cumulative_payoffs += rewards
            self.done = True
            self.current_player = -1
            info.update({
                "challenged_bid": (q, f, is_zhai),
                "actual_count": actual,
                "winner": winner,
                "challenge_success": challenge_success,
                "challenger_own_support": self.own_support(p, f, is_zhai),
                "bidder_own_support": self.own_support(self.last_bidder, f, is_zhai),
            })
        else:
            q, f, is_zhai = decode_bid(action)
            own_sup = self.own_support(p, f, is_zhai)
            if is_zhai:
                self.zhai_ever_called = True
            self.opp_called_faces[1 - p, f - 1] += 1.0
            self.last_action = action
            self.last_bidder = p
            self.bid_history.append((p, action))
            self.current_player = 1 - p
            info.update({
                "bid": (q, f, is_zhai),
                "own_support": own_sup,
                "bluff_margin": q - own_sup,
                "is_zhai": is_zhai,
                "switched_to_zhai": is_zhai and (len(self.bid_history) == 1 or not decode_bid(self.bid_history[-2][1])[2]),
            })

        next_p = self.current_player if not self.done else 0
        return self.get_state(next_p), rewards, self.done, info

    def _get_action_mask(self, player: int) -> np.ndarray:
        if self.done or player != self.current_player:
            return np.zeros(self.action_dim, dtype=bool)
        if self.last_action < 0:
            mask = np.ones(self.action_dim, dtype=bool)
            mask[CHALLENGE_ACTION] = False  # Cannot challenge before first bid
            return mask
        return _LEGAL_NEXT[self.last_action].copy()

    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        if player is None:
            player = max(0, self.current_player)
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        # [0..5] own 5 dice face histogram normalized by 5
        obs[0:6] = self.dice_counts[player].astype(np.float32) / 5.0
        # [6..10] own effective wild-mode counts for faces 2..6 normalized by 5
        c1 = float(self.dice_counts[player, 0])
        for idx, face in enumerate(range(2, 7)):
            obs[6 + idx] = (float(self.dice_counts[player, face - 1]) + c1) / 5.0

        # [11..22] current last bid encoding
        if self.last_action >= 0:
            q, f, is_zhai = decode_bid(self.last_action)
            obs[11] = 1.0  # has_active_bid
            obs[12] = q / 10.0
            obs[13 + (f - 1)] = 1.0  # [13..18] face one-hot
            obs[19] = 1.0 if is_zhai else 0.0
            own_sup = self.own_support(player, f, is_zhai)
            obs[20] = own_sup / 5.0
            # Expected opponent matching dice under uniform prior: 5/6 (zhai) or 10/6 (wild)
            exp_opp = (5.0 / 6.0) if (is_zhai or f == 1) else (10.0 / 6.0)
            obs[21] = (own_sup + exp_opp - q) / 5.0  # rough belief margin
            obs[22] = max(0, q - own_sup) / 5.0      # needed from opponent

        # [23..28] opponent's called-face history frequency (for Bayesian bluff/signal inference)
        obs[23:29] = np.minimum(self.opp_called_faces[player], 4.0) / 4.0

        # [29..35] sequence & previous-own-bid context
        obs[29] = min(len(self.bid_history), 12) / 12.0
        obs[30] = 1.0 if self.zhai_ever_called else 0.0
        # Second-to-last bid (own previous bid) if available
        if len(self.bid_history) >= 2:
            pq, pf, pz = decode_bid(self.bid_history[-2][1])
            obs[31] = pq / 10.0
            obs[32] = pf / 6.0
            obs[33] = 1.0 if pz else 0.0
        obs[34] = float(self.dice_counts[player, 0] == 0)  # zero wilds indicator
        obs[35] = float(np.max(self.dice_counts[player])) / 5.0

        return {
            "obs": obs,
            "action_mask": self._get_action_mask(player),
            "current_player": self.current_player,
            "done": self.done,
            "info": {
                "last_action": self.last_action,
                "bid_count": len(self.bid_history),
                "zhai_ever_called": self.zhai_ever_called,
            },
        }

    def clone(self) -> "LiarsDiceEnv":
        env = LiarsDiceEnv()
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.done = self.done
        env.current_player = self.current_player
        env.cumulative_payoffs = self.cumulative_payoffs.copy()
        env.step_count = self.step_count
        env.dice = self.dice.copy()
        env.dice_counts = self.dice_counts.copy()
        env.last_action = self.last_action
        env.last_bidder = self.last_bidder
        env.bid_history = list(self.bid_history)
        env.opp_called_faces = self.opp_called_faces.copy()
        env.zhai_ever_called = self.zhai_ever_called
        return env

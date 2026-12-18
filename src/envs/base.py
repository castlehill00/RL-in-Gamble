"""Unified base interface for all 7 zero-rule-simplification gambling games."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class BaseGameEnv(ABC):
    """Unified turn-based game environment supporting single-player MDPs and 1v1 IIGs.

    Every environment exposes:
      - obs_dim: float32 observation vector dimension
      - action_dim: total discrete action space size (with dynamic boolean action_mask)
      - num_players: 1 for Blackjack, 2 for all 1v1 games
      - is_zero_sum: True for 2-player zero-sum games
      - reset(seed) -> state dict
      - step(action) -> (next_state, rewards, done, info)
      - clone() -> fast independent copy for tree search / Deep CFR
    """

    name: str = "base"
    display_name: str = "Base Game"
    paradigm: str = "unknown"
    num_players: int = 2
    obs_dim: int = 1
    action_dim: int = 1
    action_names: List[str] = []
    is_zero_sum: bool = True
    reward_scale: float = 1.0  # typical unit payoff scale for normalizing NN losses

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.done: bool = False
        self.current_player: int = 0
        self.cumulative_payoffs: np.ndarray = np.zeros(self.num_players, dtype=np.float64)
        self.step_count: int = 0

    def seed(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """Reset episode and return initial state dict."""

    @abstractmethod
    def step(self, action: int) -> Tuple[Dict[str, Any], np.ndarray, bool, Dict[str, Any]]:
        """Execute `action` for `self.current_player`.

        Returns:
            state: dict with keys {obs, action_mask, current_player, done, info}
            rewards: np.ndarray of shape (num_players,), step payoff delta
            done: bool
            info: dict of diagnostic / EDA metadata
        """

    @abstractmethod
    def get_state(self, player: Optional[int] = None) -> Dict[str, Any]:
        """Return observation dict from `player`'s perspective (defaults to current_player)."""

    @abstractmethod
    def clone(self) -> "BaseGameEnv":
        """Create a fast independent copy of the current game state."""

    def get_payoffs(self) -> np.ndarray:
        """Return cumulative episode payoffs for all players."""
        return self.cumulative_payoffs.copy()

    def legal_actions(self, player: Optional[int] = None) -> np.ndarray:
        """Return array of legal action indices."""
        mask = self.get_state(player)["action_mask"]
        return np.flatnonzero(mask)

    def _validate_action(self, action: int) -> None:
        if self.done:
            raise RuntimeError(f"[{self.name}] Cannot step a terminated environment.")
        mask = self.get_state(self.current_player)["action_mask"]
        if action < 0 or action >= self.action_dim or not mask[action]:
            legal = np.flatnonzero(mask).tolist()
            raise ValueError(
                f"[{self.name}] Illegal action {action} for player {self.current_player}. "
                f"Legal actions: {legal}"
            )

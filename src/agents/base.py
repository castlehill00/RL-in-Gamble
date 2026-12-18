"""Base agent interface shared across baselines, DQN, PPO, NFSP, and Deep CFR."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseAgent(ABC):
    """Unified policy interface for evaluation, cross-play, and explainability."""

    name: str = "base_agent"

    @abstractmethod
    def act(self, state: Dict[str, Any], deterministic: bool = False) -> int:
        """Select a legal discrete action given environment state dict {obs, action_mask, ...}."""

    def action_probs(self, state: Dict[str, Any]) -> np.ndarray:
        """Return probability distribution over actions (default: one-hot on deterministic act)."""
        mask = state["action_mask"]
        probs = np.zeros(len(mask), dtype=np.float32)
        a = self.act(state, deterministic=True)
        probs[a] = 1.0
        return probs

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass

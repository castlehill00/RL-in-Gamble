"""Registry of all 7 zero-rule-simplification gambling environments."""

from __future__ import annotations

from typing import Dict, List, Optional, Type

from .base import BaseGameEnv
from .blackjack import BlackjackEnv
from .hulhe import HULHEEnv
from .show_hand import ShowHandEnv
from .zha_jin_hua import ZhaJinHuaEnv
from .liars_dice import LiarsDiceEnv
from .in_between import InBetweenEnv
from .banker_niuniu import BankerNiuNiuEnv

GAME_REGISTRY: Dict[str, Type[BaseGameEnv]] = {
    "blackjack": BlackjackEnv,
    "hulhe": HULHEEnv,
    "show_hand": ShowHandEnv,
    "zha_jin_hua": ZhaJinHuaEnv,
    "liars_dice": LiarsDiceEnv,
    "in_between": InBetweenEnv,
    "banker_niuniu": BankerNiuNiuEnv,
}

ALL_GAMES: List[str] = [
    "blackjack",
    "in_between",
    "banker_niuniu",
    "hulhe",
    "show_hand",
    "zha_jin_hua",
    "liars_dice",
]


def make_env(game_name: str, seed: Optional[int] = None, **kwargs) -> BaseGameEnv:
    if game_name not in GAME_REGISTRY:
        raise KeyError(f"Unknown game '{game_name}'. Available: {list(GAME_REGISTRY.keys())}")
    return GAME_REGISTRY[game_name](seed=seed, **kwargs)


__all__ = [
    "BaseGameEnv",
    "BlackjackEnv",
    "HULHEEnv",
    "ShowHandEnv",
    "ZhaJinHuaEnv",
    "LiarsDiceEnv",
    "InBetweenEnv",
    "BankerNiuNiuEnv",
    "GAME_REGISTRY",
    "ALL_GAMES",
    "make_env",
]

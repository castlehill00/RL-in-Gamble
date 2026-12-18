"""Decoupled Blackjack Card-Counting Bet-Sizing Experiment (PPO-CountSizer).

Scientific Question:
  Once in-hand Basic Strategy is mastered (house edge ~ -0.33%), can an RL policy observing
  ONLY the raw 10-rank remaining-shoe density shift `obs[22:32]` (ZERO hand-crafted Hi-Lo!)
  spontaneously discover positive-True-Count bet ramping [1x, 2x, 4x, 8x, 12x] and achieve >0 EV?
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import torch

from src.envs import make_env
from src.agents import BaseAgent, BlackjackHeuristicAgent, MaskedPPOAgent
from src.evaluation.evaluator import evaluate_blackjack


class BasicStrategyPlayBetOnlyEnv:
    """Wraps authentic 6-deck S17 BlackjackEnv: RL decides ONLY bet tier [0..4]; in-hand play uses Basic Strategy."""

    def __init__(self, seed: int = 2026) -> None:
        self.env = make_env("blackjack", seed=seed)
        self.bs = BlackjackHeuristicAgent(use_hilo_spread=False)
        self.num_players = 1
        self.obs_dim = self.env.obs_dim
        self.action_dim = self.env.action_dim
        self.reward_scale = 4.0

    @property
    def done(self):
        return self.env.done

    @property
    def current_player(self):
        return self.env.current_player

    def reset(self, seed=None):
        return self.env.reset(seed=seed)

    def step(self, bet_action: int):
        st, rew, done, info = self.env.step(bet_action)
        total_rew = float(rew[0])
        # Auto-execute exact Basic Strategy for all play-phase decisions of this hand
        while (not done) and (st["obs"][1] > 0.5):
            a_play = self.bs.act(st, deterministic=True)
            st, r2, done, info = self.env.step(a_play)
            total_rew += float(r2[0])
        info["hand_settled"] = True
        return st, np.array([total_rew], dtype=np.float32), done, info


class HybridCountSizerAgent(BaseAgent):
    """Combines learned PPO bet-sizing head with exact Basic Strategy in-hand play."""

    name = "PPO-CountSizer"

    def __init__(self, ppo_agent: MaskedPPOAgent) -> None:
        self.ppo = ppo_agent
        self.bs = BlackjackHeuristicAgent(use_hilo_spread=False)

    def act(self, state, deterministic: bool = True) -> int:
        if state["obs"][0] > 0.5:
            return self.ppo.act(state, deterministic=deterministic)
        return self.bs.act(state, deterministic=True)


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    env_proto = make_env("blackjack", seed=2026)
    ppo = MaskedPPOAgent(
        obs_dim=env_proto.obs_dim,
        action_dim=env_proto.action_dim,
        hidden=128,
        lr=3e-4,
        gamma=1.0,
        ent_coef=0.04,
        reward_scale=4.0,
        device="cpu",
        seed=2040,
        name="PPO-CountSizer",
    )

    def eval_fn(ag, step):
        hybrid = HybridCountSizerAgent(ag)
        res = evaluate_blackjack(hybrid, n_shoes=300, seed=60000, deterministic=True)
        print(
            f"  [BJ-CountSizer | step={step:6d}] EV/100={res['ev_per_100']:+6.2f} "
            f"| ROI={res['roi_pct']:+5.2f}% | AvgBet={res['avg_bet']:.2f}"
        )
        return {
            "ev_per_100": res["ev_per_100"],
            "roi_pct": res["roi_pct"],
            "avg_bet": res["avg_bet"],
        }

    print("=== Training Decoupled Blackjack Card-Counting Bet-Sizer (400k hands from raw shoe density) ===")
    logs = ppo.train_env(
        env_fn=lambda: BasicStrategyPlayBetOnlyEnv(),
        total_steps=400000,
        rollout_steps=8192,
        use_opponent_pool=False,
        eval_fn=eval_fn,
        eval_interval=80000,
    )

    os.makedirs("results/models/blackjack", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    ppo.save("results/models/blackjack/PPO-CountSizer.pt")
    pd.DataFrame(logs).to_csv("results/logs/blackjack_PPO-CountSizer.csv", index=False)
    print(f"Finished PPO-CountSizer in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

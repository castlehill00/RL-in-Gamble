"""Ablation: Two-Stage Curriculum Masked-PPO on authentic 6-deck S17 Blackjack.

Motivation (directly from end-to-end training analysis):
  In end-to-end 300k PPO, bet-sizing noise (1x..12x) adds 144x reward variance while in-hand
  Basic Strategy is still converging (78.9%, ROI -1.95%). Because -1.95% + 1.5%(TC=+3) < 0,
  end-to-end PPO rationally locks onto flat 1x betting.

Two-Stage Curriculum (100% authentic BlackjackEnv, zero hand-crafted Hi-Lo shortcut):
  - Stage 1 (400k steps): Mask bet phase to 1x so play-phase Hit/Stand/Double/Split/Surrender
    learns with minimal variance and converges close to optimal 6-deck S17 Basic Strategy.
  - Stage 2 (300k steps): Unmask all 5 bet tiers [1x, 2x, 4x, 8x, 12x] and jointly fine-tune
    on raw observable remaining-rank density shift obs[22:32] to test emergent card counting.
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import torch

from src.envs import make_env
from src.agents import MaskedPPOAgent
from src.evaluation.evaluator import evaluate_blackjack


class FlatBetStage1Wrapper:
    """Curriculum Stage-1 wrapper: restricts bet choice to 1x while keeping exact 6-deck S17 play."""

    def __init__(self, seed: int = 2026) -> None:
        self.env = make_env("blackjack", seed=seed)
        self.num_players = self.env.num_players
        self.obs_dim = self.env.obs_dim
        self.action_dim = self.env.action_dim
        self.reward_scale = 1.5

    @property
    def done(self):
        return self.env.done

    @property
    def current_player(self):
        return self.env.current_player

    def _patch(self, st):
        if st["obs"][0] > 0.5:
            m = st["action_mask"].copy()
            m[1:5] = False
            st = dict(st)
            st["action_mask"] = m
        return st

    def reset(self, seed=None):
        return self._patch(self.env.reset(seed=seed))

    def step(self, action):
        st, rew, done, info = self.env.step(action)
        return self._patch(st), rew, done, info


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    env_proto = make_env("blackjack", seed=2026)

    agent = MaskedPPOAgent(
        obs_dim=env_proto.obs_dim,
        action_dim=env_proto.action_dim,
        hidden=256,
        lr=3e-4,
        gamma=1.0,
        ent_coef=0.02,
        reward_scale=1.5,
        device="cpu",
        seed=2030,
        name="PPO-Curriculum",
    )

    all_logs = []

    def eval_s1(ag, step):
        res = evaluate_blackjack(ag, n_shoes=180, seed=60000, deterministic=True)
        print(
            f"  [BJ-Curr S1 | step={step:6d}] EV/100={res['ev_per_100']:+6.2f} "
            f"| ROI={res['roi_pct']:+5.2f}% | BS_Agree={res['basic_strat_agree']:5.1f}% | AvgBet={res['avg_bet']:.2f}"
        )
        return {
            "stage": 1,
            "ev_per_100": res["ev_per_100"],
            "roi_pct": res["roi_pct"],
            "basic_strat_agree": res["basic_strat_agree"],
            "avg_bet": res["avg_bet"],
        }

    print("=== Blackjack Curriculum Stage 1 (400k steps, low-variance Play Mastery) ===")
    logs1 = agent.train_env(
        env_fn=lambda: FlatBetStage1Wrapper(),
        total_steps=400000,
        rollout_steps=4096,
        use_opponent_pool=False,
        eval_fn=eval_s1,
        eval_interval=50000,
    )
    all_logs.extend(logs1)

    # Stage 2: Unmask all 5 bet tiers [1x..12x] on authentic 6-deck shoe!
    agent.reward_scale = 4.0
    agent.ent_coef = 0.025
    for g in agent.optimizer.param_groups:
        g["lr"] = 1.2e-4

    def eval_s2(ag, step):
        res = evaluate_blackjack(ag, n_shoes=200, seed=60000, deterministic=True)
        print(
            f"  [BJ-Curr S2 | step={400000 + step:6d}] EV/100={res['ev_per_100']:+6.2f} "
            f"| ROI={res['roi_pct']:+5.2f}% | BS_Agree={res['basic_strat_agree']:5.1f}% | AvgBet={res['avg_bet']:.2f}"
        )
        return {
            "stage": 2,
            "ev_per_100": res["ev_per_100"],
            "roi_pct": res["roi_pct"],
            "basic_strat_agree": res["basic_strat_agree"],
            "avg_bet": res["avg_bet"],
        }

    print("=== Blackjack Curriculum Stage 2 (300k steps, Full 5-Tier Bet Sizing Unlocked) ===")
    logs2 = agent.train_env(
        env_fn=lambda: make_env("blackjack"),
        total_steps=300000,
        rollout_steps=4096,
        use_opponent_pool=False,
        eval_fn=eval_s2,
        eval_interval=50000,
    )
    for r in logs2:
        r["step"] = r["step"] + 400000
    all_logs.extend(logs2)

    os.makedirs("results/models/blackjack", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    agent.save("results/models/blackjack/PPO-Curriculum.pt")
    pd.DataFrame(all_logs).to_csv("results/logs/blackjack_PPO-Curriculum.csv", index=False)
    print(f"Finished Blackjack PPO-Curriculum in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

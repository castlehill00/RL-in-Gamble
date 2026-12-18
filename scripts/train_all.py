"""Master training script for all 7 zero-rule-simplification gambling games.

Trains across all applicable Method-Layer algorithms:
  - Paradigm I  (blackjack):               Masked-DQN, Masked-PPO
  - Paradigm I  (in_between):              Masked-DQN, Masked-PPO, NFSP
  - Paradigm II (banker_niuniu):           Masked-DQN, Masked-PPO, NFSP, Deep-CFR
  - Paradigm III (hulhe, show_hand,
                  zha_jin_hua, liars_dice): Masked-DQN, Masked-PPO, PPO-NaiveSP (ablation on flagship 3),
                                            NFSP, Deep-CFR

All checkpoints are saved under `results/models/{game}/{algo}.pt`
and real training logs under `results/logs/{game}_{algo}.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List
import pandas as pd
import torch

from src.envs import ALL_GAMES, make_env
from src.agents import (
    DeepCFRAgent,
    MaskedDQNAgent,
    MaskedPPOAgent,
    NFSPAgent,
    RandomAgent,
    make_heuristic_agent,
)
from src.evaluation.evaluator import evaluate_blackjack, evaluate_head_to_head


# Per-game training configurations calibrated for genuine convergence & reproducibility
TRAIN_CONFIGS: Dict[str, Dict[str, Any]] = {
    "blackjack": {
        "algos": ["Masked-DQN", "Masked-PPO"],
        "dqn_steps": 240000,
        "ppo_steps": 300000,
        "eval_interval": 30000,
        "eval_eps": 180,  # ~8,100 hands per mid-training eval
        "gamma": 1.0,     # Exact per-hand credit assignment (shoe persists across hands)
    },
    "in_between": {
        "algos": ["Masked-DQN", "Masked-PPO", "NFSP"],
        "dqn_steps": 100000,
        "ppo_steps": 140000,
        "nfsp_steps": 140000,
        "eval_interval": 20000,
        "eval_eps": 200,  # 200 full 52-card shoes (~3,400 hands)
        "gamma": 0.90,
    },
    "banker_niuniu": {
        "algos": ["Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"],
        "dqn_steps": 100000,
        "ppo_steps": 140000,
        "nfsp_steps": 140000,
        "cfr_iters": 35,
        "cfr_travs": 180,
        "eval_interval": 20000,
        "eval_eps": 1200,
        "gamma": 1.0,
    },
    "hulhe": {
        "algos": ["Masked-DQN", "Masked-PPO", "PPO-NaiveSP", "NFSP", "Deep-CFR"],
        "dqn_steps": 100000,
        "ppo_steps": 140000,
        "nfsp_steps": 140000,
        "cfr_iters": 28,
        "cfr_travs": 120,
        "eval_interval": 20000,
        "eval_eps": 600,
        "gamma": 1.0,
    },
    "show_hand": {
        "algos": ["Masked-DQN", "Masked-PPO", "NFSP", "Deep-CFR"],
        "dqn_steps": 100000,
        "ppo_steps": 140000,
        "nfsp_steps": 140000,
        "cfr_iters": 28,
        "cfr_travs": 120,
        "eval_interval": 20000,
        "eval_eps": 600,
        "gamma": 1.0,
    },
    "zha_jin_hua": {
        "algos": ["Masked-DQN", "Masked-PPO", "PPO-NaiveSP", "NFSP", "Deep-CFR"],
        "dqn_steps": 100000,
        "ppo_steps": 140000,
        "nfsp_steps": 140000,
        "cfr_iters": 30,
        "cfr_travs": 120,
        "eval_interval": 20000,
        "eval_eps": 800,
        "gamma": 1.0,
    },
    "liars_dice": {
        "algos": ["Masked-DQN", "Masked-PPO", "PPO-NaiveSP", "NFSP", "Deep-CFR"],
        "dqn_steps": 120000,
        "ppo_steps": 160000,
        "nfsp_steps": 160000,
        "cfr_iters": 30,
        "cfr_travs": 110,
        "eval_interval": 20000,
        "eval_eps": 800,
        "gamma": 1.0,
    },
}


def make_eval_fn(game_name: str, eval_eps: int):
    rand_opp = RandomAgent(seed=9901)
    heur_opp = make_heuristic_agent(game_name, seed=9902)

    if game_name == "blackjack":
        def _eval_bj(agent, step):
            res = evaluate_blackjack(agent, n_shoes=eval_eps, seed=60000, deterministic=True)
            print(
                f"  [{game_name:13s} | {agent.name:11s} | step={step:6d}] "
                f"EV/100={res['ev_per_100']:+6.2f} | ROI={res['roi_pct']:+5.2f}% "
                f"| BS_Agree={res['basic_strat_agree']:5.1f}% | AvgBet={res['avg_bet']:.2f}"
            )
            return {
                "ev_per_100": res["ev_per_100"],
                "roi_pct": res["roi_pct"],
                "basic_strat_agree": res["basic_strat_agree"],
                "avg_bet": res["avg_bet"],
            }
        return _eval_bj

    def _eval_2p(agent, step):
        r_rand = evaluate_head_to_head(game_name, agent, rand_opp, n_episodes=eval_eps, seed=60000)
        r_heur = evaluate_head_to_head(game_name, agent, heur_opp, n_episodes=eval_eps, seed=65000)
        print(
            f"  [{game_name:13s} | {agent.name:11s} | step={step:6d}] "
            f"vsRand={r_rand['mean_ev']:+6.3f} ({r_rand['win_rate']:4.1f}%) | "
            f"vsHeur={r_heur['mean_ev']:+6.3f} ({r_heur['win_rate']:4.1f}%)"
        )
        return {
            "ev_vs_rand": r_rand["mean_ev"],
            "wr_vs_rand": r_rand["win_rate"],
            "ev_vs_heur": r_heur["mean_ev"],
            "wr_vs_heur": r_heur["win_rate"],
        }

    return _eval_2p


def train_game(game_name: str, device: str = "cpu", seed: int = 2026) -> Dict[str, Any]:
    cfg = TRAIN_CONFIGS[game_name]
    env_proto = make_env(game_name, seed=seed)
    model_dir = os.path.join("results", "models", game_name)
    log_dir = os.path.join("results", "logs")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    eval_fn = make_eval_fn(game_name, cfg["eval_eps"])
    heur_anchor = make_heuristic_agent(game_name, seed=seed + 77)
    summary: Dict[str, Any] = {"game": game_name, "algos": {}}

    print(f"\n{'='*76}\nTraining Game: {game_name} ({env_proto.display_name}) on device={device}\n{'='*76}")

    for algo in cfg["algos"]:
        t0 = time.time()
        print(f"\n--> Starting {algo} on {game_name}...")
        if algo == "Masked-DQN":
            agent = MaskedDQNAgent(
                obs_dim=env_proto.obs_dim,
                action_dim=env_proto.action_dim,
                hidden=192,
                lr=1e-3,
                gamma=cfg["gamma"],
                reward_scale=env_proto.reward_scale,
                device=device,
                seed=seed + 1,
            )
            logs = agent.train_env(
                env_fn=lambda: make_env(game_name),
                total_steps=cfg["dqn_steps"],
                eval_fn=eval_fn,
                eval_interval=cfg["eval_interval"],
                opponent_agent=heur_anchor if env_proto.num_players == 2 else None,
            )
        elif algo in ("Masked-PPO", "PPO-NaiveSP"):
            use_pool = algo == "Masked-PPO"
            agent = MaskedPPOAgent(
                obs_dim=env_proto.obs_dim,
                action_dim=env_proto.action_dim,
                hidden=192,
                lr=3e-4,
                gamma=cfg["gamma"],
                ent_coef=0.02 if game_name in ("liars_dice", "blackjack") else 0.015,
                reward_scale=env_proto.reward_scale,
                device=device,
                seed=seed + (2 if use_pool else 3),
                name=algo,
            )
            logs = agent.train_env(
                env_fn=lambda: make_env(game_name),
                total_steps=cfg["ppo_steps"],
                rollout_steps=2048,
                use_opponent_pool=use_pool,
                anchor_opponent=heur_anchor if (use_pool and env_proto.num_players == 2) else None,
                eval_fn=eval_fn,
                eval_interval=cfg["eval_interval"],
            )
        elif algo == "NFSP":
            agent = NFSPAgent(
                obs_dim=env_proto.obs_dim,
                action_dim=env_proto.action_dim,
                hidden=192,
                lr_rl=1e-3,
                lr_sl=1e-3,
                gamma=cfg["gamma"],
                eta=0.20,
                reward_scale=env_proto.reward_scale,
                device=device,
                seed=seed + 4,
            )
            logs = agent.train_env(
                env_fn=lambda: make_env(game_name),
                total_steps=cfg["nfsp_steps"],
                eval_fn=eval_fn,
                eval_interval=cfg["eval_interval"],
            )
        elif algo == "Deep-CFR":
            agent = DeepCFRAgent(
                obs_dim=env_proto.obs_dim,
                action_dim=env_proto.action_dim,
                hidden=192,
                lr=1e-3,
                reward_scale=env_proto.reward_scale,
                max_branch_expand=6 if game_name != "liars_dice" else 7,
                max_full_expand_depth=3 if game_name in ("banker_niuniu", "hulhe") else 2,
                device=device,
                seed=seed + 5,
            )
            logs = agent.train_env(
                env_fn=lambda: make_env(game_name),
                n_iterations=cfg["cfr_iters"],
                traversals_per_iter=cfg["cfr_travs"],
                adv_train_steps=180,
                strat_train_steps=700,
                eval_fn=eval_fn,
                eval_every=max(1, cfg["cfr_iters"] // 6),
            )
        else:
            raise ValueError(f"Unknown algo {algo}")

        elapsed = time.time() - t0
        ckpt_path = os.path.join(model_dir, f"{algo}.pt")
        agent.save(ckpt_path)
        log_path = os.path.join(log_dir, f"{game_name}_{algo}.csv")
        pd.DataFrame(logs).to_csv(log_path, index=False)
        summary["algos"][algo] = {
            "elapsed_sec": round(elapsed, 2),
            "ckpt_path": ckpt_path,
            "log_path": log_path,
            "final_metrics": logs[-1] if logs else {},
        }
        print(f"    Finished {algo} on {game_name} in {elapsed:.1f}s -> saved to {ckpt_path}")

    with open(os.path.join(log_dir, f"train_summary_{game_name}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=ALL_GAMES, choices=ALL_GAMES)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    t_all = time.time()
    for g in args.games:
        train_game(g, device=device, seed=args.seed)
    print(f"\nAll requested games ({args.games}) trained in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()

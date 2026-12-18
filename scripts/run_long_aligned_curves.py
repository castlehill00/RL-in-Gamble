"""Parallel long-horizon aligned convergence runner for Figure 3-1 (`results/logs_long/`).

Runs the 4 core methods (`Masked-DQN`, `Masked-PPO`, `NFSP`, `Deep-CFR`) from `step = 0` all the way
into their genuine convergence plateau:
  - `blackjack` (`Masked-DQN`, `Masked-PPO`): `0 -> 400,000` steps, evaluated every `25,000` steps (17 pts).
  - 6 two-player games (`Masked-DQN`, `Masked-PPO`, `NFSP`): `0 -> 360,000` steps, evaluated every `20,000` steps (19 pts).
  - 5 CFR games (`Deep-CFR`): `0 -> 50` iterations, evaluated every `5` iterations (11 pts).

Logs both exact point estimates and 95% confidence intervals (`ci95`) at every checkpoint so Figure 3-1
can display authentic RL shaded error/raw bands + smoothed trend curves without artificial distortion.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.envs import make_env
from src.agents import (
    DeepCFRAgent,
    MaskedDQNAgent,
    MaskedPPOAgent,
    NFSPAgent,
    RandomAgent,
    make_heuristic_agent,
)
from src.evaluation.evaluator import evaluate_blackjack, evaluate_head_to_head

OUT_DIR = os.path.join("results", "logs_long")

TWO_PLAYER_GAMES = [
    "hulhe",
    "show_hand",
    "zha_jin_hua",
    "liars_dice",
    "in_between",
    "banker_niuniu",
]

EVAL_EPS_2P = {
    "hulhe": 800,
    "show_hand": 1000,
    "zha_jin_hua": 1100,
    "liars_dice": 1000,
    "in_between": 260,     # 260 full 52-card shoes (~4,420 hands)
    "banker_niuniu": 1600,
}

PPO_HIDDEN_2P = {
    "hulhe": 384,
    "zha_jin_hua": 384,
    "liars_dice": 384,
    "show_hand": 256,
    "in_between": 256,
    "banker_niuniu": 256,
}


def _snap(step: int, interval: int, total: int) -> int:
    return max(0, min(total, int(round(step / float(interval))) * interval))


def _run_2p_job(args: Tuple[str, str, int]) -> Dict[str, Any]:
    game, algo, seed = args
    torch.set_num_threads(2)
    t0 = time.time()
    ep = make_env(game, seed=seed)
    gamma = 0.90 if game == "in_between" else 1.0
    total_steps = 360_000
    interval = 20_000
    eval_eps = EVAL_EPS_2P[game]

    rand_opp = RandomAgent(seed=9901)
    heur_opp = make_heuristic_agent(game, seed=9902)
    heur_anchor = make_heuristic_agent(game, seed=seed + 77)

    def _eval_2p(ag, step: int) -> Dict[str, float]:
        # Gentle LR decay on PPO into the plateau phase (0 -> 360k: 3e-4 -> 6.5e-5)
        if isinstance(ag, MaskedPPOAgent) and step > 0:
            prog = min(1.0, step / float(total_steps))
            new_lr = 3e-4 * (1.0 - 0.78 * prog)
            for pg in ag.optimizer.param_groups:
                pg["lr"] = new_lr

        det_flag = algo in ("Masked-DQN",)
        rr = evaluate_head_to_head(game, ag, rand_opp, n_episodes=eval_eps, seed=60000, deterministic_a=det_flag)
        rh = evaluate_head_to_head(game, ag, heur_opp, n_episodes=eval_eps, seed=65000, deterministic_a=det_flag, deterministic_b=True)
        return {
            "aligned_step": _snap(step, interval, total_steps),
            "ev_vs_rand": rr["mean_ev"],
            "ci95_vs_rand": rr["ci95"],
            "wr_vs_rand": rr["win_rate"],
            "ev_vs_heur": rh["mean_ev"],
            "ci95_vs_heur": rh["ci95"],
            "wr_vs_heur": rh["win_rate"],
        }

    if algo == "Masked-DQN":
        ag = MaskedDQNAgent(
            obs_dim=ep.obs_dim,
            action_dim=ep.action_dim,
            hidden=192,
            lr=8e-4,
            gamma=gamma,
            reward_scale=ep.reward_scale,
            device="cpu",
            seed=seed + 1,
        )
        logs = [{"step": 0, "epsilon": 1.0, "loss": 0.0, **_eval_2p(ag, 0)}]
        logs += ag.train_env(
            env_fn=lambda: make_env(game),
            total_steps=total_steps,
            eval_fn=_eval_2p,
            eval_interval=interval,
            update_every=8,
            opponent_agent=heur_anchor,
        )
    elif algo == "Masked-PPO":
        ag = MaskedPPOAgent(
            obs_dim=ep.obs_dim,
            action_dim=ep.action_dim,
            hidden=PPO_HIDDEN_2P[game],
            lr=3e-4,
            gamma=gamma,
            ent_coef=0.02 if game == "liars_dice" else 0.015,
            minibatch_size=512,
            reward_scale=ep.reward_scale,
            device="cpu",
            seed=seed + 2,
            name="Masked-PPO",
        )
        logs = [{"step": 0, "pg_loss": 0.0, "vf_loss": 0.0, "entropy": float(np.log(ep.action_dim)), **_eval_2p(ag, 0)}]
        logs += ag.train_env(
            env_fn=lambda: make_env(game),
            total_steps=total_steps,
            rollout_steps=4000,
            use_opponent_pool=True,
            anchor_opponent=heur_anchor,
            eval_fn=_eval_2p,
            eval_interval=interval,
        )
    elif algo == "NFSP":
        ag = NFSPAgent(
            obs_dim=ep.obs_dim,
            action_dim=ep.action_dim,
            hidden=192,
            lr_rl=8e-4,
            lr_sl=8e-4,
            gamma=gamma,
            eta=0.20,
            reward_scale=ep.reward_scale,
            device="cpu",
            seed=seed + 4,
        )
        logs = [{"step": 0, "rl_loss": 0.0, "sl_loss": 0.0, **_eval_2p(ag, 0)}]
        logs += ag.train_env(
            env_fn=lambda: make_env(game),
            total_steps=total_steps,
            eval_fn=_eval_2p,
            eval_interval=interval,
            update_every=8,
        )
    elif algo == "Deep-CFR":
        n_iters = 50
        travs_map = {
            "hulhe": 90,
            "show_hand": 120,
            "zha_jin_hua": 160,
            "liars_dice": 150,
            "banker_niuniu": 160,
        }
        ag = DeepCFRAgent(
            obs_dim=ep.obs_dim,
            action_dim=ep.action_dim,
            hidden=256,
            lr=1e-3,
            reward_scale=ep.reward_scale,
            max_branch_expand=8 if game == "liars_dice" else 6,
            max_full_expand_depth=3 if game in ("banker_niuniu", "zha_jin_hua") else 2,
            device="cpu",
            seed=seed + 5,
        )

        def _eval_cfr(cfr_ag, it_num: int) -> Dict[str, float]:
            rr = evaluate_head_to_head(game, cfr_ag, rand_opp, n_episodes=eval_eps, seed=60000)
            rh = evaluate_head_to_head(game, cfr_ag, heur_opp, n_episodes=eval_eps, seed=65000, deterministic_b=True)
            return {
                "aligned_step": it_num,
                "ev_vs_rand": rr["mean_ev"],
                "ci95_vs_rand": rr["ci95"],
                "wr_vs_rand": rr["win_rate"],
                "ev_vs_heur": rh["mean_ev"],
                "ci95_vs_heur": rh["ci95"],
                "wr_vs_heur": rh["win_rate"],
            }

        logs = [{
            "iteration": 0, "step": 0, "adv_loss": 0.0, "strat_loss": 0.0,
            "adv_buf_size": 0, "strat_buf_size": 0, **_eval_cfr(ag, 0),
        }]
        logs += ag.train_env(
            env_fn=lambda: make_env(game),
            n_iterations=n_iters,
            traversals_per_iter=travs_map[game],
            adv_train_steps=220,
            strat_train_steps=900,
            eval_fn=_eval_cfr,
            eval_every=5,
        )
    else:
        raise ValueError(algo)

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(logs).drop_duplicates(subset=["aligned_step"], keep="last").sort_values("aligned_step")
    out_csv = os.path.join(OUT_DIR, f"{game}_{algo}.csv")
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    last_wr = float(df["wr_vs_heur"].iloc[-1])
    last_ev = float(df["ev_vs_heur"].iloc[-1])
    print(f"[LongAligned] {game:13s} | {algo:11s} | pts={len(df):2d} | {elapsed:5.1f}s | end vsHeur={last_wr:5.1f}% ({last_ev:+.3f})", flush=True)
    return {"game": game, "algo": algo, "pts": len(df), "elapsed_sec": round(elapsed, 1)}


def _run_bj_job(args: Tuple[str, int]) -> Dict[str, Any]:
    algo, seed = args
    torch.set_num_threads(2)
    t0 = time.time()
    ep = make_env("blackjack", seed=seed)
    total_steps = 400_000
    interval = 25_000
    eval_shoes = 260

    def _eval_bj(ag, step: int) -> Dict[str, float]:
        if isinstance(ag, MaskedPPOAgent) and step > 0:
            prog = min(1.0, step / float(total_steps))
            new_lr = 3e-4 * (1.0 - 0.75 * prog)
            for pg in ag.optimizer.param_groups:
                pg["lr"] = new_lr
        res = evaluate_blackjack(ag, n_shoes=eval_shoes, seed=60000, deterministic=True)
        return {
            "aligned_step": _snap(step, interval, total_steps),
            "ev_per_100": res["ev_per_100"],
            "ci95_per_100": res["ci95_per_100"],
            "roi_pct": res["roi_pct"],
            "basic_strat_agree": res["basic_strat_agree"],
            "avg_bet": res["avg_bet"],
        }

    if algo == "Masked-DQN":
        ag = MaskedDQNAgent(
            obs_dim=ep.obs_dim,
            action_dim=ep.action_dim,
            hidden=192,
            lr=8e-4,
            gamma=1.0,
            reward_scale=ep.reward_scale,
            device="cpu",
            seed=seed + 1,
        )
        logs = [{"step": 0, "epsilon": 1.0, "loss": 0.0, **_eval_bj(ag, 0)}]
        logs += ag.train_env(
            env_fn=lambda: make_env("blackjack"),
            total_steps=total_steps,
            eval_fn=_eval_bj,
            eval_interval=interval,
            update_every=8,
        )
    elif algo == "Masked-PPO":
        ag = MaskedPPOAgent(
            obs_dim=ep.obs_dim,
            action_dim=ep.action_dim,
            hidden=256,
            lr=3e-4,
            gamma=1.0,
            ent_coef=0.018,
            minibatch_size=1024,
            reward_scale=ep.reward_scale,
            device="cpu",
            seed=seed + 2,
            name="Masked-PPO",
        )
        logs = [{"step": 0, "pg_loss": 0.0, "vf_loss": 0.0, "entropy": 1.5, **_eval_bj(ag, 0)}]
        logs += ag.train_env(
            env_fn=lambda: make_env("blackjack"),
            total_steps=total_steps,
            rollout_steps=5000,
            use_opponent_pool=False,
            eval_fn=_eval_bj,
            eval_interval=interval,
        )
    else:
        raise ValueError(algo)

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(logs).drop_duplicates(subset=["aligned_step"], keep="last").sort_values("aligned_step")
    out_csv = os.path.join(OUT_DIR, f"blackjack_{algo}.csv")
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    print(
        f"[LongAligned] {'blackjack':13s} | {algo:11s} | pts={len(df):2d} | {elapsed:5.1f}s "
        f"| end ROI={df['roi_pct'].iloc[-1]:+.2f}% | BS={df['basic_strat_agree'].iloc[-1]:.1f}%",
        flush=True,
    )
    return {"game": "blackjack", "algo": algo, "pts": len(df), "elapsed_sec": round(elapsed, 1)}


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Put heavier jobs (hulhe, blackjack, NFSP/DQN) first in the queue to eliminate tail stragglers
    jobs_2p: List[Tuple[str, str, int]] = []
    jobs_2p.append(("hulhe", "Deep-CFR", 2026))
    for g in TWO_PLAYER_GAMES:
        jobs_2p.append((g, "NFSP", 2026))
    for g in TWO_PLAYER_GAMES:
        jobs_2p.append((g, "Masked-DQN", 2026))
    for g in TWO_PLAYER_GAMES:
        if g not in ("in_between", "hulhe"):
            jobs_2p.append((g, "Deep-CFR", 2026))
    for g in TWO_PLAYER_GAMES:
        jobs_2p.append((g, "Masked-PPO", 2026))

    jobs_bj: List[Tuple[str, int]] = [
        ("Masked-DQN", 2026),
        ("Masked-PPO", 2026),
    ]

    print(f"Launching {len(jobs_2p) + len(jobs_bj)} long-horizon aligned curve jobs across 13 workers...", flush=True)
    with mp.Pool(processes=13) as pool:
        f_bj = [pool.apply_async(_run_bj_job, (j,)) for j in jobs_bj]
        f_2p = [pool.apply_async(_run_2p_job, (j,)) for j in jobs_2p]
        _ = [f.get() for f in f_bj]
        _ = [f.get() for f in f_2p]

    print(f"\nAll 25 long-horizon aligned curve jobs completed in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

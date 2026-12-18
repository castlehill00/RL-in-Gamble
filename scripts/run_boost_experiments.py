"""Targeted deeper-budget RL & Deep-CFR experiments to probe convergence ceiling vs Heuristic & BR-PPO.

IMPORTANT:
  - Uses 100% unmodified `src/envs/` environments (zero rule changes, zero observation shortcuts).
  - Saves all checkpoints and JSON results strictly under `results/boosted/` (does NOT overwrite
    `results/models/` or modify the Word report).
  - Evaluates on the EXACT same test seeds (`seed=80000`, `1,200` shoes for Blackjack;
    `CROSSPLAY_EPISODES` duplicate-seat hands + full `BR_STEPS` BR-PPO exploitability for 2P games)
    and directly plays head-to-head against the existing `results/models/` checkpoints.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch

from src.envs import make_env
from src.agents import (
    BlackjackHeuristicAgent,
    DeepCFRAgent,
    MaskedPPOAgent,
    RandomAgent,
    make_heuristic_agent,
)
from src.evaluation.evaluator import evaluate_blackjack, evaluate_head_to_head
from scripts.train_bj_betsizer import BasicStrategyPlayBetOnlyEnv, HybridCountSizerAgent
from scripts.train_bj_curriculum import FlatBetStage1Wrapper

OUT_DIR = os.path.join("results", "boosted")
EVAL_SEED = 80000

CROSSPLAY_EPISODES = {
    "in_between": 500,
    "banker_niuniu": 4000,
    "hulhe": 2000,
    "zha_jin_hua": 3000,
    "liars_dice": 3000,
}

BR_STEPS = {
    "in_between": 50000,
    "banker_niuniu": 60000,
    "hulhe": 60000,
    "zha_jin_hua": 60000,
    "liars_dice": 70000,
}


def _eval_br_exploitability(game: str, target_agent, seed: int = 90000) -> Dict[str, float]:
    """Run exact `evaluate_and_explain.py` BR-PPO exploitability protocol."""
    ep = make_env(game, seed=seed)
    br = MaskedPPOAgent(
        obs_dim=ep.obs_dim,
        action_dim=ep.action_dim,
        hidden=192,
        lr=3e-4,
        gamma=0.90 if game == "in_between" else 1.0,
        ent_coef=0.015,
        reward_scale=ep.reward_scale,
        device="cpu",
        seed=seed,
        name="BR-PPO",
    )
    br.train_env(
        env_fn=lambda: make_env(game),
        total_steps=BR_STEPS[game],
        rollout_steps=2048,
        use_opponent_pool=False,
        br_opponent=target_agent,
        eval_fn=None,
        eval_interval=BR_STEPS[game] + 1,
    )
    eval_eps = min(2000, CROSSPLAY_EPISODES[game])
    h2h = evaluate_head_to_head(game, br, target_agent, n_episodes=eval_eps, seed=seed + 500)
    return {
        "exploitability_ev": round(max(0.0, float(h2h["mean_ev"])), 4),
        "raw_br_ev": round(float(h2h["mean_ev"]), 4),
        "ci95": round(float(h2h["ci95"]), 4),
        "br_winrate": round(float(h2h["win_rate"]), 2),
    }


def _job_bj_countsizer(seed: int = 3026) -> Dict[str, Any]:
    """High-SNR large-batch PPO-CountSizer (1.2M hands, low entropy, zero hand-crafted Hi-Lo)."""
    torch.set_num_threads(3)
    t0 = time.time()
    ep = make_env("blackjack", seed=seed)
    ppo = MaskedPPOAgent(
        obs_dim=ep.obs_dim,
        action_dim=ep.action_dim,
        hidden=192,
        lr=2.5e-4,
        gamma=1.0,
        ent_coef=0.006,
        minibatch_size=4096,
        ppo_epochs=4,
        reward_scale=4.0,
        device="cpu",
        seed=seed,
        name="PPO-CountSizer-Boost",
    )

    best_roi = -999.0
    best_state = None

    def _mid_eval(ag, step):
        nonlocal best_roi, best_state
        # Validation on separate val seed (55000) so test seed (80000) stays strictly held-out!
        val_res = evaluate_blackjack(HybridCountSizerAgent(ag), n_shoes=250, seed=55000, deterministic=True)
        if val_res["roi_pct"] > best_roi:
            best_roi = val_res["roi_pct"]
            best_state = copy.deepcopy(ag.net.state_dict())
        return {"val_roi": val_res["roi_pct"], "val_ev100": val_res["ev_per_100"], "avg_bet": val_res["avg_bet"]}

    # Stage 1: 700k hands @ lr=2.5e-4
    ppo.train_env(
        env_fn=lambda: BasicStrategyPlayBetOnlyEnv(),
        total_steps=700_000,
        rollout_steps=16384,
        use_opponent_pool=False,
        eval_fn=_mid_eval,
        eval_interval=350_000,
    )
    # Stage 2: 350k hands fine-tune @ lr=7e-5, ent_coef=0.0015
    ppo.ent_coef = 0.0015
    for g in ppo.optimizer.param_groups:
        g["lr"] = 7e-5
    ppo.train_env(
        env_fn=lambda: BasicStrategyPlayBetOnlyEnv(),
        total_steps=350_000,
        rollout_steps=16384,
        use_opponent_pool=False,
        eval_fn=_mid_eval,
        eval_interval=175_000,
    )

    if best_state is not None:
        ppo.net.load_state_dict(best_state)
        ppo.net.eval()

    os.makedirs(OUT_DIR, exist_ok=True)
    ppo.save(os.path.join(OUT_DIR, "blackjack_PPO-CountSizer.pt"))

    hybrid = HybridCountSizerAgent(ppo)
    test_res = evaluate_blackjack(hybrid, n_shoes=1200, seed=EVAL_SEED, deterministic=True)

    # Also record True Count bet ramp on test seed
    env = make_env("blackjack", seed=EVAL_SEED)
    tc_bets = {b: [] for b in range(-4, 7)}
    for i in range(400):
        st = env.reset(seed=EVAL_SEED + i)
        while not env.done:
            if st["obs"][0] > 0.5:
                tc_b = int(np.clip(round(st["info"]["true_count"]), -4, 6))
                a = hybrid.act(st, deterministic=True)
                bet_val = [1.0, 2.0, 4.0, 8.0, 12.0][a]
                tc_bets[tc_b].append(bet_val)
            else:
                a = hybrid.act(st, deterministic=True)
            st, _, _, _ = env.step(a)
    tc_ramp = {str(k): round(float(np.mean(v)), 2) if v else 1.0 for k, v in tc_bets.items()}

    elapsed = time.time() - t0
    print(
        f"[Boost BJ-CountSizer] {elapsed:.1f}s | EV/100={test_res['ev_per_100']:+.2f} +- {test_res['ci95_per_100']:.2f} "
        f"| ROI={test_res['roi_pct']:+.2f}% | AvgBet={test_res['avg_bet']:.2f} | Ramp={tc_ramp}"
    )
    return {
        "job": "blackjack_PPO-CountSizer",
        "elapsed_sec": round(elapsed, 1),
        "metrics": test_res,
        "tc_ramp": tc_ramp,
    }


def _job_bj_curriculum(seed: int = 3030) -> Dict[str, Any]:
    """Deeper Stage-1 play mastery (1.2M steps) + low-noise Stage-2 joint play+bet (400k steps)."""
    torch.set_num_threads(3)
    t0 = time.time()
    ep = make_env("blackjack", seed=seed)
    ag = MaskedPPOAgent(
        obs_dim=ep.obs_dim,
        action_dim=ep.action_dim,
        hidden=256,
        lr=3e-4,
        gamma=1.0,
        ent_coef=0.012,
        minibatch_size=1024,
        ppo_epochs=4,
        reward_scale=1.5,
        device="cpu",
        seed=seed,
        name="PPO-Curriculum-Boost",
    )

    # Stage 1a: 800k steps @ lr=3e-4
    ag.train_env(
        env_fn=lambda: FlatBetStage1Wrapper(),
        total_steps=800_000,
        rollout_steps=8192,
        use_opponent_pool=False,
        eval_fn=None,
        eval_interval=800_001,
    )
    # Stage 1b: 400k steps @ lr=8e-5, ent=0.003 for sharp rare-cell (Split/Soft-Double) boundaries
    ag.ent_coef = 0.003
    for g in ag.optimizer.param_groups:
        g["lr"] = 8e-5
    ag.train_env(
        env_fn=lambda: FlatBetStage1Wrapper(),
        total_steps=400_000,
        rollout_steps=8192,
        use_opponent_pool=False,
        eval_fn=None,
        eval_interval=400_001,
    )

    s1_res = evaluate_blackjack(ag, n_shoes=1200, seed=EVAL_SEED, deterministic=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    ag.save(os.path.join(OUT_DIR, "blackjack_PPO-Curriculum-S1.pt"))

    # Stage 2: Unmask 5 bet tiers with large batch (minibatch 4096, rollout 16384)
    ag.reward_scale = 4.0
    ag.ent_coef = 0.004
    ag.minibatch_size = 4096
    for g in ag.optimizer.param_groups:
        g["lr"] = 6e-5
    ag.train_env(
        env_fn=lambda: make_env("blackjack"),
        total_steps=400_000,
        rollout_steps=16384,
        use_opponent_pool=False,
        eval_fn=None,
        eval_interval=400_001,
    )
    s2_res = evaluate_blackjack(ag, n_shoes=1200, seed=EVAL_SEED, deterministic=True)
    ag.save(os.path.join(OUT_DIR, "blackjack_PPO-Curriculum-S2.pt"))

    elapsed = time.time() - t0
    print(
        f"[Boost BJ-Curriculum] {elapsed:.1f}s | S1: BS={s1_res['basic_strat_agree']:.1f}%, ROI={s1_res['roi_pct']:+.2f}% "
        f"| S2: BS={s2_res['basic_strat_agree']:.1f}%, ROI={s2_res['roi_pct']:+.2f}%, EV/100={s2_res['ev_per_100']:+.2f}, Bet={s2_res['avg_bet']:.2f}"
    )
    return {
        "job": "blackjack_PPO-Curriculum",
        "elapsed_sec": round(elapsed, 1),
        "stage1_metrics": s1_res,
        "stage2_metrics": s2_res,
    }


def _job_2p_ppo(args: Tuple[str, int, int, int]) -> Dict[str, Any]:
    """Deeper Masked-PPO with larger hidden width, larger rollout/minibatch, and LR fine-tuning."""
    game, hidden, total_steps, seed = args
    torch.set_num_threads(3)
    t0 = time.time()
    ep = make_env(game, seed=seed)
    gamma = 0.90 if game == "in_between" else 1.0
    heur_anchor = make_heuristic_agent(game, seed=seed + 77)

    ag = MaskedPPOAgent(
        obs_dim=ep.obs_dim,
        action_dim=ep.action_dim,
        hidden=hidden,
        lr=3e-4,
        gamma=gamma,
        ent_coef=0.016 if game == "liars_dice" else 0.014,
        minibatch_size=512,
        ppo_epochs=4,
        reward_scale=ep.reward_scale,
        device="cpu",
        seed=seed,
        name=f"Masked-PPO-Boost-{game}",
    )

    s1 = int(total_steps * 0.72)
    s2 = total_steps - s1
    ag.train_env(
        env_fn=lambda: make_env(game),
        total_steps=s1,
        rollout_steps=4096,
        use_opponent_pool=True,
        anchor_opponent=heur_anchor,
        eval_fn=None,
        eval_interval=s1 + 1,
    )
    ag.ent_coef = 0.006
    for g in ag.optimizer.param_groups:
        g["lr"] = 1e-4
    ag.train_env(
        env_fn=lambda: make_env(game),
        total_steps=s2,
        rollout_steps=4096,
        use_opponent_pool=True,
        anchor_opponent=heur_anchor,
        eval_fn=None,
        eval_interval=s2 + 1,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    ag.save(os.path.join(OUT_DIR, f"{game}_Masked-PPO.pt"))

    n_eps = CROSSPLAY_EPISODES[game]
    rand_opp = RandomAgent(seed=EVAL_SEED + 1)
    heur_opp = make_heuristic_agent(game, seed=EVAL_SEED + 2)
    vs_rand = evaluate_head_to_head(game, ag, rand_opp, n_episodes=n_eps, seed=EVAL_SEED)
    vs_heur = evaluate_head_to_head(game, ag, heur_opp, n_episodes=n_eps, seed=EVAL_SEED)

    # Direct head-to-head against current saved checkpoint
    old_ckpt = os.path.join("results", "models", game, "Masked-PPO.pt")
    vs_old = {}
    if os.path.exists(old_ckpt):
        old_ag = MaskedPPOAgent(ep.obs_dim, ep.action_dim, hidden=192, reward_scale=ep.reward_scale)
        old_ag.load(old_ckpt)
        vs_old = evaluate_head_to_head(game, ag, old_ag, n_episodes=n_eps, seed=EVAL_SEED + 3000)

    br_res = _eval_br_exploitability(game, ag, seed=EVAL_SEED + 10000)
    elapsed = time.time() - t0
    print(
        f"[Boost PPO {game:13s}] {elapsed:.1f}s | vsHeur EV={vs_heur['mean_ev']:+.3f} (WR={vs_heur['win_rate']:.1f}%) "
        f"| vsOld WR={vs_old.get('win_rate', 0):.1f}% (EV={vs_old.get('mean_ev', 0):+.3f}) "
        f"| BR_Expl={br_res['exploitability_ev']:.3f}"
    )
    return {
        "job": f"{game}_Masked-PPO",
        "game": game,
        "hidden": hidden,
        "steps": total_steps,
        "elapsed_sec": round(elapsed, 1),
        "vs_heur": vs_heur,
        "vs_rand": vs_rand,
        "vs_old_ppo": vs_old,
        "br": br_res,
    }


def _job_2p_cfr(args: Tuple[str, int, int, int]) -> Dict[str, Any]:
    """Deeper External-Sampling Linear Deep-CFR (more iterations, traversals, and network steps)."""
    game, n_iters, travs, seed = args
    torch.set_num_threads(3)
    t0 = time.time()
    ep = make_env(game, seed=seed)
    ag = DeepCFRAgent(
        obs_dim=ep.obs_dim,
        action_dim=ep.action_dim,
        hidden=256,
        lr=1e-3,
        reward_scale=ep.reward_scale,
        max_branch_expand=9 if game == "liars_dice" else 7,
        max_full_expand_depth=2 if game == "hulhe" else 3,
        device="cpu",
        seed=seed,
    )
    ag.train_env(
        env_fn=lambda: make_env(game),
        n_iterations=n_iters,
        traversals_per_iter=travs,
        adv_train_steps=300,
        strat_train_steps=1400,
        eval_fn=None,
        eval_every=n_iters + 1,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    ag.save(os.path.join(OUT_DIR, f"{game}_Deep-CFR.pt"))

    n_eps = CROSSPLAY_EPISODES[game]
    rand_opp = RandomAgent(seed=EVAL_SEED + 1)
    heur_opp = make_heuristic_agent(game, seed=EVAL_SEED + 2)
    vs_rand = evaluate_head_to_head(game, ag, rand_opp, n_episodes=n_eps, seed=EVAL_SEED)
    vs_heur = evaluate_head_to_head(game, ag, heur_opp, n_episodes=n_eps, seed=EVAL_SEED)

    old_ckpt = os.path.join("results", "models", game, "Deep-CFR.pt")
    vs_old = {}
    if os.path.exists(old_ckpt):
        old_ag = DeepCFRAgent(ep.obs_dim, ep.action_dim, hidden=192, reward_scale=ep.reward_scale)
        old_ag.load(old_ckpt)
        vs_old = evaluate_head_to_head(game, ag, old_ag, n_episodes=n_eps, seed=EVAL_SEED + 3000)

    br_res = _eval_br_exploitability(game, ag, seed=EVAL_SEED + 10000)
    elapsed = time.time() - t0
    print(
        f"[Boost CFR {game:13s}] {elapsed:.1f}s | vsHeur EV={vs_heur['mean_ev']:+.3f} (WR={vs_heur['win_rate']:.1f}%) "
        f"| vsOld WR={vs_old.get('win_rate', 0):.1f}% (EV={vs_old.get('mean_ev', 0):+.3f}) "
        f"| BR_Expl={br_res['exploitability_ev']:.3f}"
    )
    return {
        "job": f"{game}_Deep-CFR",
        "game": game,
        "iters": n_iters,
        "travs_per_iter": travs,
        "elapsed_sec": round(elapsed, 1),
        "vs_heur": vs_heur,
        "vs_rand": vs_rand,
        "vs_old_cfr": vs_old,
        "br": br_res,
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    ppo_jobs = [
        ("hulhe", 384, 480_000, 3101),
        ("zha_jin_hua", 384, 450_000, 3102),
        ("liars_dice", 384, 450_000, 3103),
        ("in_between", 256, 420_000, 3104),
        ("banker_niuniu", 256, 400_000, 3105),
    ]
    cfr_jobs = [
        ("hulhe", 42, 130, 3201),
        ("zha_jin_hua", 55, 200, 3202),
        ("liars_dice", 55, 180, 3203),
    ]

    print(f"Launching 10 deeper-budget jobs in parallel across 10 workers (output -> {OUT_DIR})...", flush=True)
    with mp.Pool(processes=10) as pool:
        f_cs = pool.apply_async(_job_bj_countsizer, (3026,))
        f_cu = pool.apply_async(_job_bj_curriculum, (3030,))
        f_ppo = [pool.apply_async(_job_2p_ppo, (j,)) for j in ppo_jobs]
        f_cfr = [pool.apply_async(_job_2p_cfr, (j,)) for j in cfr_jobs]

        results = [f_cs.get(), f_cu.get()] + [f.get() for f in f_ppo] + [f.get() for f in f_cfr]

    out_json = os.path.join(OUT_DIR, "boost_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"elapsed_total_sec": round(time.time() - t0, 1), "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\nAll 9 boost experiments finished in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()

"""Parallel runner for step-aligned dense training curves and controlled factor sweeps.

Generates two clean, 100% empirical datasets without overwriting primary Arena checkpoints:
1. `results/logs_aligned/{game}_{algo}.csv`:
   - 6 two-player games (`120,000` steps, evaluated at exact 13-point grid `0, 10k, ..., 120k`;
     `Deep-CFR` evaluated at exact 7-point grid `iter = 0, 5, 10, 15, 20, 25, 30`).
   - `blackjack` (`240,000` steps, evaluated at exact 13-point grid `0, 20k, ..., 240k` across
     `Masked-DQN`, `Masked-PPO`, `PPO-Curriculum`, and `PPO-CountSizer`).
2. `results/ablations/controlled_sweeps.json` & `.csv` + per-run logs `results/ablations/logs/`:
   - Experiment A (Network Scale): `hidden in {64, 192, 384}` on `zha_jin_hua` & `liars_dice`.
   - Experiment B (Entropy Regularization): `ent_coef in {0.0, 0.015, 0.08}` on `zha_jin_hua` & `liars_dice`.
   Includes parameter count, runtime, 13-point training curves, 2,000-ep duplicate-seat evaluation,
   and BR-PPO exploitability probe.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.envs import make_env
from src.agents import (
    BlackjackHeuristicAgent,
    DeepCFRAgent,
    MaskedDQNAgent,
    MaskedPPOAgent,
    NFSPAgent,
    RandomAgent,
    make_heuristic_agent,
)
from src.evaluation.evaluator import evaluate_blackjack, evaluate_head_to_head
from scripts.train_bj_betsizer import BasicStrategyPlayBetOnlyEnv, HybridCountSizerAgent
from scripts.train_bj_curriculum import FlatBetStage1Wrapper


TWO_PLAYER_GAMES = [
    "hulhe",
    "show_hand",
    "zha_jin_hua",
    "liars_dice",
    "in_between",
    "banker_niuniu",
]

EVAL_EPS_2P = {
    "hulhe": 700,
    "show_hand": 700,
    "zha_jin_hua": 900,
    "liars_dice": 800,
    "in_between": 220,     # 220 full 52-card shoes (~3,740 hands)
    "banker_niuniu": 1200,
}


def _snap_step(step: int, interval: int, total: int) -> int:
    snapped = int(round(step / float(interval))) * interval
    return max(0, min(total, snapped))


def _make_2p_eval(game: str, eval_eps: int, interval: int, total: int):
    rand_opp = RandomAgent(seed=9901)
    heur_opp = make_heuristic_agent(game, seed=9902)

    def _fn(agent, step: int) -> Dict[str, float]:
        r_rand = evaluate_head_to_head(game, agent, rand_opp, n_episodes=eval_eps, seed=60000)
        r_heur = evaluate_head_to_head(game, agent, heur_opp, n_episodes=eval_eps, seed=65000)
        return {
            "aligned_step": _snap_step(step, interval, total),
            "ev_vs_rand": r_rand["mean_ev"],
            "wr_vs_rand": r_rand["win_rate"],
            "ev_vs_heur": r_heur["mean_ev"],
            "wr_vs_heur": r_heur["win_rate"],
        }

    return _fn


def _run_aligned_2p_job(args: Tuple[str, str, int]) -> Dict[str, Any]:
    game, algo, seed = args
    torch.set_num_threads(2)
    t0 = time.time()
    env_proto = make_env(game, seed=seed)
    gamma = 0.90 if game == "in_between" else 1.0
    total_steps = 120_000
    interval = 10_000
    eval_eps = EVAL_EPS_2P[game]
    eval_fn = _make_2p_eval(game, eval_eps, interval, total_steps)
    heur_anchor = make_heuristic_agent(game, seed=seed + 77)

    if algo == "Masked-DQN":
        agent = MaskedDQNAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr=1e-3,
            gamma=gamma,
            reward_scale=env_proto.reward_scale,
            device="cpu",
            seed=seed + 1,
        )
        init_rec = {"step": 0, "epsilon": 1.0, "loss": 0.0, **eval_fn(agent, 0)}
        logs = [init_rec] + agent.train_env(
            env_fn=lambda: make_env(game),
            total_steps=total_steps,
            eval_fn=eval_fn,
            eval_interval=interval,
            opponent_agent=heur_anchor,
        )
    elif algo in ("Masked-PPO", "PPO-NaiveSP"):
        use_pool = algo == "Masked-PPO"
        agent = MaskedPPOAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr=3e-4,
            gamma=gamma,
            ent_coef=0.02 if game == "liars_dice" else 0.015,
            reward_scale=env_proto.reward_scale,
            device="cpu",
            seed=seed + (2 if use_pool else 3),
            name=algo,
        )
        init_rec = {
            "step": 0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": float(np.log(max(2, env_proto.action_dim))),
            **eval_fn(agent, 0),
        }
        logs = [init_rec] + agent.train_env(
            env_fn=lambda: make_env(game),
            total_steps=total_steps,
            rollout_steps=2000,
            use_opponent_pool=use_pool,
            anchor_opponent=heur_anchor if use_pool else None,
            eval_fn=eval_fn,
            eval_interval=interval,
        )
    elif algo == "NFSP":
        agent = NFSPAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr_rl=1e-3,
            lr_sl=1e-3,
            gamma=gamma,
            eta=0.20,
            reward_scale=env_proto.reward_scale,
            device="cpu",
            seed=seed + 4,
        )
        init_rec = {"step": 0, "rl_loss": 0.0, "sl_loss": 0.0, **eval_fn(agent, 0)}
        logs = [init_rec] + agent.train_env(
            env_fn=lambda: make_env(game),
            total_steps=total_steps,
            eval_fn=eval_fn,
            eval_interval=interval,
        )
    elif algo == "Deep-CFR":
        n_iters = 30
        travs = 160 if game == "banker_niuniu" else 120
        agent = DeepCFRAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr=1e-3,
            reward_scale=env_proto.reward_scale,
            max_branch_expand=7 if game == "liars_dice" else 6,
            max_full_expand_depth=3 if game in ("banker_niuniu", "hulhe") else 2,
            device="cpu",
            seed=seed + 5,
        )
        rand_opp = RandomAgent(seed=9901)
        heur_opp = make_heuristic_agent(game, seed=9902)

        def _cfr_eval(ag, it_num: int) -> Dict[str, float]:
            rr = evaluate_head_to_head(game, ag, rand_opp, n_episodes=eval_eps, seed=60000)
            rh = evaluate_head_to_head(game, ag, heur_opp, n_episodes=eval_eps, seed=65000)
            return {
                "aligned_step": it_num,
                "ev_vs_rand": rr["mean_ev"],
                "wr_vs_rand": rr["win_rate"],
                "ev_vs_heur": rh["mean_ev"],
                "wr_vs_heur": rh["win_rate"],
            }

        init_rec = {
            "iteration": 0,
            "step": 0,
            "adv_loss": 0.0,
            "strat_loss": 0.0,
            "adv_buf_size": 0,
            "strat_buf_size": 0,
            **_cfr_eval(agent, 0),
        }
        logs = [init_rec] + agent.train_env(
            env_fn=lambda: make_env(game),
            n_iterations=n_iters,
            traversals_per_iter=travs,
            adv_train_steps=180,
            strat_train_steps=700,
            eval_fn=_cfr_eval,
            eval_every=5,
        )
    else:
        raise ValueError(f"Unsupported algo: {algo}")

    os.makedirs("results/logs_aligned", exist_ok=True)
    df = pd.DataFrame(logs)
    df = df.drop_duplicates(subset=["aligned_step"], keep="last").sort_values("aligned_step")
    out_csv = os.path.join("results", "logs_aligned", f"{game}_{algo}.csv")
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    print(f"[Aligned] {game:13s} | {algo:12s} | pts={len(df):2d} | {elapsed:5.1f}s")
    return {"game": game, "algo": algo, "points": len(df), "elapsed_sec": round(elapsed, 2)}


def _run_aligned_bj_job(args: Tuple[str, int]) -> Dict[str, Any]:
    algo, seed = args
    torch.set_num_threads(2)
    t0 = time.time()
    env_proto = make_env("blackjack", seed=seed)
    total_steps = 240_000
    interval = 20_000
    eval_shoes = 220

    def _bj_metrics(ag, step_val: int) -> Dict[str, float]:
        res = evaluate_blackjack(ag, n_shoes=eval_shoes, seed=60000, deterministic=True)
        return {
            "aligned_step": _snap_step(step_val, interval, total_steps),
            "ev_per_100": res["ev_per_100"],
            "roi_pct": res["roi_pct"],
            "basic_strat_agree": res["basic_strat_agree"],
            "avg_bet": res["avg_bet"],
        }

    if algo == "Masked-DQN":
        agent = MaskedDQNAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr=1e-3,
            gamma=1.0,
            reward_scale=env_proto.reward_scale,
            device="cpu",
            seed=seed + 1,
        )
        logs = [{"step": 0, "epsilon": 1.0, "loss": 0.0, **_bj_metrics(agent, 0)}]
        logs += agent.train_env(
            env_fn=lambda: make_env("blackjack"),
            total_steps=total_steps,
            eval_fn=_bj_metrics,
            eval_interval=interval,
        )
    elif algo == "Masked-PPO":
        agent = MaskedPPOAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=192,
            lr=3e-4,
            gamma=1.0,
            ent_coef=0.02,
            reward_scale=env_proto.reward_scale,
            device="cpu",
            seed=seed + 2,
            name="Masked-PPO",
        )
        logs = [{"step": 0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 1.5, **_bj_metrics(agent, 0)}]
        logs += agent.train_env(
            env_fn=lambda: make_env("blackjack"),
            total_steps=total_steps,
            rollout_steps=4000,
            use_opponent_pool=False,
            eval_fn=_bj_metrics,
            eval_interval=interval,
        )
    elif algo == "PPO-Curriculum":
        agent = MaskedPPOAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=256,
            lr=3e-4,
            gamma=1.0,
            ent_coef=0.02,
            reward_scale=1.5,
            device="cpu",
            seed=seed + 10,
            name="PPO-Curriculum",
        )
        logs = [{"step": 0, "stage": 1, **_bj_metrics(agent, 0)}]
        s1_steps = 120_000
        s2_steps = 120_000

        def _eval_s1(ag, stp):
            m = _bj_metrics(ag, stp)
            m["stage"] = 1
            return m

        logs += agent.train_env(
            env_fn=lambda: FlatBetStage1Wrapper(),
            total_steps=s1_steps,
            rollout_steps=4000,
            use_opponent_pool=False,
            eval_fn=_eval_s1,
            eval_interval=interval,
        )
        agent.reward_scale = 4.0
        agent.ent_coef = 0.025
        for g in agent.optimizer.param_groups:
            g["lr"] = 1.2e-4

        def _eval_s2(ag, stp):
            m = _bj_metrics(ag, s1_steps + stp)
            m["stage"] = 2
            return m

        s2_logs = agent.train_env(
            env_fn=lambda: make_env("blackjack"),
            total_steps=s2_steps,
            rollout_steps=4000,
            use_opponent_pool=False,
            eval_fn=_eval_s2,
            eval_interval=interval,
        )
        for rec in s2_logs:
            rec["step"] = s1_steps + int(rec["step"])
        logs += s2_logs
    elif algo == "PPO-CountSizer":
        ppo = MaskedPPOAgent(
            obs_dim=env_proto.obs_dim,
            action_dim=env_proto.action_dim,
            hidden=128,
            lr=3e-4,
            gamma=1.0,
            ent_coef=0.04,
            reward_scale=4.0,
            device="cpu",
            seed=seed + 20,
            name="PPO-CountSizer",
        )

        def _eval_cs(ag, stp):
            return _bj_metrics(HybridCountSizerAgent(ag), stp)

        logs = [{"step": 0, **_eval_cs(ppo, 0)}]
        logs += ppo.train_env(
            env_fn=lambda: BasicStrategyPlayBetOnlyEnv(),
            total_steps=total_steps,
            rollout_steps=4000,
            use_opponent_pool=False,
            eval_fn=_eval_cs,
            eval_interval=interval,
        )
    else:
        raise ValueError(f"Unknown BJ algo {algo}")

    os.makedirs("results/logs_aligned", exist_ok=True)
    df = pd.DataFrame(logs)
    df = df.drop_duplicates(subset=["aligned_step"], keep="last").sort_values("aligned_step")
    out_csv = os.path.join("results", "logs_aligned", f"blackjack_{algo}.csv")
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    print(f"[Aligned] {'blackjack':13s} | {algo:14s} | pts={len(df):2d} | {elapsed:5.1f}s")
    return {"game": "blackjack", "algo": algo, "points": len(df), "elapsed_sec": round(elapsed, 2)}


def _probe_br_exploitability(game: str, target_agent: MaskedPPOAgent, seed: int = 7700) -> float:
    """Train an adversarial BR-PPO exploiter against frozen `target_agent` to measure exploitability."""
    env_proto = make_env(game, seed=seed)
    br = MaskedPPOAgent(
        obs_dim=env_proto.obs_dim,
        action_dim=env_proto.action_dim,
        hidden=192,
        lr=3.5e-4,
        gamma=1.0,
        ent_coef=0.012,
        reward_scale=env_proto.reward_scale,
        device="cpu",
        seed=seed,
        name="BR-Probe",
    )
    br.train_env(
        env_fn=lambda: make_env(game),
        total_steps=36_000,
        rollout_steps=1800,
        use_opponent_pool=False,
        br_opponent=target_agent,
        eval_fn=None,
        eval_interval=36_000,
    )
    res = evaluate_head_to_head(game, br, target_agent, n_episodes=1400, seed=81000)
    return max(0.0, float(res["mean_ev"]))


def _run_sweep_job(args: Tuple[str, str, int, float, int]) -> Dict[str, Any]:
    """Run one controlled factor sweep configuration (Experiment A: hidden, Experiment B: ent_coef)."""
    exp_tag, game, hidden, ent_coef, seed = args
    torch.set_num_threads(2)
    t0 = time.time()
    env_proto = make_env(game, seed=seed)
    total_steps = 120_000
    interval = 10_000
    eval_eps = 800
    eval_fn = _make_2p_eval(game, eval_eps, interval, total_steps)
    heur_anchor = make_heuristic_agent(game, seed=seed + 77)

    agent = MaskedPPOAgent(
        obs_dim=env_proto.obs_dim,
        action_dim=env_proto.action_dim,
        hidden=hidden,
        lr=3e-4,
        gamma=1.0,
        ent_coef=ent_coef,
        reward_scale=env_proto.reward_scale,
        device="cpu",
        seed=seed + 2,
        name=f"PPO_h{hidden}_e{ent_coef}",
    )
    n_params = int(sum(p.numel() for p in agent.net.parameters()))

    init_rec = {
        "step": 0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": float(np.log(env_proto.action_dim)),
        **eval_fn(agent, 0),
    }
    logs = [init_rec] + agent.train_env(
        env_fn=lambda: make_env(game),
        total_steps=total_steps,
        rollout_steps=2000,
        use_opponent_pool=True,
        anchor_opponent=heur_anchor,
        eval_fn=eval_fn,
        eval_interval=interval,
    )
    train_sec = time.time() - t0

    # High-precision final evaluation (2,000 duplicate-seat episodes)
    rand_opp = RandomAgent(seed=9911)
    heur_opp = make_heuristic_agent(game, seed=9912)
    fin_rand = evaluate_head_to_head(game, agent, rand_opp, n_episodes=2000, seed=70000)
    fin_heur = evaluate_head_to_head(game, agent, heur_opp, n_episodes=2000, seed=75000)
    exploit = _probe_br_exploitability(game, agent, seed=7700 + hidden + int(ent_coef * 1000))

    os.makedirs("results/ablations/logs", exist_ok=True)
    os.makedirs("results/ablations/models", exist_ok=True)
    df = pd.DataFrame(logs).drop_duplicates(subset=["aligned_step"], keep="last").sort_values("aligned_step")
    run_id = f"{game}_{exp_tag}_h{hidden}_e{ent_coef:.3f}"
    df.to_csv(os.path.join("results", "ablations", "logs", f"{run_id}.csv"), index=False)
    ckpt_path = os.path.join("results", "ablations", "models", f"{run_id}.pt")
    agent.save(ckpt_path)

    final_entropy = float(df["entropy"].iloc[-1]) if "entropy" in df.columns else 0.0
    print(
        f"[Sweep {exp_tag}] {game:11s} | h={hidden:3d} | ent={ent_coef:.3f} | "
        f"params={n_params:6d} | t={train_sec:5.1f}s | vsHeur={fin_heur['win_rate']:5.1f}% "
        f"(EV={fin_heur['mean_ev']:+6.3f}) | BR_Expl={exploit:.3f}"
    )
    return {
        "exp_tag": exp_tag,
        "game": game,
        "hidden": hidden,
        "ent_coef": ent_coef,
        "n_params": n_params,
        "train_sec": round(train_sec, 2),
        "wr_vs_rand": round(fin_rand["win_rate"], 2),
        "ev_vs_rand": round(fin_rand["mean_ev"], 4),
        "wr_vs_heur": round(fin_heur["win_rate"], 2),
        "ev_vs_heur": round(fin_heur["mean_ev"], 4),
        "ci95_vs_heur": round(fin_heur["ci95"], 4),
        "br_exploitability": round(exploit, 4),
        "final_entropy": round(final_entropy, 4),
        "ckpt_path": ckpt_path,
        "log_csv": os.path.join("results", "ablations", "logs", f"{run_id}.csv"),
    }


def main() -> None:
    t_start = time.time()

    jobs_2p: List[Tuple[str, str, int]] = []
    for g in TWO_PLAYER_GAMES:
        for algo in ("Masked-DQN", "Masked-PPO", "NFSP"):
            jobs_2p.append((g, algo, 2026))
        if g in ("hulhe", "zha_jin_hua", "liars_dice"):
            jobs_2p.append((g, "PPO-NaiveSP", 2026))
        if g != "in_between":
            jobs_2p.append((g, "Deep-CFR", 2026))

    jobs_bj: List[Tuple[str, int]] = [
        ("Masked-DQN", 2026),
        ("Masked-PPO", 2026),
        ("PPO-Curriculum", 2026),
        ("PPO-CountSizer", 2026),
    ]

    # Controlled hyperparameter sweeps on Zha Jin Hua (7 actions) & Liar's Dice (111 actions)
    sweep_jobs: List[Tuple[str, str, int, float, int]] = []
    for g in ("zha_jin_hua", "liars_dice"):
        base_ent = 0.015
        # Experiment A: Hidden network width {64, 192, 384} at fixed ent_coef=0.015
        for h in (64, 192, 384):
            sweep_jobs.append(("ExpA_Scale", g, h, base_ent, 2026))
        # Experiment B: Entropy regularization {0.0, 0.015, 0.08} at fixed hidden=192
        for ent in (0.0, 0.015, 0.08):
            sweep_jobs.append(("ExpB_Entropy", g, 192, ent, 2026))

    print(
        f"Launching {len(jobs_2p)} aligned 2P jobs + {len(jobs_bj)} aligned BJ jobs + "
        f"{len(sweep_jobs)} controlled sweep jobs across 12 parallel workers..."
    )

    with mp.Pool(processes=12) as pool:
        fut_2p = [pool.apply_async(_run_aligned_2p_job, (j,)) for j in jobs_2p]
        fut_bj = [pool.apply_async(_run_aligned_bj_job, (j,)) for j in jobs_bj]
        fut_sw = [pool.apply_async(_run_sweep_job, (j,)) for j in sweep_jobs]
        res_2p = [f.get() for f in fut_2p]
        res_bj = [f.get() for f in fut_bj]
        res_sw = [f.get() for f in fut_sw]

    # Also compute direct head-to-head vs the default (hidden=192, ent=0.015) baseline for every sweep model
    baseline_map: Dict[str, MaskedPPOAgent] = {}
    for g in ("zha_jin_hua", "liars_dice"):
        ep = make_env(g, seed=2026)
        base_ag = MaskedPPOAgent(ep.obs_dim, ep.action_dim, hidden=192, reward_scale=ep.reward_scale)
        base_ckpt = os.path.join("results", "ablations", "models", f"{g}_ExpA_Scale_h192_e0.015.pt")
        base_ag.load(base_ckpt)
        baseline_map[g] = base_ag

    for rec in res_sw:
        g = rec["game"]
        ep = make_env(g, seed=2026)
        ag = MaskedPPOAgent(ep.obs_dim, ep.action_dim, hidden=rec["hidden"], reward_scale=ep.reward_scale)
        ag.load(rec["ckpt_path"])
        if rec["hidden"] == 192 and abs(rec["ent_coef"] - 0.015) < 1e-6:
            rec["wr_vs_default"] = 50.0
            rec["ev_vs_default"] = 0.0
        else:
            h2h = evaluate_head_to_head(g, ag, baseline_map[g], n_episodes=2000, seed=88000)
            rec["wr_vs_default"] = round(h2h["win_rate"], 2)
            rec["ev_vs_default"] = round(h2h["mean_ev"], 4)

    os.makedirs("results/ablations", exist_ok=True)
    pd.DataFrame(res_sw).to_csv("results/ablations/controlled_sweeps.csv", index=False)
    with open("results/ablations/controlled_sweeps.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "aligned_2p": res_2p,
                "aligned_bj": res_bj,
                "controlled_sweeps": res_sw,
                "total_elapsed_sec": round(time.time() - t_start, 2),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nAll aligned training & controlled sweeps completed in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

"""Promote the 6 strictly stronger boosted checkpoints into `results/models/` and refresh all analysis JSON/CSVs."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import time
from typing import Any, Dict, Tuple

import torch

from src.envs import make_env
from src.agents import MaskedPPOAgent
from src.data_analysis.eda import collect_game_trajectories
from src.evaluation.evaluator import evaluate_head_to_head
from src.evaluation.analysis import (
    extract_game_explainability,
    load_trained_agents,
    run_crossplay_matrix,
)
from scripts.evaluate_and_explain import BR_STEPS, CROSSPLAY_EPISODES, aggregate_all_analyses

PROMOTIONS = [
    ("hulhe", "Masked-PPO", "results/boosted/hulhe_Masked-PPO.pt"),
    ("hulhe", "Deep-CFR", "results/boosted/hulhe_Deep-CFR.pt"),
    ("zha_jin_hua", "Masked-PPO", "results/boosted/zha_jin_hua_Masked-PPO.pt"),
    ("zha_jin_hua", "Deep-CFR", "results/boosted/zha_jin_hua_Deep-CFR.pt"),
    ("liars_dice", "Deep-CFR", "results/boosted/liars_dice_Deep-CFR.pt"),
    ("banker_niuniu", "Masked-PPO", "results/boosted/banker_niuniu_Masked-PPO.pt"),
]

UPDATED_GAMES = ["hulhe", "zha_jin_hua", "liars_dice", "banker_niuniu"]
SEED = 80000


def _job_crossplay_and_explain(game: str) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    torch.set_num_threads(2)
    agents = load_trained_agents(game, device="cpu", seed=SEED)
    cp_res = run_crossplay_matrix(game, agents, n_episodes=CROSSPLAY_EPISODES[game], seed=SEED)
    explain_res = extract_game_explainability(game, agents, seed=SEED + 20000)
    rl_names = [n for n in agents.keys() if n not in ("Random", "Heuristic")]
    best_rl = max(rl_names, key=lambda n: cp_res["elo"].get(n, 0.0))
    _, cov_summ = collect_game_trajectories(game, f"RL({best_rl})", agents[best_rl], agents[best_rl], n_episodes=3000, seed=SEED + 30000)
    return game, cp_res, explain_res, cov_summ


def _job_single_br(args: Tuple[str, str]) -> Tuple[str, str, Dict[str, float]]:
    """Exact `analysis.py` BR-PPO exploitability attack for one promoted `(game, agent_name)`."""
    game, name = args
    torch.set_num_threads(3)
    br_seed = SEED + 10000
    agents = load_trained_agents(game, device="cpu", seed=SEED)
    targets = [n for n in agents.keys() if n != "Random"]
    idx = targets.index(name)
    target_agent = agents[name]
    env_proto = make_env(game, seed=br_seed)
    br_steps = BR_STEPS[game]
    eval_eps = min(2000, CROSSPLAY_EPISODES[game])

    attacker = MaskedPPOAgent(
        obs_dim=env_proto.obs_dim,
        action_dim=env_proto.action_dim,
        hidden=192,
        lr=4e-4,
        gamma=1.0 if game != "in_between" else 0.90,
        ent_coef=0.015,
        reward_scale=env_proto.reward_scale,
        device="cpu",
        seed=br_seed + idx * 17,
        name=f"BR_vs_{name}",
    )
    attacker.train_env(
        env_fn=lambda: make_env(game),
        total_steps=br_steps,
        rollout_steps=2048,
        use_opponent_pool=False,
        br_opponent=target_agent,
        eval_fn=None,
        eval_interval=br_steps + 1,
    )
    res = evaluate_head_to_head(
        game,
        attacker,
        target_agent,
        n_episodes=eval_eps,
        seed=br_seed + 5000 + idx,
        deterministic_a=True,
        deterministic_b=(name in ("Heuristic", "Masked-DQN")),
    )
    expl = max(0.0, float(res["mean_ev"]))
    out = {
        "exploitability_ev": expl,
        "raw_br_ev": float(res["mean_ev"]),
        "ci95": float(res["ci95"]),
        "br_winrate": float(res["win_rate"]),
    }
    print(f"[BR-Refresh] {game:13s} | {name:12s} | Expl={expl:.3f} +- {res['ci95']:.3f} (WR={res['win_rate']:.1f}%)", flush=True)
    return game, name, out


def main() -> None:
    t0 = time.time()
    for game, algo, src_pt in PROMOTIONS:
        dst_pt = os.path.join("results", "models", game, f"{algo}.pt")
        shutil.copy2(src_pt, dst_pt)
        print(f"Promoted {src_pt} -> {dst_pt}", flush=True)

    br_pairs = [(g, a) for g, a, _ in PROMOTIONS]
    with mp.Pool(processes=10) as pool:
        f_cp = [pool.apply_async(_job_crossplay_and_explain, (g,)) for g in UPDATED_GAMES]
        f_br = [pool.apply_async(_job_single_br, (pair,)) for pair in br_pairs]

        cp_outputs = [f.get() for f in f_cp]
        br_outputs = [f.get() for f in f_br]

    br_map: Dict[Tuple[str, str], Dict[str, float]] = {(g, n): res for g, n, res in br_outputs}

    for game, cp_res, explain_res, cov_summ in cp_outputs:
        json_p = os.path.join("results", "analysis", f"analysis_{game}.json")
        with open(json_p, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["crossplay"] = cp_res
        data["explainability"] = explain_res
        data["covariate_shift_rl"] = cov_summ
        for (g, name), br_val in br_map.items():
            if g == game:
                data["exploitability"][name] = br_val
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Updated {json_p}", flush=True)

    aggregate_all_analyses("results/analysis")
    print(f"\nAll promoted models evaluated & aggregated in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

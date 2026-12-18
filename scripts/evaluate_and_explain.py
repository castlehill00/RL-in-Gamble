"""CLI runner for Analysis Layer: Cross-Play Matrices, Elo, BR-PPO Exploitability, Covariate Shift & Explainability."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict
import pandas as pd
import torch

from src.envs import ALL_GAMES
from src.data_analysis.eda import collect_game_trajectories
from src.evaluation.analysis import (
    extract_game_explainability,
    load_trained_agents,
    run_blackjack_full_analysis,
    run_br_exploitability,
    run_crossplay_matrix,
)

CROSSPLAY_EPISODES = {
    "in_between": 500,     # 500 full 52-card shoes (~8,500 hands per pair!)
    "banker_niuniu": 4000,
    "hulhe": 2000,
    "show_hand": 2000,
    "zha_jin_hua": 3000,
    "liars_dice": 3000,
}

BR_STEPS = {
    "in_between": 50000,
    "banker_niuniu": 60000,
    "hulhe": 60000,
    "show_hand": 60000,
    "zha_jin_hua": 60000,
    "liars_dice": 70000,
}


def analyze_game(game_name: str, device: str = "cpu", seed: int = 80000) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = os.path.join("results", "analysis")
    os.makedirs(out_dir, exist_ok=True)

    agents = load_trained_agents(game_name, device=device, seed=seed)
    print(f"\n{'='*76}\nAnalyzing {game_name}: loaded agents = {list(agents.keys())}\n{'='*76}")

    result: Dict[str, Any] = {"game": game_name, "agents": list(agents.keys())}

    if game_name == "blackjack":
        bj_res = run_blackjack_full_analysis(agents, n_shoes=1200, seed=seed)
        result["blackjack"] = bj_res
        # Covariate shift EDA on best RL agent (Masked-PPO)
        best_ag = agents.get("Masked-PPO", agents.get("Masked-DQN"))
        _, cov_summ = collect_game_trajectories(game_name, best_ag.name, best_ag, best_ag, n_episodes=300, seed=seed + 300)
        result["covariate_shift_rl"] = cov_summ
    else:
        cp_res = run_crossplay_matrix(
            game_name,
            agents,
            n_episodes=CROSSPLAY_EPISODES[game_name],
            seed=seed,
        )
        result["crossplay"] = cp_res

        br_res = run_br_exploitability(
            game_name,
            agents,
            br_steps=BR_STEPS[game_name],
            eval_eps=min(2000, CROSSPLAY_EPISODES[game_name]),
            device=device,
            seed=seed + 10000,
        )
        result["exploitability"] = br_res

        explain_res = extract_game_explainability(game_name, agents, seed=seed + 20000)
        result["explainability"] = explain_res

        # Covariate shift EDA on top-Elo trained RL/GT agent
        rl_names = [n for n in agents.keys() if n not in ("Random", "Heuristic")]
        best_rl_name = max(rl_names, key=lambda n: cp_res["elo"].get(n, 0.0)) if rl_names else "Heuristic"
        best_ag = agents[best_rl_name]
        cov_eps = 400 if game_name == "in_between" else 3000
        _, cov_summ = collect_game_trajectories(game_name, f"RL({best_rl_name})", best_ag, best_ag, n_episodes=cov_eps, seed=seed + 30000)
        result["covariate_shift_rl"] = cov_summ

    out_path = os.path.join(out_dir, f"analysis_{game_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"--> Finished analysis for {game_name} in {time.time() - t0:.1f}s -> {out_path}")
    return result


def aggregate_all_analyses(out_dir: str = "results/analysis") -> None:
    """Merge per-game analysis JSONs into tidy summary CSV tables for report & figures."""
    elo_rows = []
    expl_rows = []
    cov_rows = []

    for g in ALL_GAMES:
        p = os.path.join(out_dir, f"analysis_{g}.json")
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        if g == "blackjack":
            bj_rows = []
            for name, m in data["blackjack"]["metrics"].items():
                bj_rows.append({"agent": name, **m})
            pd.DataFrame(bj_rows).to_csv(os.path.join(out_dir, "blackjack_summary.csv"), index=False)
        else:
            cp = data["crossplay"]
            for name in cp["names"]:
                elo_rows.append({
                    "game": g,
                    "agent": name,
                    "elo": round(cp["elo"][name], 1),
                    "avg_ev": round(cp["avg_ev"][name], 4),
                })
            for name, br in data["exploitability"].items():
                expl_rows.append({
                    "game": g,
                    "agent": name,
                    "exploitability_ev": round(br["exploitability_ev"], 4),
                    "ci95": round(br["ci95"], 4),
                    "br_winrate": round(br["br_winrate"], 2),
                })

        if "covariate_shift_rl" in data:
            cs = data["covariate_shift_rl"]
            ps = cs["hand_payoff_stats"]
            cov_rows.append({
                "game": g,
                "policy": cs["policy"],
                "avg_steps": round(cs["avg_episode_steps"], 2),
                "avg_legal_actions": round(cs["avg_legal_actions"], 2),
                "entropy_bits": round(cs["action_entropy_bits"], 3),
                "payoff_std": round(ps["std"], 4),
                "excess_kurtosis": round(ps["excess_kurtosis"], 3),
                "cvar_5pct": round(ps["cvar_5pct"], 3),
            })

    if elo_rows:
        pd.DataFrame(elo_rows).to_csv(os.path.join(out_dir, "crossplay_elo_summary.csv"), index=False)
    if expl_rows:
        pd.DataFrame(expl_rows).to_csv(os.path.join(out_dir, "exploitability_summary.csv"), index=False)
    if cov_rows:
        pd.DataFrame(cov_rows).to_csv(os.path.join(out_dir, "covariate_shift_rl.csv"), index=False)
    print(f"Aggregated summary tables saved under {out_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=ALL_GAMES, choices=ALL_GAMES)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=80000)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    if not args.aggregate_only:
        for g in args.games:
            analyze_game(g, device=device, seed=args.seed)
    aggregate_all_analyses()


if __name__ == "__main__":
    main()

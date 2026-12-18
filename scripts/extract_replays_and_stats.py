"""Extract exact model parameter counts, training runtimes, hardware/software specs,
and vivid verifiable step-by-step real hand replays for all 7 games.

Output: results/analysis/replays_and_diagnostics.json
"""

from __future__ import annotations

import json
import os
import platform
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.envs import ALL_GAMES, make_env
from src.envs.blackjack import _hand_value as bj_hand_value
from src.envs.cards import (
    card28_to_str,
    card52_to_str,
    evaluate_holdem,
    evaluate_niuniu_5,
    evaluate_showhand_5,
    evaluate_zjh_hand,
)
from src.envs.liars_dice import CHALLENGE_ACTION, decode_bid
from src.evaluation.analysis import load_trained_agents
from src.web.serializers import (
    HOLDEM_CAT_ZH,
    NIUNIU_CAT_ZH,
    SHOWHAND_CAT_ZH,
    ZJH_CAT_ZH,
    action_zh_label,
    format_action_probs,
)


def count_agent_params(ag: Any) -> int:
    tot = 0
    seen_ids = set()

    def _add_mod(m: torch.nn.Module) -> None:
        nonlocal tot
        if id(m) in seen_ids:
            return
        seen_ids.add(id(m))
        tot += sum(p.numel() for p in m.parameters())

    def _scan(obj: Any) -> None:
        for attr in dir(obj):
            if attr.startswith("__"):
                continue
            val = getattr(obj, attr, None)
            if isinstance(val, torch.nn.Module):
                _add_mod(val)
            elif isinstance(val, list):
                for it in val:
                    if isinstance(it, torch.nn.Module):
                        _add_mod(it)

    _scan(ag)
    if tot == 0 and hasattr(ag, "bet_agent"):
        _scan(ag.bet_agent)
    return int(tot)


def collect_runtime_and_params() -> Dict[str, Any]:
    """Read real train_summary_*.json wall-clock runtimes and exact checkpoint param counts."""
    rows = []
    for g in ALL_GAMES:
        p = os.path.join("results", "logs", f"train_summary_{g}.json")
        ts = {}
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                ts = json.load(f).get("algos", {})
        ags = load_trained_agents(g, device="cpu", seed=777)
        for name, ag in ags.items():
            if name in ("Random", "Heuristic", "BasicStrat+HiLo"):
                continue
            info = ts.get(name, {})
            csv_path = os.path.join("results", "logs", f"{g}_{name}.csv")
            steps = None
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                if "step" in df.columns and len(df) > 0:
                    steps = int(df["step"].iloc[-1])
            ckpt = os.path.join("results", "models", g, f"{name}.pt")
            rows.append({
                "game": g,
                "agent": name,
                "params": count_agent_params(ag),
                "ckpt_kb": round(os.path.getsize(ckpt) / 1024.0, 1) if os.path.exists(ckpt) else None,
                "steps": steps,
                "elapsed_sec": round(float(info["elapsed_sec"]), 1) if "elapsed_sec" in info else None,
            })

    env_spec = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_logical_cores": os.cpu_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    return {"environment": env_spec, "models": rows}


def _safe_probs(ag: Any, state: Dict[str, Any]) -> np.ndarray:
    mask = state["action_mask"]
    try:
        pr = np.asarray(ag.action_probs(state), dtype=np.float64)
        pr = np.where(mask, np.maximum(pr, 0.0), 0.0)
        if pr.sum() > 1e-12:
            return pr / pr.sum()
    except Exception:
        pass
    pr = np.zeros(len(mask), dtype=np.float64)
    pr[ag.act(state, deterministic=True)] = 1.0
    return pr


def _simulate_game(game: str, p0_name: str, p1_name: str, seed: int, max_steps: int = 80) -> Dict[str, Any]:
    ags = load_trained_agents(game, device="cpu", seed=777)
    env = make_env(game, seed=seed)
    st = env.reset(seed=seed)
    steps_log = []

    for step_idx in range(max_steps):
        if env.done:
            break
        cp = env.current_player
        ag_name = p0_name if cp == 0 else p1_name
        ag = ags[ag_name]
        pr = _safe_probs(ag, st)
        top3 = format_action_probs(game, env.action_names, pr, st["action_mask"], top_k=3)
        act = ag.act(st, deterministic=(ag_name != "Random"))
        act_zh = action_zh_label(game, act, env.action_names[act])

        # Capture game-specific pre-step context
        ctx = {}
        if game == "blackjack":
            ctx = {
                "phase": env.phase,
                "true_count": round(float(env.hi_lo_true_count()), 2),
                "shoe_pos": int(env.shoe_pos),
                "hands_played": int(env.hands_played),
            }
        elif game == "in_between":
            ep = env.exact_probabilities()
            ctx = {
                "round": int(env.round_idx) + 1,
                "posts": [int(env.posts[0]), int(env.posts[1])],
                "pot": round(float(env.pot), 1),
                "ev_unit": round(float(ep["ev_per_unit"]), 3),
                "p_post": round(float(ep["p_post"]), 3),
            }
        elif game == "banker_niuniu":
            ctx = {"stage": int(env.stage), "exp_mult": round(float(env.stats4[cp][5]), 2)}
        elif game == "hulhe":
            ctx = {"street": int(env.street), "pot": round(float(env.contrib.sum()), 1)}
        elif game == "show_hand":
            ctx = {"street": int(env.street), "pot": round(float(env.contrib.sum()), 1), "speaker": int(env.street_speaker)}
        elif game == "zha_jin_hua":
            ctx = {"round": int(env.bet_turns) + 1, "pot": round(float(env.contrib.sum()), 1), "seen": [bool(env.seen[0]), bool(env.seen[1])]}
        elif game == "liars_dice":
            ctx = {"zhai_ever": bool(env.zhai_ever_called), "last_action": int(env.last_action)}

        next_st, rewards, done, info = env.step(act)
        steps_log.append({
            "step": step_idx + 1,
            "player": int(cp),
            "agent": ag_name,
            "action_id": int(act),
            "action_zh": act_zh,
            "top3": [{"label": x["label"], "prob": round(x["prob"], 3)} for x in top3],
            "rewards": [round(float(x), 2) for x in rewards],
            "ctx": ctx,
            "info_outcome": str(info.get("outcome", "")),
            "info_r3": int(info.get("r3", -1)) if "r3" in info else None,
            "info_hand_pnl": round(float(info["hand_pnl"]), 2) if "hand_pnl" in info else None,
        })
        st = next_st

    summary: Dict[str, Any] = {
        "game": game,
        "seed": seed,
        "p0": p0_name,
        "p1": p1_name,
        "done": bool(env.done),
        "total_steps": len(steps_log),
        "payoffs": [round(float(x), 2) for x in env.cumulative_payoffs],
        "steps": steps_log,
    }

    # Add final cards/dice human-readable summary
    if game == "hulhe":
        n_b = [0, 3, 4, 5][min(env.street, 3)]
        summary["p0_cards"] = [card52_to_str(c) for c in env.hole[0]]
        summary["p1_cards"] = [card52_to_str(c) for c in env.hole[1]]
        summary["board"] = [card52_to_str(c) for c in env.board_all[:n_b]]
        if n_b == 5:
            summary["p0_cat"] = HOLDEM_CAT_ZH[evaluate_holdem(list(env.hole[0]) + list(env.board_all[:5])) >> 20]
            summary["p1_cat"] = HOLDEM_CAT_ZH[evaluate_holdem(list(env.hole[1]) + list(env.board_all[:5])) >> 20]
    elif game == "show_hand":
        n_v = min(5, env.street + 2)
        summary["p0_cards"] = [card28_to_str(c) for c in env.hands[0][:n_v]]
        summary["p1_cards"] = [card28_to_str(c) for c in env.hands[1][:n_v]]
        summary["all_in"] = bool(env.all_in_triggered)
        if n_v == 5:
            summary["p0_cat"] = SHOWHAND_CAT_ZH[evaluate_showhand_5(env.hands[0])[0]]
            summary["p1_cat"] = SHOWHAND_CAT_ZH[evaluate_showhand_5(env.hands[1])[0]]
    elif game == "zha_jin_hua":
        summary["p0_cards"] = [card52_to_str(c) for c in env.hands[0]]
        summary["p1_cards"] = [card52_to_str(c) for c in env.hands[1]]
        c0 = evaluate_zjh_hand(env.hands[0])
        c1 = evaluate_zjh_hand(env.hands[1])
        summary["p0_cat"] = "特殊2-3-5" if c0[4] else ZJH_CAT_ZH[c0[0]]
        summary["p1_cat"] = "特殊2-3-5" if c1[4] else ZJH_CAT_ZH[c1[0]]
        summary["pot"] = round(float(env.contrib.sum()), 1)
    elif game == "liars_dice":
        summary["p0_dice"] = [int(x) for x in env.dice[0]]
        summary["p1_dice"] = [int(x) for x in env.dice[1]]
        summary["zhai_called"] = bool(env.zhai_ever_called)
    elif game == "banker_niuniu":
        summary["p0_cards"] = [card52_to_str(c) for c in env.hands[0]]
        summary["p1_cards"] = [card52_to_str(c) for c in env.hands[1]]
        summary["bids"] = list(env.bids)
        summary["banker"] = int(env.banker)
        summary["banker_mult"] = int(env.banker_mult)
        summary["player_mult"] = int(env.player_mult)
        if len(env.hands[0]) == 5:
            summary["p0_cat"] = NIUNIU_CAT_ZH[evaluate_niuniu_5(env.hands[0])[0]]
            summary["p1_cat"] = NIUNIU_CAT_ZH[evaluate_niuniu_5(env.hands[1])[0]]
    return summary


def find_vivid_replays() -> Dict[str, Any]:
    replays: Dict[str, Any] = {}

    # 1. Blackjack: find a seed where PPO-CountSizer ramps to >= 8x bet on high TC!
    best_bj = None
    for seed in range(202601, 202720):
        sim = _simulate_game("blackjack", "PPO-CountSizer", "Heuristic", seed, max_steps=110)
        # Find a bet step with action_id >= 3 (8x or 12x) and TC >= 2.0
        for idx, s in enumerate(sim["steps"]):
            if s["ctx"]["phase"] == "bet" and s["action_id"] >= 3 and s["ctx"]["true_count"] >= 2.0:
                # Prefer a step right in the middle of that high-bet hand
                sim["screenshot_steps"] = min(len(sim["steps"]), idx + 2)
                sim["highlight_step"] = idx + 1
                best_bj = sim
                break
        if best_bj:
            break
    replays["blackjack"] = best_bj
    print(f"[Replay] blackjack seed={best_bj['seed']} highlight_step={best_bj['highlight_step']} ss_steps={best_bj['screenshot_steps']}")

    # 2. HULHE: Masked-PPO vs Deep-CFR reaching River showdown (>= 6 steps)
    best_h = None
    for seed in range(202601, 202850):
        sim = _simulate_game("hulhe", "Masked-PPO", "Deep-CFR", seed, max_steps=40)
        if sim["done"] and len(sim.get("board", [])) == 5 and sim["total_steps"] >= 7 and abs(sim["payoffs"][0]) >= 8:
            sim["screenshot_steps"] = sim["total_steps"] - 1
            best_h = sim
            break
    replays["hulhe"] = best_h
    print(f"[Replay] hulhe seed={best_h['seed']} steps={best_h['total_steps']} payoffs={best_h['payoffs']} cats={best_h.get('p0_cat')}/{best_h.get('p1_cat')}")

    # 3. Show Hand: Masked-PPO vs Deep-CFR reaching 5 cards (ideally with All-in / Show Hand!)
    best_sh = None
    for seed in range(202601, 202900):
        sim = _simulate_game("show_hand", "Masked-PPO", "Deep-CFR", seed, max_steps=40)
        if sim["done"] and len(sim.get("p0_cards", [])) == 5 and sim["total_steps"] >= 6 and abs(sim["payoffs"][0]) >= 10:
            sim["screenshot_steps"] = sim["total_steps"] - 1
            best_sh = sim
            if sim.get("all_in"):
                break
    replays["show_hand"] = best_sh
    print(f"[Replay] show_hand seed={best_sh['seed']} steps={best_sh['total_steps']} all_in={best_sh.get('all_in')} payoffs={best_sh['payoffs']}")

    # 4. Zha Jin Hua: Masked-PPO vs Heuristic with Look + Raise/Compare and >= 5 steps
    best_zjh = None
    for seed in range(202601, 202950):
        sim = _simulate_game("zha_jin_hua", "Masked-PPO", "Heuristic", seed, max_steps=40)
        acts = [s["action_id"] for s in sim["steps"]]
        if sim["done"] and sim["total_steps"] >= 5 and (0 in acts) and (7 in acts) and sim.get("pot", 0) >= 12:
            sim["screenshot_steps"] = sim["total_steps"] - 1
            best_zjh = sim
            break
    replays["zha_jin_hua"] = best_zjh
    print(f"[Replay] zha_jin_hua seed={best_zjh['seed']} steps={best_zjh['total_steps']} pot={best_zjh.get('pot')} payoffs={best_zjh['payoffs']}")

    # 5. Liar's Dice: Masked-PPO vs Heuristic with >= 4 bids and ideally Zhai switch!
    best_ld = None
    for seed in range(202601, 202950):
        sim = _simulate_game("liars_dice", "Masked-PPO", "Heuristic", seed, max_steps=40)
        if sim["done"] and sim["total_steps"] >= 5:
            sim["screenshot_steps"] = sim["total_steps"] - 1
            best_ld = sim
            if sim.get("zhai_called"):
                break
    replays["liars_dice"] = best_ld
    print(f"[Replay] liars_dice seed={best_ld['seed']} steps={best_ld['total_steps']} zhai={best_ld.get('zhai_called')} payoffs={best_ld['payoffs']}")

    # 6. In-Between: Masked-PPO vs Heuristic with an exciting goal shot or hit-post mid-shoe
    best_ib = None
    for seed in range(202601, 202700):
        sim = _simulate_game("in_between", "Masked-PPO", "Heuristic", seed, max_steps=30)
        # Look for a round with a big goal or hit-post around step 4..10
        for idx, s in enumerate(sim["steps"]):
            if 3 <= idx <= 10 and s["info_outcome"] in ("goal", "hit_post_2x", "pair_hit_post_3x") and abs(s["rewards"][0]) >= 3.0:
                sim["screenshot_steps"] = idx + 1
                sim["highlight_step"] = idx + 1
                best_ib = sim
                break
        if best_ib:
            break
    replays["in_between"] = best_ib
    print(f"[Replay] in_between seed={best_ib['seed']} highlight_step={best_ib['highlight_step']} payoffs={best_ib['payoffs']}")

    # 7. Banker Niu Niu: Deep-CFR vs Masked-PPO with high multiplier (>= 12 payoff)
    best_nn = None
    for seed in range(202601, 202800):
        sim = _simulate_game("banker_niuniu", "Deep-CFR", "Masked-PPO", seed, max_steps=10)
        if sim["done"] and abs(sim["payoffs"][0]) >= 12 and sim["banker_mult"] >= 2:
            sim["screenshot_steps"] = 2  # Show Stage 2 decision right before showdown (or 3 for showdown)
            best_nn = sim
            break
    replays["banker_niuniu"] = best_nn
    print(f"[Replay] banker_niuniu seed={best_nn['seed']} bids={best_nn['bids']} mults={best_nn['banker_mult']}x*{best_nn['player_mult']}x payoffs={best_nn['payoffs']} cats={best_nn.get('p0_cat')}/{best_nn.get('p1_cat')}")

    return replays


def main() -> None:
    os.makedirs(os.path.join("results", "analysis"), exist_ok=True)
    diag = collect_runtime_and_params()
    replays = find_vivid_replays()
    payload = {
        "diagnostics": diag,
        "replays": replays,
    }
    out_path = os.path.join("results", "analysis", "replays_and_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved complete diagnostics & 7 vivid real replays to {out_path}")


if __name__ == "__main__":
    main()

"""Rich state serializers, Chinese labels, and telemetry extractors for all 7 games."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..envs import BaseGameEnv
from ..envs.blackjack import _hand_value as bj_hand_value
from ..envs.cards import (
    RANK_STR_28,
    RANK_STR_52,
    SUIT_STR,
    evaluate_holdem,
    evaluate_niuniu_5,
    evaluate_showhand_5,
    evaluate_zjh_hand,
    holdem_mc_equity,
)
from ..envs.liars_dice import CHALLENGE_ACTION, decode_bid


# Suit colors: 0=♦ (red), 1=♣ (black), 2=♥ (red), 3=♠ (black)
def _card52_obj(card: int, hidden: bool = False, tag: str = "") -> Dict[str, Any]:
    if hidden:
        return {"hidden": True, "rank": "?", "suit": "", "color": "back", "tag": tag}
    r = card >> 2
    s = card & 3
    rank_txt = "10" if RANK_STR_52[r] == "T" else RANK_STR_52[r]
    suit_txt = SUIT_STR[s]
    color = "red" if s in (0, 2) else "black"
    return {"hidden": False, "rank": rank_txt, "suit": suit_txt, "color": color, "tag": tag}


def _card28_obj(card: int, hidden: bool = False, tag: str = "") -> Dict[str, Any]:
    if hidden:
        return {"hidden": True, "rank": "?", "suit": "", "color": "back", "tag": tag}
    r = card >> 2
    s = card & 3
    rank_txt = "10" if RANK_STR_28[r] == "T" else RANK_STR_28[r]
    suit_txt = SUIT_STR[s]
    color = "red" if s in (0, 2) else "black"
    return {"hidden": False, "rank": rank_txt, "suit": suit_txt, "color": color, "tag": tag}


def _bj_rg_card_obj(rg: int, visual_idx: int = 0, hidden: bool = False, tag: str = "") -> Dict[str, Any]:
    """Convert Blackjack rank_group (0=A, 1=2..8=9, 9=10/J/Q/K) to visual card object."""
    if hidden:
        return {"hidden": True, "rank": "?", "suit": "", "color": "back", "tag": tag}
    if rg == 0:
        rank_txt = "A"
    elif rg == 9:
        rank_txt = ["10", "J", "Q", "K"][visual_idx % 4]
    else:
        rank_txt = str(rg + 1)
    s = (visual_idx * 3 + rg) % 4
    suit_txt = SUIT_STR[s]
    color = "red" if s in (0, 2) else "black"
    return {"hidden": False, "rank": rank_txt, "suit": suit_txt, "color": color, "tag": tag}


def _inbetween_rank_to_str(r: int) -> str:
    return {1: "A", 11: "J", 12: "Q", 13: "K"}.get(r, str(r))


def _inbetween_card_obj(card52: int, tag: str = "") -> Dict[str, Any]:
    return _card52_obj(card52, hidden=False, tag=tag)


HOLDEM_CAT_ZH = [
    "高牌", "一对", "两对", "三条", "顺子", "同花", "葫芦", "四条", "同花顺"
]
SHOWHAND_CAT_ZH = [
    "散牌", "一对", "两对", "三条", "顺子", "葫芦", "同花", "四条", "同花顺"
]
ZJH_CAT_ZH = [
    "散牌", "对子", "顺子", "金花", "同花顺", "豹子"
]
NIUNIU_CAT_ZH = {
    0: "无牛 (1x)", 1: "牛一 (1x)", 2: "牛二 (1x)", 3: "牛三 (1x)", 4: "牛四 (1x)",
    5: "牛五 (1x)", 6: "牛六 (1x)", 7: "牛七 (2x)", 8: "牛八 (2x)", 9: "牛九 (2x)",
    10: "牛牛 (3x)", 11: "五花牛 (5x)",
}


def action_zh_label(game_name: str, action_id: int, raw_name: str) -> str:
    """Human-friendly Chinese action label for UI buttons, telemetry, and replay transcripts."""
    if game_name == "blackjack":
        mapping = {
            0: "下注 1x", 1: "下注 2x", 2: "下注 4x", 3: "下注 8x", 4: "下注 12x",
            5: "要牌 (Hit)", 6: "停牌 (Stand)", 7: "双倍 (Double)",
            8: "分牌 (Split)", 9: "投降 (Surrender)",
        }
        return mapping.get(action_id, raw_name)
    if game_name == "in_between":
        mapping = {
            0: "不下注 (过)", 1: "1/4 底池", 2: "半池 (1/2)", 3: "全池 (All-Pot)",
            4: "买大 · 1/4池", 5: "买大 · 半池", 6: "买大 · 全池",
            7: "买小 · 1/4池", 8: "买小 · 半池", 9: "买小 · 全池",
        }
        return mapping.get(action_id, raw_name)
    if game_name == "banker_niuniu":
        mapping = {
            0: "不抢庄 (0x)", 1: "抢庄 1倍", 2: "抢庄 2倍", 3: "抢庄 3倍", 4: "抢庄 4倍",
            5: "压注 1倍", 6: "压注 2倍", 7: "压注 3倍", 8: "压注 5倍",
        }
        return mapping.get(action_id, raw_name)
    if game_name == "hulhe":
        mapping = {0: "弃牌 (Fold)", 1: "过牌 / 跟注", 2: "下注 / 加注"}
        return mapping.get(action_id, raw_name)
    if game_name == "show_hand":
        mapping = {
            0: "弃牌 (Fold)", 1: "过牌 (Check)", 2: "跟注 (Call)",
            3: "小加注 (+2)", 4: "中加注 (+4)", 5: "大加注 (+8)", 6: "梭哈 (All-in)",
        }
        return mapping.get(action_id, raw_name)
    if game_name == "zha_jin_hua":
        mapping = {
            0: "看牌 (Look)", 1: "闷跟 (半注)", 2: "闷加1档", 3: "闷加2档",
            4: "看牌跟注", 5: "看牌加1档", 6: "看牌加2档",
            7: "比牌 (双倍注)", 8: "弃牌 (Fold)",
        }
        return mapping.get(action_id, raw_name)
    if game_name == "liars_dice":
        if action_id == CHALLENGE_ACTION:
            return "开盅质疑 (Challenge)"
        q, f, is_zhai = decode_bid(action_id)
        mode_txt = "斋" if is_zhai else "普通"
        return f"叫 {q} 个 {f} 点 ({mode_txt})"
    return raw_name


def format_action_probs(
    game_name: str,
    action_names: Sequence[str],
    probs: np.ndarray,
    mask: np.ndarray,
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """Convert raw probability vector into sorted top-k legal action breakdown."""
    legal = np.flatnonzero(mask)
    items = []
    for a in legal:
        a_int = int(a)
        items.append({
            "action_id": a_int,
            "raw_name": action_names[a_int],
            "label": action_zh_label(game_name, a_int, action_names[a_int]),
            "prob": float(probs[a_int]),
        })
    items.sort(key=lambda x: x["prob"], reverse=True)
    return items[:top_k]


def serialize_game_state(
    env: BaseGameEnv,
    mode: str,
    god_mode: bool,
    last_snapshot: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return (table_dict, telemetry_list) for rendering the visual table & metrics sidebar."""
    g = env.name
    reveal_all = god_mode or env.done or (mode == "ai_vs_ai" and god_mode)

    if g == "blackjack":
        return _ser_blackjack(env, reveal_all, last_snapshot)
    if g == "in_between":
        return _ser_in_between(env, last_snapshot)
    if g == "banker_niuniu":
        return _ser_banker_niuniu(env, reveal_all)
    if g == "hulhe":
        return _ser_hulhe(env, reveal_all)
    if g == "show_hand":
        return _ser_show_hand(env, reveal_all)
    if g == "zha_jin_hua":
        return _ser_zha_jin_hua(env, reveal_all)
    if g == "liars_dice":
        return _ser_liars_dice(env, reveal_all, mode)
    raise KeyError(g)


def _ser_blackjack(env: Any, reveal_all: bool, last_snapshot: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tc = float(env.hi_lo_true_count())
    rem_cards = int(env.shoe_size - env.shoe_pos)
    rem_decks = round(rem_cards / 52.0, 2)
    ten_rem = int(96 - env.seen_counts[9])
    ace_rem = int(24 - env.seen_counts[0])

    # If in 'bet' phase and we just settled a hand, show last hand's revealed cards cleanly!
    show_last = (env.phase == "bet" and last_snapshot is not None)
    if show_last:
        dealer_cards = last_snapshot["dealer_cards"]
        dealer_total = last_snapshot["dealer_total"]
        player_hands = last_snapshot["player_hands"]
        active_idx = -1
        phase_banner = (
            f"上一手已结算 ({last_snapshot['outcome_zh']}) · 本靴牌局已结束"
            if env.done
            else f"上一手已结算 ({last_snapshot['outcome_zh']}) · 请为第 {env.hands_played + 1} 手选择下注档位"
        )
    else:
        d_cards_raw = list(env.dealer_cards)
        d_show_hole = env.dealer_hole_revealed or reveal_all
        dealer_cards = [
            _bj_rg_card_obj(rg, i, hidden=(i == 1 and not d_show_hole), tag=("暗牌" if i == 1 and not d_show_hole else ""))
            for i, rg in enumerate(d_cards_raw)
        ]
        if d_cards_raw:
            if d_show_hole:
                dt, ds = bj_hand_value(d_cards_raw)
                dealer_total = f"{'软 ' if ds else ''}{dt} 点"
            else:
                vt = 11 if d_cards_raw[0] == 0 else (10 if d_cards_raw[0] == 9 else d_cards_raw[0] + 1)
                dealer_total = f"明牌 {vt} 点 + ?"
        else:
            dealer_total = "待发牌"

        player_hands = []
        for h_idx, h in enumerate(env.player_hands):
            tot, soft = bj_hand_value(h)
            cards_ser = [_bj_rg_card_obj(rg, h_idx * 7 + j + 2, hidden=False) for j, rg in enumerate(h)]
            status = "爆牌" if tot > 21 else ("投降" if env.hand_surrendered[h_idx] else ("21点!" if tot == 21 else ("软" if soft else "硬") + f" {tot}点"))
            player_hands.append({
                "index": h_idx,
                "cards": cards_ser,
                "total_label": status,
                "bet": float(env.hand_bets[h_idx]),
                "active": (env.phase == "play" and h_idx == env.active_hand_idx),
            })
        active_idx = env.active_hand_idx if env.phase == "play" else -1
        phase_banner = "下注阶段：请选择本手注码档位（1x–12x）" if env.phase == "bet" else f"行牌阶段：操作第 {active_idx + 1} 手牌"

    table = {
        "kind": "blackjack",
        "phase": env.phase,
        "phase_banner": phase_banner,
        "dealer_cards": dealer_cards,
        "dealer_total": dealer_total,
        "player_hands": player_hands,
        "active_hand_idx": active_idx,
        "shoe_pos": int(env.shoe_pos),
        "cut_card": int(env.cut_card),
        "shoe_size": int(env.shoe_size),
        "hands_played": int(env.hands_played),
        "cum_pnl": round(float(env.cumulative_payoffs[0]), 2),
        "last_outcome": last_snapshot["outcome_zh"] if show_last else "",
        "last_pnl": last_snapshot["hand_pnl"] if show_last else None,
    }
    telemetry = [
        {"label": "Hi-Lo 真数 (True Count)", "value": f"{tc:+.2f}", "tone": "good" if tc >= 2.0 else ("warn" if tc <= -2.0 else "neutral")},
        {"label": "牌靴已发 / 切牌线", "value": f"{env.shoe_pos} / {env.cut_card} 张 (余 {rem_decks} 副)", "tone": "neutral"},
        {"label": "剩余 10点牌 / A 占比", "value": f"10点 {100.0*ten_rem/max(1,rem_cards):.1f}% · A {100.0*ace_rem/max(1,rem_cards):.1f}%", "tone": "good" if ten_rem/max(1,rem_cards) > 0.33 else "neutral"},
        {"label": "本靴累计盈亏", "value": f"{env.cumulative_payoffs[0]:+.1f} 单位 ({env.hands_played} 手)", "tone": "good" if env.cumulative_payoffs[0] > 0 else ("bad" if env.cumulative_payoffs[0] < 0 else "neutral")},
    ]
    return table, telemetry


def _ser_in_between(env: Any, last_snapshot: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    probs = env.exact_probabilities()
    r_lo, r_hi = env.posts
    is_pair = (r_lo == r_hi)
    # Locate the two actual 52-card objects dealt as current posts (last 2 cards drawn).
    # When done, no new posts were dealt after the final shot, so reuse last_snapshot's posts.
    if env.done and last_snapshot is not None and last_snapshot.get("posts_cards"):
        post_cards = last_snapshot["posts_cards"]
    elif env.deck_pos >= 2:
        c_a = int(env.deck[env.deck_pos - 2])
        c_b = int(env.deck[env.deck_pos - 1])
        ra = 1 if (c_a >> 2) == 12 else (c_a >> 2) + 2
        rb = 1 if (c_b >> 2) == 12 else (c_b >> 2) + 2
        if ra <= rb:
            post_cards = [_inbetween_card_obj(c_a, "左门柱"), _inbetween_card_obj(c_b, "右门柱")]
        else:
            post_cards = [_inbetween_card_obj(c_b, "左门柱"), _inbetween_card_obj(c_a, "右门柱")]
    else:
        post_cards = []

    ev_u = float(probs["ev_per_unit"])
    p_post = float(probs["p_post"])
    if is_pair:
        p_hi = float(probs["p_high"])
        p_lo = float(probs["p_low"])
        win_txt = f"买大 {p_hi*100:.1f}% / 买小 {p_lo*100:.1f}%"
        post_rule = "对子门柱：撞柱赔 3 倍！"
    else:
        p_win = float(probs["p_win"])
        win_txt = f"射中 {p_win*100:.1f}%"
        post_rule = f"跨度 {max(0, r_hi - r_lo - 1)} 格 · 撞柱赔 2 倍"

    table = {
        "kind": "in_between",
        "round_idx": max(1, int(env.round_idx)) if env.done else int(env.round_idx) + 1,
        "cards_remaining": int(52 - env.deck_pos),
        "pot": round(float(env.pot), 2),
        "cash": [round(float(env.cash[0]), 2), round(float(env.cash[1]), 2)],
        "equity": [round(float(env.cumulative_payoffs[0]), 2), round(float(env.cumulative_payoffs[1]), 2)],
        "posts": post_cards,
        "posts_ranks": [_inbetween_rank_to_str(r_lo), _inbetween_rank_to_str(r_hi)],
        "is_pair": is_pair,
        "post_rule": post_rule,
        "last_shot": last_snapshot,
    }
    telemetry = [
        {"label": "当前牌型与跨度", "value": f"{_inbetween_rank_to_str(r_lo)} — {_inbetween_rank_to_str(r_hi)} ({'对子' if is_pair else f'中空 {max(0, r_hi-r_lo-1)} 格'})", "tone": "warn" if is_pair else "neutral"},
        {"label": "精确条件胜率", "value": win_txt, "tone": "good" if ev_u > 0.1 else ("bad" if ev_u < 0 else "neutral")},
        {"label": "精确撞柱概率", "value": f"{p_post*100:.1f}% ({'赔3倍' if is_pair else '赔2倍'})", "tone": "bad" if p_post > 0.14 else "neutral"},
        {"label": "单位下注精确 EV", "value": f"{ev_u:+.3f} / 单位", "tone": "good" if ev_u > 0.02 else ("bad" if ev_u < -0.02 else "neutral")},
        {"label": "牌靴剩余张数", "value": f"{52 - env.deck_pos} / 52 张", "tone": "neutral"},
    ]
    return table, telemetry


def _ser_banker_niuniu(env: Any, reveal_all: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    p0_cards = [_card52_obj(c, hidden=False, tag=("第5张" if i == 4 else "")) for i, c in enumerate(env.hands[0])]
    p1_cards = [_card52_obj(c, hidden=(not reveal_all), tag=("第5张" if i == 4 else "")) for i, c in enumerate(env.hands[1])]
    stage_names = {0: "阶段 1：P0 盲选抢庄倍率", 1: "阶段 1：P1 盲选抢庄倍率", 2: "阶段 2：闲家选择压注倍率", 3: "阶段 3：发第 5 张牌比牌结算"}

    p0_rank_txt = ""
    p1_rank_txt = ""
    if len(env.hands[0]) == 5:
        cat0, m0, _, _ = evaluate_niuniu_5(env.hands[0])
        cat1, m1, _, _ = evaluate_niuniu_5(env.hands[1])
        p0_rank_txt = NIUNIU_CAT_ZH.get(cat0, f"牌型{cat0}")
        p1_rank_txt = NIUNIU_CAT_ZH.get(cat1, f"牌型{cat1}") if reveal_all else ""

    actor = env.current_player if not env.done else 0
    s4 = env.stats4[actor]
    p_niu7p = float(sum(s4[2:5]))
    p_niuniu = float(s4[3] + s4[4])
    exp_m = float(s4[5])

    table = {
        "kind": "banker_niuniu",
        "stage": int(env.stage),
        "stage_label": stage_names.get(env.stage, ""),
        "p0_cards": p0_cards,
        "p1_cards": p1_cards,
        "p0_rank": p0_rank_txt,
        "p1_rank": p1_rank_txt,
        "bids": list(env.bids),
        "banker": int(env.banker),
        "banker_mult": int(env.banker_mult),
        "player_mult": int(env.player_mult),
        "payoffs": [round(float(env.cumulative_payoffs[0]), 2), round(float(env.cumulative_payoffs[1]), 2)],
    }
    telemetry = [
        {"label": "当前阶段", "value": stage_names.get(env.stage, "已结算"), "tone": "neutral"},
        {"label": "当前行动方4张预期倍率", "value": f"E[M_牌型] = {exp_m:.2f}x", "tone": "good" if exp_m >= 1.55 else ("bad" if exp_m <= 1.20 else "neutral")},
        {"label": "凑成牛七及以上概率", "value": f"{p_niu7p*100:.1f}% (牛牛/五花 {p_niuniu*100:.1f}%)", "tone": "good" if p_niu7p >= 0.4 else "neutral"},
        {"label": "定庄与总杠杆", "value": ("待定庄" if env.banker < 0 else (f"P{env.banker} 坐庄 ({env.banker_mult}x) · 待闲家压注" if env.stage < 3 else f"P{env.banker} 坐庄 ({env.banker_mult}x) · 闲压 {env.player_mult}x")), "tone": "warn" if env.banker >= 0 else "neutral"},
    ]
    return table, telemetry


def _ser_hulhe(env: Any, reveal_all: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    n_board = [0, 3, 4, 5][min(env.street, 3)]
    street_zh = ["翻牌前 (Preflop · 小注2)", "翻牌圈 (Flop · 小注2)", "转牌圈 (Turn · 大注4)", "河牌圈 (River · 大注4)"][min(env.street, 3)]
    board_cards = [_card52_obj(c, hidden=False) for c in env.board_all[:n_board]]
    p0_hole = [_card52_obj(c, hidden=False) for c in env.hole[0]]
    p1_hole = [_card52_obj(c, hidden=(not reveal_all)) for c in env.hole[1]]

    p0_cat = ""
    p1_cat = ""
    if n_board >= 3:
        s0 = evaluate_holdem(list(env.hole[0]) + list(env.board_all[:n_board]))
        p0_cat = HOLDEM_CAT_ZH[s0 >> 20]
        if reveal_all:
            s1 = evaluate_holdem(list(env.hole[1]) + list(env.board_all[:n_board]))
            p1_cat = HOLDEM_CAT_ZH[s1 >> 20]

    actor = env.current_player if not env.done else 0
    eq = float(holdem_mc_equity(env.hole[actor], env.board_all[:n_board], np.random.default_rng(12345), n_samples=60))
    pot = float(env.contrib[0] + env.contrib[1])
    to_call = max(0.0, float(env.street_contrib[1 - actor] - env.street_contrib[actor]))
    pot_odds = to_call / max(1e-6, pot + to_call)

    table = {
        "kind": "hulhe",
        "street": int(env.street),
        "street_label": street_zh,
        "board": board_cards,
        "p0_cards": p0_hole,
        "p1_cards": p1_hole,
        "p0_cat": p0_cat,
        "p1_cat": p1_cat,
        "button": int(env.button),
        "pot": round(pot, 1),
        "contrib": [round(float(env.contrib[0]), 1), round(float(env.contrib[1]), 1)],
        "street_contrib": [round(float(env.street_contrib[0]), 1), round(float(env.street_contrib[1]), 1)],
        "raises_this_street": int(env.raises_this_street),
        "to_call": round(to_call, 1),
        "payoffs": [round(float(env.cumulative_payoffs[0]), 2), round(float(env.cumulative_payoffs[1]), 2)],
    }
    telemetry = [
        {"label": "当前街与加注封顶", "value": f"{street_zh.split(' ')[0]} · 已加注 {env.raises_this_street}/4 次", "tone": "warn" if env.raises_this_street >= 3 else "neutral"},
        {"label": "总底池 / 需跟注", "value": f"底池 {pot:.0f} · 已结束" if env.done else f"底池 {pot:.0f} · 需跟 {to_call:.0f}", "tone": "neutral"},
        {"label": f"P{actor} 蒙特卡洛胜率 (MC Equity)", "value": f"{eq*100:.1f}%", "tone": "good" if eq >= 0.58 else ("bad" if eq <= 0.38 else "neutral")},
        {"label": "当前底池赔率门槛", "value": "已结束" if env.done else (f"{pot_odds*100:.1f}%" if to_call > 0 else "免费过牌 (0%)"), "tone": "neutral" if env.done else ("good" if eq > pot_odds else "bad")},
    ]
    return table, telemetry


def _ser_show_hand(env: Any, reveal_all: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    n_vis = min(5, env.street + 2)
    p0_cards = [
        _card28_obj(env.hands[0][i], hidden=False, tag=("底牌" if i == 0 else f"明{i}"))
        for i in range(n_vis)
    ]
    p1_cards = [
        _card28_obj(env.hands[1][i], hidden=(i == 0 and not reveal_all), tag=("底牌" if i == 0 else f"明{i}"))
        for i in range(n_vis)
    ]
    p0_cat = ""
    p1_cat = ""
    if n_vis == 5:
        p0_cat = SHOWHAND_CAT_ZH[evaluate_showhand_5(env.hands[0])[0]]
        if reveal_all:
            p1_cat = SHOWHAND_CAT_ZH[evaluate_showhand_5(env.hands[1])[0]]

    pot = float(env.contrib[0] + env.contrib[1])
    actor = env.current_player if not env.done else 0
    to_call = max(0.0, float(env.street_contrib[1 - actor] - env.street_contrib[actor]))
    strength = float(env._own_hand_strength_proxy(actor))

    table = {
        "kind": "show_hand",
        "street": int(env.street),
        "street_label": f"第 {env.street + 1} 轮发牌 (共 {n_vis} 张 · 28张真规：同花>葫芦)",
        "p0_cards": p0_cards,
        "p1_cards": p1_cards,
        "p0_cat": p0_cat,
        "p1_cat": p1_cat,
        "speaker": int(env.street_speaker),
        "pot": round(pot, 1),
        "contrib": [round(float(env.contrib[0]), 1), round(float(env.contrib[1]), 1)],
        "stacks": [round(50.0 - float(env.contrib[0]), 1), round(50.0 - float(env.contrib[1]), 1)],
        "to_call": round(to_call, 1),
        "all_in_triggered": bool(env.all_in_triggered),
        "payoffs": [round(float(env.cumulative_payoffs[0]), 2), round(float(env.cumulative_payoffs[1]), 2)],
    }
    telemetry = [
        {"label": "明牌大先说话", "value": f"本轮 P{env.street_speaker} 明牌领先先行动", "tone": "neutral"},
        {"label": "底池 / 剩余有效筹码", "value": f"池 {pot:.0f} · P0余 {50-env.contrib[0]:.0f} / P1余 {50-env.contrib[1]:.0f}", "tone": "warn" if env.all_in_triggered else "neutral"},
        {"label": f"P{actor} 已知牌力估值", "value": f"{strength*100:.1f} / 100", "tone": "good" if strength >= 0.6 else ("bad" if strength <= 0.3 else "neutral")},
        {"label": "梭哈状态", "value": "已触发 All-in 梭哈!" if env.all_in_triggered else ("本轮允许梭哈" if (env.street >= 2 or min(50-env.contrib[0], 50-env.contrib[1]) <= 20) else "常规加注轮"), "tone": "warn" if env.all_in_triggered else "neutral"},
    ]
    return table, telemetry


def _ser_zha_jin_hua(env: Any, reveal_all: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    p0_vis = bool(env.seen[0]) or reveal_all
    p1_vis = reveal_all
    p0_cards = [_card52_obj(c, hidden=(not p0_vis)) for c in env.hands[0]]
    p1_cards = [_card52_obj(c, hidden=(not p1_vis)) for c in env.hands[1]]

    def _zjh_label(hand: List[int]) -> str:
        cat, _, _, _, is_235 = evaluate_zjh_hand(hand)
        if is_235:
            return "特殊 2-3-5 (管豹子)"
        return ZJH_CAT_ZH[cat]

    p0_cat = _zjh_label(env.hands[0]) if p0_vis else "未看牌 (闷牌半注)"
    p1_cat = _zjh_label(env.hands[1]) if p1_vis else ("已看牌" if env.seen[1] else "未看牌 (闷牌)")

    pot = float(env.contrib[0] + env.contrib[1])
    stake_val = [1.0, 2.0, 4.0, 8.0][min(env.stake_idx, 3)]
    actor = env.current_player if not env.done else 0
    call_cost = stake_val * (2.0 if env.seen[actor] else 1.0)
    compare_cost = 2.0 * call_cost

    table = {
        "kind": "zha_jin_hua",
        "round_num": int(env.current_round),
        "max_rounds": int(env.max_rounds),
        "p0_cards": p0_cards,
        "p1_cards": p1_cards,
        "seen": [bool(env.seen[0]), bool(env.seen[1])],
        "p0_cat": p0_cat,
        "p1_cat": p1_cat,
        "pot": round(pot, 1),
        "contrib": [round(float(env.contrib[0]), 1), round(float(env.contrib[1]), 1)],
        "stake_unit": stake_val,
        "call_cost": call_cost,
        "compare_cost": compare_cost,
        "payoffs": [round(float(env.cumulative_payoffs[0]), 2), round(float(env.cumulative_payoffs[1]), 2)],
    }
    telemetry = [
        {"label": "当前轮次 / 封顶", "value": f"第 {min(int(env.current_round), int(env.max_rounds))} / {env.max_rounds} 轮", "tone": "warn" if env.current_round >= 10 else "neutral"},
        {"label": "闷/看状态", "value": f"P0 {'已看牌' if env.seen[0] else '闷牌'} · P1 {'已看牌' if env.seen[1] else '闷牌'}", "tone": "neutral"},
        {"label": "当前基础档 / 跟注 / 比牌成本", "value": f"基础 {stake_val:.0f} · 跟注 {call_cost:.0f} · 比牌 {compare_cost:.0f}", "tone": "neutral"},
        {"label": "底池总额", "value": f"{pot:.0f} 筹码 ({'2-3-5管豹子开启' if getattr(env, 'enable_235', True) else '2-3-5管豹子关闭'})", "tone": "good" if pot >= 20 else "neutral"},
    ]
    return table, telemetry


def _ser_liars_dice(env: Any, reveal_all: bool, mode: str = "human_vs_ai") -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    p0_dice = [int(x) for x in env.dice[0]]
    p1_dice = [int(x) for x in env.dice[1]]
    last_bid_obj = None
    highlight_face = -1
    highlight_wild = False
    if env.last_action >= 0:
        q, f, is_zhai = decode_bid(env.last_action)
        last_bid_obj = {
            "action_id": int(env.last_action),
            "quantity": int(q),
            "is_zhai": bool(is_zhai),
            "face": int(f),
            "bidder": int(env.last_bidder),
            "label": f"{q} 个 {f} 点（{'斋 · 1不百搭' if is_zhai else '普通 · 1点万能'}）",
        }
        highlight_face = int(f)
        highlight_wild = (not is_zhai)

    # Count matching dice when revealed
    p0_match = sum(1 for d in p0_dice if d == highlight_face or (highlight_wild and d == 1)) if highlight_face > 0 else 0
    total_match = (
        sum(1 for d in (p0_dice + p1_dice) if d == highlight_face or (highlight_wild and d == 1))
        if (highlight_face > 0 and reveal_all) else None
    )

    bid_tape = []
    for bidder, aid in env.bid_history[-10:]:
        q, f, is_zhai = decode_bid(aid)
        bid_tape.append({
            "bidder": int(bidder),
            "label": f"P{bidder}: {q}×{f}{'斋' if is_zhai else ''}",
            "is_zhai": bool(is_zhai),
        })

    table = {
        "kind": "liars_dice",
        "p0_dice": p0_dice,
        "p1_dice": p1_dice if reveal_all else [0, 0, 0, 0, 0],
        "p1_hidden": not reveal_all,
        "zhai_ever_called": bool(env.zhai_ever_called),
        "last_bid": last_bid_obj,
        "bid_tape": bid_tape,
        "highlight_face": highlight_face,
        "highlight_wild": highlight_wild,
        "total_match": total_match,
        "payoffs": [round(float(env.cumulative_payoffs[0]), 2), round(float(env.cumulative_payoffs[1]), 2)],
    }
    p0_ref = "我方" if mode == "human_vs_ai" else "P0 "
    telemetry = [
        {"label": "1 点赖子状态", "value": "已叫斋（1点不再百搭）" if (last_bid_obj and last_bid_obj["is_zhai"]) else "普通模式（1点万能百搭）", "tone": "warn" if (last_bid_obj and last_bid_obj["is_zhai"]) else "good"},
        {"label": "当前桌面最高叫点", "value": last_bid_obj["label"] if last_bid_obj else "尚未叫点（首家自由开叫）", "tone": "neutral"},
        {"label": f"{p0_ref}手牌直接贡献", "value": f"含 {p0_match} 颗目标点 (共5颗)" if highlight_face > 0 else f"{p0_ref}含 {p0_dice.count(1)} 颗万能 1 点", "tone": "good" if p0_match >= 3 else "neutral"},
        {"label": "开盅实点统计", "value": f"全场实际共 {total_match} 颗！" if total_match is not None else "开盅前对手骰盅保密", "tone": "good" if (total_match is not None and last_bid_obj and total_match >= last_bid_obj["quantity"]) else ("bad" if total_match is not None else "neutral")},
    ]
    return table, telemetry


def build_legal_actions_payload(env: BaseGameEnv, state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build structured legal action buttons for the frontend."""
    mask = state["action_mask"]
    legal = np.flatnonzero(mask)
    out = []
    for a in legal:
        aid = int(a)
        raw = env.action_names[aid]
        item: Dict[str, Any] = {
            "id": aid,
            "raw_name": raw,
            "label": action_zh_label(env.name, aid, raw),
        }
        if env.name == "liars_dice":
            if aid == CHALLENGE_ACTION:
                item["is_challenge"] = True
            else:
                q, f, is_zhai = decode_bid(aid)
                item["is_challenge"] = False
                item["quantity"] = int(q)
                item["is_zhai"] = bool(is_zhai)
                item["face"] = int(f)
        out.append(item)
    return out

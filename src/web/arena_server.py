"""Zero-dependency HTTP server and session engine for the 7-Game RL Interactive Web Arena."""

from __future__ import annotations

import json
import mimetypes
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np

from ..agents import BaseAgent
from ..envs import ALL_GAMES, BaseGameEnv, make_env
from ..envs.blackjack import _hand_value as bj_hand_value
from ..evaluation.analysis import load_trained_agents
from .serializers import (
    _bj_rg_card_obj,
    _card52_obj,
    action_zh_label,
    build_legal_actions_payload,
    format_action_probs,
    serialize_game_state,
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

GAME_META: List[Dict[str, Any]] = [
    {
        "id": "blackjack",
        "name": "21点",
        "en": "Blackjack (6-Deck S17)",
        "num_players": 1,
        "default_p0": "PPO-CountSizer",
        "default_p1": "Heuristic",
        "default_coach": "PPO-CountSizer",
        "tag": "6副牌靴·算牌注码",
    },
    {
        "id": "hulhe",
        "name": "限注德扑",
        "en": "Heads-Up Limit Hold'em",
        "num_players": 2,
        "default_p0": "Masked-PPO",
        "default_p1": "Deep-CFR",
        "default_coach": "Masked-PPO",
        "tag": "WSOP单挑·4次加注封顶",
    },
    {
        "id": "show_hand",
        "name": "港式梭哈",
        "en": "HK Show Hand (28-Card)",
        "num_players": 2,
        "default_p0": "Masked-PPO",
        "default_p1": "Deep-CFR",
        "default_coach": "Masked-PPO",
        "tag": "28张真规·同花>葫芦",
    },
    {
        "id": "zha_jin_hua",
        "name": "炸金花",
        "en": "Zha Jin Hua",
        "num_players": 2,
        "default_p0": "Masked-PPO",
        "default_p1": "Heuristic",
        "default_coach": "Masked-PPO",
        "tag": "闷看双态·比牌·235",
    },
    {
        "id": "liars_dice",
        "name": "大话骰",
        "en": "Liar's Dice (10 Dice)",
        "num_players": 2,
        "default_p0": "Masked-PPO",
        "default_p1": "Heuristic",
        "default_coach": "Masked-PPO",
        "tag": "10骰111动作·叫斋切换",
    },
    {
        "id": "in_between",
        "name": "射龙门",
        "en": "In-Between (52-Card Shoe)",
        "num_players": 2,
        "default_p0": "Masked-PPO",
        "default_p1": "Heuristic",
        "default_coach": "Masked-PPO",
        "tag": "连续发牌·2x/3x撞柱",
    },
    {
        "id": "banker_niuniu",
        "name": "抢庄牛牛",
        "en": "Banker Niu Niu",
        "num_players": 2,
        "default_p0": "Deep-CFR",
        "default_p1": "Masked-PPO",
        "default_coach": "Deep-CFR",
        "tag": "明4抢庄·最高100倍",
    },
]

BJ_OUTCOME_ZH = {
    "player_natural_bj": "天生 21 点 (3:2 赔付!)",
    "dealer_natural_bj": "庄家天生 21 点",
    "push_bj": "双方 21 点平局 (Push)",
    "settled": "本手结算完成",
}

IB_OUTCOME_ZH = {
    "pass": "选择过牌 (Pass)",
    "goal": "射中龙门！赢取注码",
    "miss": "射偏门外，失注进底池",
    "hit_post_2x": "惨烈撞柱！双倍赔付底池 (-2x)",
    "pair_hit_post_3x": "对子撞柱！三倍赔付底池 (-3x)",
    "pair_high_win": "对子买大猜中！赢取注码",
    "pair_high_lose": "对子买大猜错，失注进底池",
    "pair_low_win": "对子买小猜中！赢取注码",
    "pair_low_lose": "对子买小猜错，失注进底池",
}


class ArenaManager:
    """Thread-safe game session & model registry backing the Web Arena."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._lock = threading.Lock()
        self._agent_cache: Dict[str, Dict[str, BaseAgent]] = {}
        self._seed_counter = 202600

        # Active single-user local session
        self.game_name: str = "zha_jin_hua"
        self.mode: str = "human_vs_ai"  # "human_vs_ai" | "ai_vs_ai"
        self.p0_name: str = "Masked-PPO"
        self.p1_name: str = "Masked-PPO"
        self.coach_name: str = "Masked-PPO"
        self.god_mode: bool = False
        self.coach_enabled: bool = True
        self.env: Optional[BaseGameEnv] = None
        self.state: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.last_snapshot: Optional[Dict[str, Any]] = None
        self.last_ai_trace: Optional[Dict[str, Any]] = None
        self.current_seed: int = 202601

        # Initialize default session lazily on first request or explicit call
        self.new_session(game_name="blackjack", mode="human_vs_ai", seed=202601)

    def get_agents(self, game_name: str) -> Dict[str, BaseAgent]:
        if game_name not in self._agent_cache:
            self._agent_cache[game_name] = load_trained_agents(game_name, device=self.device, seed=777)
        return self._agent_cache[game_name]

    def get_catalog(self) -> Dict[str, Any]:
        games = []
        for meta in GAME_META:
            gid = meta["id"]
            ags = self.get_agents(gid)
            games.append({**meta, "agents": list(ags.keys())})
        return {"games": games}

    def _safe_agent_probs(self, ag: BaseAgent, state: Dict[str, Any]) -> np.ndarray:
        mask = state["action_mask"]
        try:
            probs = np.asarray(ag.action_probs(state), dtype=np.float64)
            probs = np.where(mask, np.maximum(probs, 0.0), 0.0)
            s = float(probs.sum())
            if s > 1e-12:
                return probs / s
        except Exception:
            pass
        probs = np.zeros(len(mask), dtype=np.float64)
        a = ag.act(state, deterministic=True)
        probs[a] = 1.0
        return probs

    def _step_env_with_snapshot(
        self,
        action: int,
        actor_label: str,
        actor_probs_list: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        assert self.env is not None and self.state is not None
        g = self.env.name
        actor_before = self.env.current_player
        # For In-Between, capture deck_pos before step so we can inspect drawn 3rd card
        ib_deck_pos_before = self.env.deck_pos if g == "in_between" else -1
        ib_posts_cards_before = None
        if g == "in_between" and ib_deck_pos_before >= 2:
            c_a = int(self.env.deck[ib_deck_pos_before - 2])
            c_b = int(self.env.deck[ib_deck_pos_before - 1])
            ra = 1 if (c_a >> 2) == 12 else (c_a >> 2) + 2
            rb = 1 if (c_b >> 2) == 12 else (c_b >> 2) + 2
            ib_posts_cards_before = (
                [_card52_obj(c_a, tag="左门柱"), _card52_obj(c_b, tag="右门柱")]
                if ra <= rb
                else [_card52_obj(c_b, tag="左门柱"), _card52_obj(c_a, tag="右门柱")]
            )

        # For Blackjack, capture hands right before settlement clears them into next bet phase
        bj_prev_dealer = list(self.env.dealer_cards) if g == "blackjack" else []
        bj_prev_hands = [list(h) for h in self.env.player_hands] if g == "blackjack" else []
        bj_prev_bets = list(self.env.hand_bets) if g == "blackjack" else []

        next_state, rewards, done, info = self.env.step(action)

        # Build settlement snapshots for multi-hand games (Blackjack & In-Between)
        if g == "blackjack":
            if info.get("hand_settled"):
                d_cards_now = list(self.env.dealer_cards) if self.env.dealer_cards else bj_prev_dealer
                dt, ds = bj_hand_value(d_cards_now) if d_cards_now else (0, False)
                p_hands_now = self.env.player_hands if self.env.player_hands else bj_prev_hands
                p_bets_now = self.env.hand_bets if self.env.hand_bets else bj_prev_bets
                hands_ser = []
                for hi, h in enumerate(p_hands_now):
                    t, s = bj_hand_value(h)
                    surr = bool(self.env.hand_surrendered[hi]) if hi < len(self.env.hand_surrendered) else False
                    hands_ser.append({
                        "index": hi,
                        "cards": [_bj_rg_card_obj(rg, hi * 7 + j + 2, hidden=False) for j, rg in enumerate(h)],
                        "total_label": "爆牌" if t > 21 else ("投降" if surr else ("21点!" if t == 21 else ("软" if s else "硬") + f" {t}点")),
                        "bet": float(p_bets_now[hi]) if hi < len(p_bets_now) else 1.0,
                        "active": False,
                    })
                raw_out = str(info.get("outcome", "settled"))
                hpnl = float(info.get("hand_pnl", rewards[0]))
                out_zh = BJ_OUTCOME_ZH.get(raw_out, f"结算 {'赢' if hpnl > 0 else ('平' if hpnl == 0 else '负')} {hpnl:+.1f}")
                if raw_out == "settled":
                    out_zh = f"{'玩家胜' if hpnl > 0 else ('平局' if hpnl == 0 else '庄家胜')} ({hpnl:+.1f})"
                self.last_snapshot = {
                    "dealer_cards": [_bj_rg_card_obj(rg, i, hidden=False) for i, rg in enumerate(d_cards_now)],
                    "dealer_total": f"{'软 ' if ds else ''}{dt} 点",
                    "player_hands": hands_ser,
                    "outcome_zh": out_zh,
                    "hand_pnl": round(hpnl, 2),
                }
            elif self.env.phase == "play":
                self.last_snapshot = None
        elif g == "in_between":
            r3 = int(info.get("r3", -1))
            shot_card = _card52_obj(int(self.env.deck[ib_deck_pos_before]), tag="第3张") if (r3 > 0 and ib_deck_pos_before < 52) else None
            out_code = str(info.get("outcome", "pass"))
            self.last_snapshot = {
                "actor": int(actor_before),
                "actor_label": actor_label,
                "posts_cards": ib_posts_cards_before,
                "shot_card": shot_card,
                "action_label": action_zh_label(g, action, self.env.action_names[action]),
                "bet": round(float(info.get("bet", 0.0)), 2),
                "raw_pnl": round(float(info.get("raw_hand_pnl", 0.0)), 2),
                "outcome": out_code,
                "outcome_zh": IB_OUTCOME_ZH.get(out_code, out_code),
            }

        act_zh = action_zh_label(g, action, self.env.action_names[action])
        rew_list = [round(float(x), 2) for x in rewards]
        note = ""
        if g == "blackjack" and info.get("hand_settled"):
            note = self.last_snapshot["outcome_zh"] if self.last_snapshot else ""
        elif g == "in_between":
            note = f"{self.last_snapshot['outcome_zh']} ({self.last_snapshot['raw_pnl']:+.1f})"
        elif done:
            if self.env.num_players == 2:
                p0_pay = float(self.env.cumulative_payoffs[0])
                note = f"对局结束：P0 {'胜' if p0_pay > 0 else ('平' if p0_pay == 0 else '负')} ({p0_pay:+.1f})"

        entry = {
            "step": int(self.env.step_count),
            "player": int(actor_before),
            "actor_label": actor_label,
            "action_id": int(action),
            "action_label": act_zh,
            "rewards": rew_list,
            "note": note,
            "top_probs": actor_probs_list[:4] if actor_probs_list else None,
        }
        self.history.append(entry)
        self.state = next_state
        return entry

    def _auto_advance_ai_in_human_mode(self) -> None:
        """In human_vs_ai mode for 2-player games, advance opponent P1 turns automatically."""
        assert self.env is not None and self.state is not None
        if self.mode != "human_vs_ai" or self.env.num_players == 1:
            return
        ags = self.get_agents(self.game_name)
        opp = ags[self.p1_name]
        guard = 0
        while not self.env.done and self.env.current_player == 1 and guard < 60:
            guard += 1
            probs = self._safe_agent_probs(opp, self.state)
            mask = self.state["action_mask"]
            probs_list = format_action_probs(self.game_name, self.env.action_names, probs, mask, top_k=8)
            det = self.p1_name not in ("Random",)
            act = opp.act(self.state, deterministic=det)
            self.last_ai_trace = {
                "who": f"对手 P1 ({self.p1_name})",
                "player": 1,
                "chosen_id": int(act),
                "chosen_label": action_zh_label(self.game_name, act, self.env.action_names[act]),
                "probs": probs_list,
            }
            self._step_env_with_snapshot(act, f"AI P1 ({self.p1_name})", probs_list)

    def new_session(
        self,
        game_name: str,
        mode: str = "human_vs_ai",
        p0_name: Optional[str] = None,
        p1_name: Optional[str] = None,
        coach_name: Optional[str] = None,
        seed: Optional[int] = None,
        god_mode: Optional[bool] = None,
        coach_enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if game_name not in ALL_GAMES:
                raise ValueError(f"Unknown game: {game_name}")
            meta = next(m for m in GAME_META if m["id"] == game_name)
            ags = self.get_agents(game_name)
            avail = list(ags.keys())

            self.game_name = game_name
            self.mode = mode if mode in ("human_vs_ai", "ai_vs_ai") else "human_vs_ai"
            self.p0_name = p0_name if (p0_name in ags) else (meta["default_p0"] if meta["default_p0"] in ags else avail[0])
            self.p1_name = p1_name if (p1_name in ags) else (meta["default_p1"] if meta["default_p1"] in ags else avail[-1])
            self.coach_name = coach_name if (coach_name in ags) else (meta["default_coach"] if meta["default_coach"] in ags else avail[-1])
            if god_mode is not None:
                self.god_mode = bool(god_mode)
            else:
                self.god_mode = (self.mode == "ai_vs_ai")
            if coach_enabled is not None:
                self.coach_enabled = bool(coach_enabled)

            if seed is None:
                self._seed_counter += 1
                self.current_seed = self._seed_counter
            else:
                self.current_seed = int(seed)

            self.env = make_env(game_name, seed=self.current_seed)
            self.state = self.env.reset(seed=self.current_seed)
            self.history = []
            self.last_snapshot = None
            self.last_ai_trace = None

            self._auto_advance_ai_in_human_mode()
            return self._build_payload()

    def human_act(self, action_id: int) -> Dict[str, Any]:
        with self._lock:
            assert self.env is not None and self.state is not None
            if self.env.done:
                return self._build_payload()
            if self.mode != "human_vs_ai":
                raise ValueError("Current session is in ai_vs_ai mode; use step_ai instead.")
            if self.env.num_players == 2 and self.env.current_player != 0:
                self._auto_advance_ai_in_human_mode()
                return self._build_payload()

            self._step_env_with_snapshot(int(action_id), "玩家 (Human)")
            self._auto_advance_ai_in_human_mode()
            return self._build_payload()

    def step_ai(self) -> Dict[str, Any]:
        with self._lock:
            assert self.env is not None and self.state is not None
            if self.env.done:
                return self._build_payload()
            ags = self.get_agents(self.game_name)
            cp = self.env.current_player
            ag_name = self.p0_name if cp == 0 else self.p1_name
            ag = ags[ag_name]
            probs = self._safe_agent_probs(ag, self.state)
            mask = self.state["action_mask"]
            probs_list = format_action_probs(self.game_name, self.env.action_names, probs, mask, top_k=8)
            det = ag_name not in ("Random",)
            act = ag.act(self.state, deterministic=det)
            self.last_ai_trace = {
                "who": f"P{cp} ({ag_name})",
                "player": int(cp),
                "chosen_id": int(act),
                "chosen_label": action_zh_label(self.game_name, act, self.env.action_names[act]),
                "probs": probs_list,
            }
            self._step_env_with_snapshot(act, f"AI P{cp} ({ag_name})", probs_list)
            return self._build_payload()

    def update_options(
        self,
        god_mode: Optional[bool] = None,
        coach_enabled: Optional[bool] = None,
        coach_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if god_mode is not None:
                self.god_mode = bool(god_mode)
            if coach_enabled is not None:
                self.coach_enabled = bool(coach_enabled)
            if coach_name is not None:
                ags = self.get_agents(self.game_name)
                if coach_name in ags:
                    self.coach_name = coach_name
            return self._build_payload()

    def get_state_payload(self) -> Dict[str, Any]:
        with self._lock:
            return self._build_payload()

    def _build_payload(self) -> Dict[str, Any]:
        assert self.env is not None and self.state is not None
        table, telemetry = serialize_game_state(
            self.env,
            mode=self.mode,
            god_mode=self.god_mode,
            last_snapshot=self.last_snapshot,
        )
        legal_actions = [] if self.env.done else build_legal_actions_payload(self.env, self.state)

        # Live probability preview panel:
        # - In human_vs_ai + coach_enabled + human turn: compute Coach recommendation probs!
        # - In ai_vs_ai + not done: compute preview probs of current_player's AI!
        live_probs_panel: Optional[Dict[str, Any]] = None
        if not self.env.done:
            ags = self.get_agents(self.game_name)
            mask = self.state["action_mask"]
            if self.mode == "human_vs_ai" and self.coach_enabled:
                coach = ags[self.coach_name]
                probs = self._safe_agent_probs(coach, self.state)
                plist = format_action_probs(self.game_name, self.env.action_names, probs, mask, top_k=8)
                live_probs_panel = {
                    "title": f"AI 实时建议 · {self.coach_name}",
                    "subtitle": "当前合法动作下的策略分布（越高越推荐）",
                    "probs": plist,
                }
            elif self.mode == "ai_vs_ai":
                cp = self.env.current_player
                ag_name = self.p0_name if cp == 0 else self.p1_name
                ag = ags[ag_name]
                probs = self._safe_agent_probs(ag, self.state)
                plist = format_action_probs(self.game_name, self.env.action_names, probs, mask, top_k=8)
                live_probs_panel = {
                    "title": f"即将行动方 P{cp} · {ag_name}",
                    "subtitle": "当前决策步策略概率分布",
                    "probs": plist,
                }

        return {
            "game": self.game_name,
            "display_name": self.env.display_name,
            "num_players": self.env.num_players,
            "mode": self.mode,
            "p0_name": self.p0_name,
            "p1_name": self.p1_name,
            "coach_name": self.coach_name,
            "god_mode": self.god_mode,
            "coach_enabled": self.coach_enabled,
            "seed": self.current_seed,
            "done": bool(self.env.done),
            "current_player": int(self.env.current_player),
            "step_count": int(self.env.step_count),
            "payoffs": [round(float(x), 2) for x in self.env.cumulative_payoffs],
            "table": table,
            "telemetry": telemetry,
            "legal_actions": legal_actions,
            "live_probs": live_probs_panel,
            "last_ai_trace": self.last_ai_trace,
            "history": self.history[-24:],
        }


def make_handler(manager: ArenaManager):
    class ArenaHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet except real errors
            pass

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: str) -> None:
            if not os.path.isfile(path):
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            ctype, _ = mimetypes.guess_type(path)
            if ctype is None:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                self._send_file(os.path.join(STATIC_DIR, "index.html"))
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):].lstrip("/")
                safe = os.path.normpath(os.path.join(STATIC_DIR, rel))
                if not safe.startswith(os.path.abspath(STATIC_DIR)):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(safe)
                return
            if path == "/api/catalog":
                self._send_json(manager.get_catalog())
                return
            if path == "/api/state":
                self._send_json(manager.get_state_payload())
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/session/new":
                    res = manager.new_session(
                        game_name=body.get("game", manager.game_name),
                        mode=body.get("mode", manager.mode),
                        p0_name=body.get("p0_name"),
                        p1_name=body.get("p1_name"),
                        coach_name=body.get("coach_name"),
                        seed=body.get("seed"),
                        god_mode=body.get("god_mode"),
                        coach_enabled=body.get("coach_enabled"),
                    )
                    self._send_json(res)
                    return
                if path == "/api/session/act":
                    res = manager.human_act(int(body["action_id"]))
                    self._send_json(res)
                    return
                if path == "/api/session/step_ai":
                    res = manager.step_ai()
                    self._send_json(res)
                    return
                if path == "/api/session/options":
                    res = manager.update_options(
                        god_mode=body.get("god_mode"),
                        coach_enabled=body.get("coach_enabled"),
                        coach_name=body.get("coach_name"),
                    )
                    self._send_json(res)
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Unknown POST endpoint")
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return ArenaHTTPHandler


def run_server(host: str = "127.0.0.1", port: int = 8080, device: str = "cpu") -> ThreadingHTTPServer:
    manager = ArenaManager(device=device)
    server = ThreadingHTTPServer((host, port), make_handler(manager))
    return server

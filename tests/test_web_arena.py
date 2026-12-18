"""Automated end-to-end API smoke test for all 7 games in the Interactive Web Arena."""

from __future__ import annotations

import json
import os
import threading
import urllib.request

from src.web.arena_server import run_server


def run_arena_smoke_tests() -> None:
    srv = run_server("127.0.0.1", 0, device="cpu")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def get(path: str):
        with urllib.request.urlopen(base + path) as r:
            return r.status, r.read()

    def post(path: str, payload: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    try:
        for p in ["/", "/static/styles.css", "/static/app.js"]:
            st, body = get(p)
            assert st == 200 and len(body) > 200, f"Failed static asset: {p}"

        st, raw = get("/api/catalog")
        assert st == 200
        cat = json.loads(raw.decode("utf-8"))
        games = [g["id"] for g in cat["games"]]
        assert len(games) == 7, f"Expected 7 games, got {games}"
        print(f"[PASS] Catalog loaded {len(games)} games: {games}")

        for g in games:
            # 1. Human vs AI with Coach enabled
            _, s = post(
                "/api/session/new",
                {"game": g, "mode": "human_vs_ai", "seed": 202611, "coach_enabled": True},
            )
            assert s["game"] == g and len(s["telemetry"]) >= 3
            turns = 0
            while not s["done"] and turns < 12:
                assert len(s["legal_actions"]) > 0
                aid = (
                    s["live_probs"]["probs"][0]["action_id"]
                    if s["live_probs"] and s["live_probs"]["probs"]
                    else s["legal_actions"][0]["id"]
                )
                _, s = post("/api/session/act", {"action_id": aid})
                turns += 1

            # Toggle options live
            _, s = post("/api/session/options", {"god_mode": True, "coach_enabled": False})
            assert s["god_mode"] is True and s["coach_enabled"] is False

            # 2. AI vs AI step-by-step with God-Mode
            _, s = post(
                "/api/session/new",
                {"game": g, "mode": "ai_vs_ai", "seed": 202622, "god_mode": True},
            )
            steps = 0
            while not s["done"] and steps < 25:
                _, s = post("/api/session/step_ai", {})
                steps += 1
            print(
                f"  [PASS] {g:14s} | human_turns={turns:2d} | ai_steps={steps:2d} "
                f"| done={str(s['done']):5s} | payoffs={s['payoffs']}"
            )
    finally:
        srv.shutdown()
        srv.server_close()

    print("ALL 7 WEB ARENA E2E TESTS PASSED!")


if __name__ == "__main__":
    run_arena_smoke_tests()

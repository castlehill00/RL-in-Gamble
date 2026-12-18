"""Capture genuine high-resolution Web Arena screenshots for all 7 games (Light Report + Dark Table).

Starts the local Arena HTTP server in-process and drives headless Edge/Chrome so everything
executes cleanly inside a single self-contained command.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlencode

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.web.arena_server import run_server


def find_browser() -> str:
    for path in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("No Chromium browser (Edge/Chrome) found for screenshot capture.")


def capture_url(browser: str, url: str, out_png: str, width: int = 1440, height: int = 920) -> None:
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    with tempfile.TemporaryDirectory() as user_data:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--user-data-dir={user_data}",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            "--virtual-time-budget=5000",
            f"--screenshot={os.path.abspath(out_png)}",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if res.returncode != 0 or not os.path.exists(out_png):
            raise RuntimeError(f"Screenshot failed for {url}: rc={res.returncode}, stderr={res.stderr[:400]}")


def main() -> None:
    with open(os.path.join("results", "analysis", "replays_and_diagnostics.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    replays = data["replays"]
    browser = find_browser()
    print(f"Using headless browser: {browser}")

    srv = run_server("127.0.0.1", 0, device="cpu")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    time.sleep(0.5)

    out_dir = os.path.join("report", "figures")
    os.makedirs(out_dir, exist_ok=True)

    # 7 per-game Light Report Theme shots (matching the exact replay seeds in Section 4.1-4.7!)
    shots = [
        ("ui_blackjack.png", {
            "game": "blackjack", "mode": "ai_vs_ai", "p0": "PPO-CountSizer",
            "seed": replays["blackjack"]["seed"], "steps": replays["blackjack"]["screenshot_steps"],
            "god": "1", "theme": "light",
        }),
        ("ui_hulhe.png", {
            "game": "hulhe", "mode": "ai_vs_ai", "p0": "Masked-PPO", "p1": "Deep-CFR",
            "seed": replays["hulhe"]["seed"], "steps": replays["hulhe"]["screenshot_steps"],
            "god": "1", "theme": "light",
        }),
        ("ui_show_hand.png", {
            "game": "show_hand", "mode": "ai_vs_ai", "p0": "Masked-PPO", "p1": "Deep-CFR",
            "seed": replays["show_hand"]["seed"], "steps": replays["show_hand"]["screenshot_steps"],
            "god": "1", "theme": "light",
        }),
        ("ui_zha_jin_hua.png", {
            "game": "zha_jin_hua", "mode": "ai_vs_ai", "p0": "Masked-PPO", "p1": "Heuristic",
            "seed": replays["zha_jin_hua"]["seed"], "steps": replays["zha_jin_hua"]["screenshot_steps"],
            "god": "1", "theme": "light",
        }),
        ("ui_liars_dice.png", {
            "game": "liars_dice", "mode": "ai_vs_ai", "p0": "Masked-PPO", "p1": "Heuristic",
            "seed": replays["liars_dice"]["seed"], "steps": replays["liars_dice"]["screenshot_steps"],
            "god": "1", "theme": "light",
        }),
        ("ui_in_between.png", {
            "game": "in_between", "mode": "ai_vs_ai", "p0": "Masked-PPO", "p1": "Heuristic",
            "seed": replays["in_between"]["seed"], "steps": replays["in_between"]["screenshot_steps"],
            "god": "1", "theme": "light",
        }),
        ("ui_banker_niuniu.png", {
            "game": "banker_niuniu", "mode": "ai_vs_ai", "p0": "Deep-CFR", "p1": "Masked-PPO",
            "seed": replays["banker_niuniu"]["seed"], "steps": 3,
            "god": "1", "theme": "light",
        }),
        # Dark Casino Table Theme Human-vs-AI + Live AI Coach showcase (for Chapter 6!)
        ("ui_dark_human_coach.png", {
            "game": "liars_dice", "mode": "human_vs_ai", "p1": "Masked-PPO",
            "seed": 202619, "god": "0", "coach": "1", "theme": "dark",
        }),
        ("ui_dark_blackjack_human.png", {
            "game": "blackjack", "mode": "human_vs_ai",
            "seed": 202602, "god": "0", "coach": "1", "theme": "dark",
        }),
    ]

    try:
        for fname, params in shots:
            url = f"http://127.0.0.1:{port}/?{urlencode(params)}"
            out_png = os.path.join(out_dir, fname)
            capture_url(browser, url, out_png, width=1440, height=900)
            sz = os.path.getsize(out_png) // 1024
            print(f"  [CAPTURED] {fname:28s} ({sz:4d} KB) <- {params['game']} ({params['theme']})")
    finally:
        srv.shutdown()
        srv.server_close()

    print("All Web Arena UI screenshots captured successfully!")


if __name__ == "__main__":
    main()

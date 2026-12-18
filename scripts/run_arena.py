"""Launch the zero-dependency 7-Game RL Interactive Web Arena.

Usage:
    python -m scripts.run_arena --port 8080
    python scripts/run_arena.py --port 8080 --no-browser
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser

# Ensure workspace root is importable when invoked as `python scripts/run_arena.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.web.arena_server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="7-Game RL Gambling Interactive Web Arena")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Inference device")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open system browser")
    args = parser.parse_args()

    server = run_server(host=args.host, port=args.port, device=args.device)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 68)
    print(f"  7-Game RL Gambling Interactive Web Arena running at: {url}")
    print("  Modes: Human-vs-AI | AI-vs-AI God-Mode | Live AI Coach Telemetry")
    print("  Press Ctrl+C to stop.")
    print("=" * 68, flush=True)

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web Arena...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

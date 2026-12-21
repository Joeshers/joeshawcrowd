"""Zero-AI emergency Kill Switch CLI talking directly to TradingDaemon HTTP endpoints."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from typing import Any


def _call_daemon(host: str, port: int, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"http://{host}:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "http_status": exc.code, "error": body}
    except urllib.error.URLError as exc:
        return {"ok": False, "error": f"Daemon unreachable at {url}: {exc.reason}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emergency AI-free Kill Switch CLI for TradingDaemon.")
    parser.add_argument("--host", default=os.environ.get("TRADING_DAEMON_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TRADING_DAEMON_PORT", "8787")))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Fetch daemon status, positions, open orders, and active guardians.")
    sub.add_parser("cancel-all", help="Cancel all open orders.")
    sub.add_parser("pause", help="Pause all active Guardians.")
    sub.add_parser("resume", help="Resume all paused Guardians.")
    fl = sub.add_parser("flatten", help="Emergency flatten a trade/guardian by ID or --all.")
    fl.add_argument("--id", dest="target_id", default=None, help="Trade ID (TRD-...) or Guardian ID (GRD-...).")
    fl.add_argument("--all", action="store_true", help="Flatten all open trades.")

    args = parser.parse_args(argv)
    if args.cmd == "status":
        res = _call_daemon(args.host, args.port, "GET", "/api/state")
    elif args.cmd == "cancel-all":
        res = _call_daemon(args.host, args.port, "POST", "/api/emergency/cancel_all", {})
    elif args.cmd == "pause":
        res = _call_daemon(args.host, args.port, "POST", "/api/emergency/pause_guardians", {})
    elif args.cmd == "resume":
        res = _call_daemon(args.host, args.port, "POST", "/api/emergency/resume_guardians", {})
    elif args.cmd == "flatten":
        payload: dict[str, Any] = {"all": True} if args.all else {"id": args.target_id}
        res = _call_daemon(args.host, args.port, "POST", "/api/emergency/flatten", payload)
    else:
        res = {"ok": False, "error": f"Unknown command: {args.cmd}"}

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())

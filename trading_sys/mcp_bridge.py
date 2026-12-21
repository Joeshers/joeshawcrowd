"""Zero-dependency Python 3.13 stdio MCP server bridging Antigravity to TradingDaemon."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

# Ensure UTF-8 binary/text safety on Windows consoles
if hasattr(sys.stdin, "reconfigure"):
    try:
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass

DEFAULT_HOST = os.environ.get("TRADING_DAEMON_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("TRADING_DAEMON_PORT", "8787"))

INSTRUMENT_SCHEMA = {
    "type": "object",
    "description": "Single-leg (STK/OPT) or 2-leg combo (BAG) specification.",
    "properties": {
        "symbol": {"type": "string", "description": "Ticker symbol, e.g. QQQ"},
        "kind": {"type": "string", "enum": ["STK", "OPT", "BAG"]},
        "sec_type": {"type": "string", "enum": ["STK", "OPT"]},
        "expiry": {"type": "string", "description": "Option expiry YYYYMMDD or YYYY-MM-DD"},
        "strike": {"type": "number"},
        "right": {"type": "string", "enum": ["C", "P", "CALL", "PUT"]},
        "side": {"type": "string", "enum": ["BUY", "SELL"], "default": "BUY"},
        "ratio": {"type": "integer", "default": 1},
        "legs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sec_type": {"type": "string", "enum": ["STK", "OPT"]},
                    "symbol": {"type": "string"},
                    "expiry": {"type": "string"},
                    "strike": {"type": "number"},
                    "right": {"type": "string", "enum": ["C", "P"]},
                    "side": {"type": "string", "enum": ["BUY", "SELL"]},
                    "ratio": {"type": "integer", "default": 1},
                },
                "required": ["side"],
            },
        },
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_portfolio_snapshot",
        "description": "L0 read-only: Get account NLV/cash, open positions, working orders, staged tickets, and active Guardians.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "inspect_contract_quote",
        "description": "L0 read-only: Qualify contract/combo, fetch real-time Bid/Ask/Mid/Spread, freshness SLA, IV, and Greeks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **INSTRUMENT_SCHEMA["properties"],
                "model": {"type": "string", "enum": ["bsm", "american"], "default": "bsm"},
                "sync_market_data": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "run_scenario_matrix",
        "description": "L0 read-only (Deep mode): Generate Spot x IV price and dollar PnL sensitivity grid for STK, OPT, or 2-leg BAG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **INSTRUMENT_SCHEMA["properties"],
                "quantity": {"type": "integer", "default": 1},
                "hours_ahead": {"type": "number", "default": 0.0},
                "entry_cost_per_pkg": {"type": "number"},
                "direction": {"type": "string", "enum": ["LONG", "SHORT_CREDIT"]},
                "model": {"type": "string", "enum": ["bsm", "american"], "default": "bsm"},
            },
            "required": ["symbol"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "query_trade_journal",
        "description": "L0 read-only: Query closed/open trades, execution slippage, 2nd-order Taylor Greeks attribution, and discipline counterfactuals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "status": {"type": "string", "enum": ["OPEN", "CLOSED"]},
                "limit": {"type": "integer", "default": 30},
                "include_audit": {"type": "boolean", "default": False},
            },
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "stage_order",
        "description": "L1 stage-only (never submits): Qualify legs, run Fat-Finger & naked-short gates + whatIf margin check, create 60s TTL Order Ticket.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **INSTRUMENT_SCHEMA["properties"],
                "order_intent": {"type": "string", "enum": ["OPEN", "CLOSE"], "default": "OPEN"},
                "quantity": {"type": "integer"},
                "limit_price": {"type": "number", "description": "Optional explicit limit price; defaults to current Mid."},
                "thesis_note": {"type": "string"},
                "guard_spec": {
                    "type": "object",
                    "description": "Optional Guardian exit plan auto-armed when filled.",
                    "properties": {
                        "stop_loss": {"type": "number"},
                        "tier1_trigger": {"type": "number"},
                        "tier1_floor": {"type": "number"},
                        "tier2_trigger": {"type": "number"},
                        "tier2_trail_pct": {"type": "number"},
                        "time_stop_et": {"type": "string"},
                        "max_spread": {"type": "number"},
                    },
                    "required": ["stop_loss"],
                },
            },
            "required": ["symbol", "quantity"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "stage_guardian",
        "description": "L1 stage-only: Preview creating or editing a Position Guardian; flags DISCIPLINE_LOOSEN edits with floating PnL warning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["UPSERT", "PAUSE", "RESUME"], "default": "UPSERT"},
                "trade_id": {"type": "string"},
                "guard_id": {"type": "string"},
                "stop_loss": {"type": "number"},
                "tier1_trigger": {"type": "number"},
                "tier1_floor": {"type": "number"},
                "tier2_trigger": {"type": "number"},
                "tier2_trail_pct": {"type": "number"},
                "time_stop_et": {"type": ["string", "null"]},
                "max_spread": {"type": "number"},
                "note": {"type": "string"},
            },
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "commit_order",
        "description": "L2 EXECUTION: Submit, modify, or cancel an order. Requires explicit user confirmation matching ticket_id. NEVER click Always Allow.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "confirm_code": {"type": "string", "description": "Exact ticket_id confirmed by the user in chat."},
                "action": {"type": "string", "enum": ["SUBMIT", "CANCEL_ORDER", "MODIFY_LIMIT"], "default": "SUBMIT"},
                "new_limit_price": {"type": "number"},
            },
            "required": ["ticket_id", "confirm_code"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "commit_guardian",
        "description": "L2 EXECUTION: Arm or update a staged Position Guardian after user confirms guard_ticket_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "guard_ticket_id": {"type": "string"},
                "confirm_code": {"type": "string"},
            },
            "required": ["guard_ticket_id", "confirm_code"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "ack_alerts",
        "description": "Acknowledge pending daemon alerts once surfaced to the user.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "alert_ids": {"type": "array", "items": {"type": "integer"}},
            },
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "add_trade_note",
        "description": "Attach or update pre-trade thesis or post-trade review notes on a trade.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trade_id": {"type": "string"},
                "thesis_note": {"type": "string"},
                "postmortem_note": {"type": "string"},
            },
            "required": ["trade_id"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
]


def _daemon_post(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    host = os.environ.get("TRADING_DAEMON_HOST", DEFAULT_HOST)
    port = int(os.environ.get("TRADING_DAEMON_PORT", str(DEFAULT_PORT)))
    url = f"http://{host}:{port}/api/tool/{tool_name}"
    body = json.dumps(args or {}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "error": f"HTTP_{exc.code}", "detail": err_text}
    except urllib.error.URLError as exc:
        return {
            "ok": False,
            "error": "TRADING_DAEMON_UNREACHABLE",
            "detail": (
                f"Cannot connect to TradingDaemon at http://{host}:{port} ({exc.reason}). "
                "Start it in a terminal first: E:\\python\\python.exe -m trading_sys.daemon --mode dry-run --offline"
            ),
        }


def _read_message(stream: Any) -> tuple[dict[str, Any] | None, str]:
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "lsp"
        return json.loads(stripped.decode("utf-8")), "jsonl"


def _write_message(stream: Any, msg: dict[str, Any], framing: str) -> None:
    payload = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        stream.write(header + payload)
    else:
        stream.write(payload + b"\n")
    stream.flush()


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no id and expect no response
    if req_id is None:
        return None

    if method == "initialize":
        proto = params.get("protocolVersion") or "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "trading-desk", "version": "1.0.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        if not any(t["name"] == tool_name for t in TOOLS):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": f"UNKNOWN_TOOL:{tool_name}"})}],
                },
            }
        data = _daemon_post(tool_name, args)
        is_err = False
        if "result" in data and isinstance(data["result"], dict):
            is_err = not bool(data["result"].get("ok", True))
        elif data.get("ok") is False:
            is_err = True
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "isError": is_err,
                "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    in_buf = sys.stdin.buffer
    out_buf = sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(in_buf)
        except Exception as exc:
            sys.stderr.write(f"[mcp_bridge] parse error: {exc}\n")
            sys.stderr.flush()
            continue
        if msg is None:
            break
        resp = handle_rpc(msg)
        if resp is not None:
            _write_message(out_buf, resp, framing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Single-process asyncio TradingDaemon hosting TWS Hub, Guardian loop, and HTTP/SSE control plane."""

from __future__ import annotations

import argparse
import asyncio
import signal
from datetime import datetime
from pathlib import Path
from typing import Any

from trading_sys.broker_hub import BrokerHub
from trading_sys.config import TradingPolicy, load_policy
from trading_sys.execution import ExecutionEngine
from trading_sys.guardian_manager import GuardianManager
from trading_sys.journal_db import JournalDB
from trading_sys.models import BJT, ET, ContractLeg, build_instrument_from_payload, utc_now
from trading_sys.web_console import DaemonHTTPServer


class TradingDaemon:
    """Unified trading daemon with startup-locked mode and single asyncio loop."""

    def __init__(
        self,
        *,
        policy: TradingPolicy,
        mode: str,
        offline: bool = False,
        http_port_override: int | None = None,
        db_path_override: Path | None = None,
    ) -> None:
        m = mode.strip().lower()
        if m not in ("dry-run", "live"):
            raise ValueError(f"Mode must be 'dry-run' or 'live', got {mode!r}")
        if m == "live" and offline:
            raise ValueError(
                "--offline cannot be combined with --mode live "
                "(use '--mode dry-run --offline' for offline simulation, or '--mode live' without '--offline' for live TWS)."
            )
        self.policy = policy
        self._mode = m
        self.offline = offline

        db_path = db_path_override or policy.daemon.db_path
        self.db = JournalDB(db_path)

        # Initialize GuardianManager -> BrokerHub -> ExecutionEngine wiring
        self.broker = BrokerHub(
            mode=m,
            policy=policy,
            db=self.db,
            offline=offline,
            on_positions_changed=self._on_broker_positions_changed,
        )
        self.guardians = GuardianManager(
            mode=m,
            db=self.db,
            quote_fetcher=self.broker.fetch_package_quote,
            on_exit_triggered=self._on_guardian_exit,
            on_external_close=self._on_guardian_external_close,
            tick_interval_sec=policy.guardian.tick_interval_sec,
        )
        self.execution = ExecutionEngine(
            policy=policy,
            db=self.db,
            broker=self.broker,
            guardian_manager=self.guardians,
        )
        port = policy.daemon.http_port if http_port_override is None else http_port_override
        self.http_server = DaemonHTTPServer(self, host=policy.daemon.http_host, port=port)
        self.bound_port: int = port

    @property
    def mode(self) -> str:
        return self._mode

    async def _on_guardian_exit(self, config: Any, tick_res: Any) -> None:
        await self.execution.on_guardian_exit_triggered(config, tick_res)
        self.http_server.broadcast_state(await self.build_state_snapshot())

    async def _on_guardian_external_close(self, trade_id: str, guard_id: str) -> None:
        await self.execution.on_external_guardian_close(trade_id, guard_id)

    async def _on_broker_positions_changed(self, pos_map: dict[str, int]) -> None:
        await self.guardians.reconcile_positions(pos_map)

    async def start(self) -> int:
        await self.broker.start()
        self.guardians.reload_from_db()
        if self.broker.tws_connected:
            pos_map = await self.broker.get_positions_map()
            await self.guardians.reconcile_positions(pos_map)
        self.guardians.start()
        self.bound_port = await self.http_server.start()
        self.db.append_audit(
            "DAEMON_STARTED",
            "trading_daemon",
            None,
            {
                "mode": self.mode,
                "account": self.broker.account,
                "offline": self.offline,
                "http_port": self.bound_port,
            },
        )
        return self.bound_port

    async def stop(self) -> None:
        try:
            await self.guardians.stop()
            await self.http_server.stop()
            await self.broker.stop()
            self.db.append_audit("DAEMON_STOPPED", "trading_daemon", None, {"mode": self.mode})
        finally:
            self.db.close()

    def build_meta(self) -> dict[str, Any]:
        now = utc_now()
        return {
            "mode": self.mode,
            "account": self.broker.account,
            "tws_connected": self.broker.tws_connected,
            "quote_source": self.broker.quote_source,
            "guardians_paused": self.guardians.global_paused,
            "as_of_et": now.astimezone(ET).isoformat(),
            "as_of_bjt": now.astimezone(BJT).isoformat(),
            "pending_alerts": self.db.get_pending_alerts(),
        }

    async def build_state_snapshot(self) -> dict[str, Any]:
        acct = await self.broker.get_account_summary()
        positions = await self.broker.get_positions_map()
        open_orders = await self.broker.get_open_orders()
        staged_tickets = [t.to_dict() for t in self.db.list_tickets(status="STAGED", limit=20)]
        journal = self.db.query_journal(limit=20, include_audit=False)
        return {
            "meta": self.build_meta(),
            "account_summary": acct,
            "positions": positions,
            "open_orders": open_orders,
            "staged_tickets": staged_tickets,
            "guardians": self.guardians.snapshot_all(),
            "journal": journal,
        }

    async def dispatch_tool(self, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        name = tool_name.strip()
        try:
            if name == "get_portfolio_snapshot":
                res: dict[str, Any] = {
                    "ok": True,
                    "account_summary": await self.broker.get_account_summary(),
                    "positions": await self.broker.get_positions_map(),
                    "open_orders": await self.broker.get_open_orders(),
                    "staged_tickets": [t.to_dict() for t in self.db.list_tickets(status="STAGED", limit=20)],
                    "active_guardians": self.guardians.snapshot_all(),
                }
            elif name == "inspect_contract_quote":
                res = await self.execution.inspect_contract(payload)
            elif name == "run_scenario_matrix":
                res = await self.execution.run_scenarios(payload)
            elif name == "query_trade_journal":
                res = {
                    "ok": True,
                    **self.db.query_journal(
                        symbol=payload.get("symbol"),
                        status=payload.get("status"),
                        limit=int(payload.get("limit", 30)),
                        include_audit=bool(payload.get("include_audit", False)),
                    ),
                }
            elif name == "stage_order":
                res = await self.execution.stage_order(payload)
            elif name == "stage_guardian":
                res = await self.execution.stage_guardian(payload)
            elif name == "commit_order":
                res = await self.execution.commit_order(payload)
            elif name == "commit_guardian":
                res = await self.execution.commit_guardian(payload)
            elif name == "ack_alerts":
                raw_ids = payload.get("alert_ids")
                ids = [int(x) for x in raw_ids] if isinstance(raw_ids, list) else None
                cnt = self.db.ack_alerts(ids)
                res = {"ok": True, "acknowledged_count": cnt}
            elif name == "add_trade_note":
                updated = self.db.add_trade_note(
                    str(payload["trade_id"]).strip().upper(),
                    thesis_note=payload.get("thesis_note"),
                    postmortem_note=payload.get("postmortem_note"),
                )
                res = {"ok": True, "trade": updated}
            else:
                res = {"ok": False, "error": f"UNKNOWN_TOOL:{name}"}
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}

        return {"meta": self.build_meta(), "result": res}

    async def handle_sim_quote(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.mode != "dry-run":
            return 403, {"ok": False, "error": "SIM_QUOTE_FORBIDDEN_IN_LIVE_MODE"}

        spot = payload.get("spot")
        symbol = payload.get("symbol")
        items = payload.get("quotes") if isinstance(payload.get("quotes"), list) else [payload]
        updated_keys: list[str] = []

        for item in items:
            if item.get("leg_key"):
                k = self.broker.sim.set_quote(
                    leg_key=str(item["leg_key"]),
                    bid=float(item["bid"]),
                    ask=float(item["ask"]),
                    spot=float(item["spot"]) if item.get("spot") is not None else (float(spot) if spot is not None else None),
                    symbol=item.get("symbol") or symbol,
                )
            else:
                leg = ContractLeg(
                    sec_type=str(item.get("sec_type", "OPT" if item.get("strike") is not None else "STK")),
                    symbol=str(item.get("symbol") or symbol or "QQQ"),
                    expiry=item.get("expiry"),
                    strike=item.get("strike"),
                    right=item.get("right"),
                    side="BUY",
                    ratio=1,
                )
                k = self.broker.sim.set_quote(
                    leg=leg,
                    bid=float(item["bid"]),
                    ask=float(item["ask"]),
                    spot=float(item["spot"]) if item.get("spot") is not None else (float(spot) if spot is not None else None),
                )
            updated_keys.append(k)

        # Sweep any resting limit orders in dry-run simulator and book fills if triggered
        sim_fills = self.broker.sim.sweep_working_orders()
        for f in sim_fills:
            oid = int(f["order_id"])
            for t in self.db.list_tickets(status="WORKING", limit=50):
                if t.broker_order_id == oid:
                    pq = await self.broker.fetch_package_quote(t.instrument)
                    await self.execution._on_ticket_filled(
                        t, float(f["fill_price"]), float(f["commission_usd"]), pq
                    )

        return 200, {"ok": True, "updated": updated_keys, "triggered_fills": sim_fills}

    async def handle_emergency(self, endpoint: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ep = endpoint.strip().lower()
        if ep == "cancel_all":
            symbol = payload.get("symbol")
            cnt = await self.broker.cancel_all_orders(symbol)
            for t in self.db.list_tickets(status="WORKING", limit=50):
                if symbol is None or t.instrument.symbol == str(symbol).upper():
                    t.status = "CANCELLED"
                    self.db.save_ticket(t)
            self.db.append_audit("EMERGENCY_CANCEL_ALL", "emergency_endpoint", None, {"cancelled": cnt, "symbol": symbol})
            self.db.push_alert("HIGH", "EMERGENCY_CANCEL_ALL", f"Cancelled {cnt} open orders.", {"symbol": symbol})
            return 200, {"ok": True, "cancelled_count": cnt, "meta": self.build_meta()}

        if ep == "pause_guardians":
            self.guardians.pause_all(True)
            self.db.append_audit("EMERGENCY_PAUSE_GUARDIANS", "emergency_endpoint", None, {})
            self.db.push_alert("WARN", "GUARDIANS_PAUSED", "All active Guardians paused via emergency control.", {})
            return 200, {"ok": True, "guardians_paused": True, "meta": self.build_meta()}

        if ep == "resume_guardians":
            self.guardians.pause_all(False)
            self.db.append_audit("EMERGENCY_RESUME_GUARDIANS", "emergency_endpoint", None, {})
            self.db.push_alert("INFO", "GUARDIANS_RESUMED", "Active Guardians resumed via control panel.", {})
            return 200, {"ok": True, "guardians_paused": False, "meta": self.build_meta()}

        if ep == "flatten":
            target_id = str(payload.get("id", "")).strip().upper()
            if payload.get("all"):
                open_trades = self.db.query_journal(status="OPEN", limit=50)["trades"]
                results = []
                for tr in open_trades:
                    results.append(await self.execution.execute_emergency_exit(tr["trade_id"], reason="EMERGENCY_FLATTEN_ALL"))
                return 200, {"ok": True, "results": results, "meta": self.build_meta()}
            if not target_id:
                return 400, {"ok": False, "error": "Missing target 'id' or 'all': true"}
            res = await self.execution.execute_emergency_exit(target_id, reason="MANUAL_EMERGENCY_FLATTEN")
            return 200, {**res, "meta": self.build_meta()}

        return 404, {"ok": False, "error": f"Unknown emergency endpoint: {endpoint}"}


async def _run_cli_async(args: argparse.Namespace) -> None:
    policy = load_policy(args.policy)
    mode = (args.mode or policy.daemon.default_mode).strip().lower()
    daemon = TradingDaemon(
        policy=policy,
        mode=mode,
        offline=args.offline,
        http_port_override=args.port,
    )
    port = await daemon.start()
    print(
        f"[TradingDaemon] started mode={daemon.mode} account={daemon.broker.account} "
        f"tws_connected={daemon.broker.tws_connected} url=http://{policy.daemon.http_host}:{port}/",
        flush=True,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await daemon.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run single-process TradingDaemon.")
    parser.add_argument("--mode", choices=("dry-run", "live"), default=None, help="Startup-locked execution mode.")
    parser.add_argument("--offline", action="store_true", help="Skip TWS connection in dry-run mode.")
    parser.add_argument("--port", type=int, default=None, help="Override HTTP console port (0 for ephemeral).")
    parser.add_argument("--policy", default=None, help="Path to trading_policy.toml.")
    args = parser.parse_args(argv)
    if (args.mode or "dry-run") == "live" and args.offline:
        parser.error(
            "--offline 仅适用于 --mode dry-run 离线仿真；启动实盘连接 TWS 请去掉 --offline 运行: "
            "python -m trading_sys.daemon --mode live"
        )
    try:
        asyncio.run(_run_cli_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

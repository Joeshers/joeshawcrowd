"""SQLite trade journal, immutable audit log, Greeks attribution store, and pending alerts."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from trading_sys.models import (
    GreeksSnapshot,
    GuardConfig,
    GuardState,
    InstrumentSpec,
    OrderTicket,
    utc_now_iso,
)
from trading_sys.quant_adapter import compute_pnl_attribution


class JournalDB:
    """Thread-safe WAL SQLite persistence for audit logs, tickets, trades, guardians, and alerts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    ref_id TEXT,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS order_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    account TEXT NOT NULL,
                    order_intent TEXT NOT NULL,
                    cash_effect TEXT NOT NULL,
                    instrument_key TEXT NOT NULL,
                    instrument_json TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    staged_mid REAL NOT NULL,
                    staged_bid REAL NOT NULL,
                    staged_ask REAL NOT NULL,
                    staged_spread REAL NOT NULL,
                    staged_spot REAL NOT NULL,
                    param_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    what_if_json TEXT NOT NULL,
                    soft_warnings_json TEXT NOT NULL,
                    greeks_snapshot_json TEXT,
                    guard_spec_json TEXT,
                    thesis_note TEXT,
                    broker_order_id INTEGER,
                    fill_price REAL,
                    commission_usd REAL,
                    slippage_usd REAL,
                    trade_id TEXT,
                    error_reason TEXT,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    account TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy_tag TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    instrument_key TEXT NOT NULL,
                    instrument_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    open_qty INTEGER NOT NULL,
                    remaining_qty INTEGER NOT NULL,
                    avg_entry_fill REAL NOT NULL,
                    avg_entry_staged_mid REAL NOT NULL,
                    avg_exit_fill REAL,
                    avg_exit_ref_mid REAL,
                    entry_commission_usd REAL NOT NULL DEFAULT 0.0,
                    exit_commission_usd REAL NOT NULL DEFAULT 0.0,
                    realized_gross_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    realized_net_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    entry_slippage_usd REAL NOT NULL DEFAULT 0.0,
                    exit_slippage_usd REAL NOT NULL DEFAULT 0.0,
                    attribution_json TEXT,
                    entry_lots_json TEXT NOT NULL,
                    thesis_note TEXT,
                    postmortem_note TEXT,
                    opened_at_utc TEXT NOT NULL,
                    closed_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS greeks_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    ticket_id TEXT,
                    phase TEXT NOT NULL,
                    spot REAL NOT NULL,
                    captured_at_utc TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS guardians (
                    guard_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    account TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS guardian_revisions (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guard_id TEXT NOT NULL,
                    trade_id TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    old_config_json TEXT NOT NULL,
                    new_config_json TEXT NOT NULL,
                    current_mid REAL,
                    floating_pnl_usd REAL,
                    note TEXT,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    severity TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    acked INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    acked_at_utc TEXT
                );
                """
            )

    # ------------------------------------------------------------------
    # Immutable audit log & alerts
    # ------------------------------------------------------------------
    def append_audit(
        self,
        event_type: str,
        actor: str,
        ref_id: str | None,
        payload: dict[str, Any] | None = None,
    ) -> int:
        ts = utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO audit_events (ts_utc, event_type, actor, ref_id, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, event_type, actor, ref_id, json.dumps(payload or {}, ensure_ascii=False)),
            )
            return int(cur.lastrowid)

    def push_alert(
        self,
        severity: str,
        category: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> int:
        ts = utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO alerts (severity, category, message, details_json, acked, created_at_utc)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (severity.upper(), category.upper(), message, json.dumps(details or {}, ensure_ascii=False), ts),
            )
            return int(cur.lastrowid)

    def get_pending_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT alert_id, severity, category, message, details_json, created_at_utc
            FROM alerts
            WHERE acked = 0
            ORDER BY alert_id ASC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [
            {
                "alert_id": int(r["alert_id"]),
                "severity": r["severity"],
                "category": r["category"],
                "message": r["message"],
                "details": json.loads(r["details_json"]),
                "created_at_utc": r["created_at_utc"],
            }
            for r in rows
        ]

    def ack_alerts(self, alert_ids: list[int] | None = None) -> int:
        ts = utc_now_iso()
        with self._conn:
            if not alert_ids:
                cur = self._conn.execute(
                    "UPDATE alerts SET acked = 1, acked_at_utc = ? WHERE acked = 0",
                    (ts,),
                )
            else:
                placeholders = ",".join("?" for _ in alert_ids)
                cur = self._conn.execute(
                    f"UPDATE alerts SET acked = 1, acked_at_utc = ? WHERE acked = 0 AND alert_id IN ({placeholders})",
                    [ts, *[int(x) for x in alert_ids]],
                )
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Order Tickets
    # ------------------------------------------------------------------
    def save_ticket(self, ticket: OrderTicket) -> None:
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO order_tickets (
                    ticket_id, mode, account, order_intent, cash_effect, instrument_key,
                    instrument_json, quantity, limit_price, staged_mid, staged_bid, staged_ask,
                    staged_spread, staged_spot, param_hash, status, created_at_utc, expires_at_utc,
                    what_if_json, soft_warnings_json, greeks_snapshot_json, guard_spec_json,
                    thesis_note, broker_order_id, fill_price, commission_usd, slippage_usd,
                    trade_id, error_reason, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status = excluded.status,
                    expires_at_utc = excluded.expires_at_utc,
                    limit_price = excluded.limit_price,
                    broker_order_id = excluded.broker_order_id,
                    fill_price = excluded.fill_price,
                    commission_usd = excluded.commission_usd,
                    slippage_usd = excluded.slippage_usd,
                    trade_id = excluded.trade_id,
                    error_reason = excluded.error_reason,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    ticket.ticket_id,
                    ticket.mode,
                    ticket.account,
                    ticket.order_intent,
                    ticket.cash_effect,
                    ticket.instrument.canonical_key(),
                    json.dumps(ticket.instrument.to_dict(), ensure_ascii=False),
                    ticket.quantity,
                    ticket.limit_price,
                    ticket.staged_mid,
                    ticket.staged_bid,
                    ticket.staged_ask,
                    ticket.staged_spread,
                    ticket.staged_spot,
                    ticket.param_hash,
                    ticket.status,
                    ticket.created_at_utc,
                    ticket.expires_at_utc,
                    json.dumps(ticket.what_if, ensure_ascii=False),
                    json.dumps(ticket.soft_warnings, ensure_ascii=False),
                    json.dumps(ticket.greeks_snapshot, ensure_ascii=False) if ticket.greeks_snapshot else None,
                    json.dumps(ticket.guard_spec, ensure_ascii=False) if ticket.guard_spec else None,
                    ticket.thesis_note,
                    ticket.broker_order_id,
                    ticket.fill_price,
                    ticket.commission_usd,
                    ticket.slippage_usd,
                    ticket.trade_id,
                    ticket.error_reason,
                    now,
                ),
            )

    def _row_to_ticket(self, row: sqlite3.Row) -> OrderTicket:
        return OrderTicket(
            ticket_id=row["ticket_id"],
            mode=row["mode"],
            account=row["account"],
            order_intent=row["order_intent"],
            cash_effect=row["cash_effect"],
            instrument=InstrumentSpec.from_dict(json.loads(row["instrument_json"])),
            quantity=int(row["quantity"]),
            limit_price=float(row["limit_price"]),
            staged_mid=float(row["staged_mid"]),
            staged_bid=float(row["staged_bid"]),
            staged_ask=float(row["staged_ask"]),
            staged_spread=float(row["staged_spread"]),
            staged_spot=float(row["staged_spot"]),
            param_hash=row["param_hash"],
            status=row["status"],
            created_at_utc=row["created_at_utc"],
            expires_at_utc=row["expires_at_utc"],
            what_if=json.loads(row["what_if_json"]),
            soft_warnings=json.loads(row["soft_warnings_json"]),
            greeks_snapshot=json.loads(row["greeks_snapshot_json"]) if row["greeks_snapshot_json"] else None,
            guard_spec=json.loads(row["guard_spec_json"]) if row["guard_spec_json"] else None,
            thesis_note=row["thesis_note"],
            broker_order_id=row["broker_order_id"],
            fill_price=row["fill_price"],
            commission_usd=row["commission_usd"],
            slippage_usd=row["slippage_usd"],
            trade_id=row["trade_id"],
            error_reason=row["error_reason"],
        )

    def get_ticket(self, ticket_id: str) -> OrderTicket | None:
        row = self._conn.execute("SELECT * FROM order_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return self._row_to_ticket(row) if row else None

    def list_tickets(self, *, status: str | None = None, limit: int = 20) -> list[OrderTicket]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM order_tickets WHERE status = ? ORDER BY created_at_utc DESC LIMIT ?",
                (status, int(limit)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM order_tickets ORDER BY created_at_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_ticket(r) for r in rows]

    # ------------------------------------------------------------------
    # Greeks Snapshots & Trades
    # ------------------------------------------------------------------
    def save_greeks_snapshot(
        self,
        *,
        trade_id: str,
        ticket_id: str | None,
        phase: str,
        snapshot: GreeksSnapshot,
    ) -> str:
        snap_id = f"SNP-{uuid.uuid4().hex[:10].upper()}"
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO greeks_snapshots (snapshot_id, trade_id, ticket_id, phase, spot, captured_at_utc, snapshot_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap_id,
                    trade_id,
                    ticket_id,
                    phase.upper(),
                    snapshot.spot,
                    snapshot.captured_at_utc,
                    json.dumps(snapshot.to_dict(), ensure_ascii=False),
                ),
            )
        return snap_id

    def get_greeks_snapshot(self, snapshot_id: str) -> GreeksSnapshot | None:
        row = self._conn.execute(
            "SELECT snapshot_json FROM greeks_snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        if not row:
            return None
        return GreeksSnapshot.from_dict(json.loads(row["snapshot_json"]))

    def find_open_trade(
        self,
        *,
        mode: str,
        account: str,
        instrument_key: str,
    ) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT * FROM trades
            WHERE mode = ? AND account = ? AND instrument_key = ? AND status = 'OPEN'
            ORDER BY opened_at_utc DESC LIMIT 1
            """,
            (mode, account, instrument_key),
        ).fetchone()
        return self._row_to_trade_dict(row) if row else None

    def get_trade(self, trade_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM trades WHERE trade_id = ?", (trade_id,)).fetchone()
        return self._row_to_trade_dict(row) if row else None

    def _row_to_trade_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "trade_id": row["trade_id"],
            "mode": row["mode"],
            "account": row["account"],
            "symbol": row["symbol"],
            "strategy_tag": row["strategy_tag"],
            "direction": row["direction"],
            "instrument_key": row["instrument_key"],
            "instrument": json.loads(row["instrument_json"]),
            "status": row["status"],
            "open_qty": int(row["open_qty"]),
            "remaining_qty": int(row["remaining_qty"]),
            "avg_entry_fill": float(row["avg_entry_fill"]),
            "avg_entry_staged_mid": float(row["avg_entry_staged_mid"]),
            "avg_exit_fill": float(row["avg_exit_fill"]) if row["avg_exit_fill"] is not None else None,
            "avg_exit_ref_mid": float(row["avg_exit_ref_mid"]) if row["avg_exit_ref_mid"] is not None else None,
            "entry_commission_usd": float(row["entry_commission_usd"]),
            "exit_commission_usd": float(row["exit_commission_usd"]),
            "realized_gross_pnl_usd": float(row["realized_gross_pnl_usd"]),
            "realized_net_pnl_usd": float(row["realized_net_pnl_usd"]),
            "entry_slippage_usd": float(row["entry_slippage_usd"]),
            "exit_slippage_usd": float(row["exit_slippage_usd"]),
            "attribution": json.loads(row["attribution_json"]) if row["attribution_json"] else None,
            "entry_lots": json.loads(row["entry_lots_json"]),
            "thesis_note": row["thesis_note"],
            "postmortem_note": row["postmortem_note"],
            "opened_at_utc": row["opened_at_utc"],
            "closed_at_utc": row["closed_at_utc"],
            "updated_at_utc": row["updated_at_utc"],
        }

    def open_or_add_trade(
        self,
        *,
        mode: str,
        account: str,
        instrument: InstrumentSpec,
        direction: str,  # "LONG" | "SHORT_CREDIT"
        quantity: int,
        fill_price: float,
        staged_mid: float,
        commission_usd: float,
        entry_snapshot: GreeksSnapshot,
        ticket_id: str | None = None,
        thesis_note: str | None = None,
    ) -> str:
        now = utc_now_iso()
        mult = instrument.package_multiplier()
        if direction == "SHORT_CREDIT":
            entry_slip = (float(fill_price) - float(staged_mid)) * quantity * mult
        else:
            entry_slip = (float(staged_mid) - float(fill_price)) * quantity * mult

        existing = self.find_open_trade(
            mode=mode,
            account=account,
            instrument_key=instrument.canonical_key(),
        )
        if existing and existing["direction"] == direction:
            trade_id = existing["trade_id"]
            snap_id = self.save_greeks_snapshot(
                trade_id=trade_id, ticket_id=ticket_id, phase="ENTRY", snapshot=entry_snapshot
            )
            lots = list(existing["entry_lots"])
            lots.append(
                {
                    "ticket_id": ticket_id,
                    "orig_qty": int(quantity),
                    "rem_qty": int(quantity),
                    "fill_price": float(fill_price),
                    "staged_mid": float(staged_mid),
                    "commission_usd": float(commission_usd),
                    "snapshot_id": snap_id,
                }
            )
            new_open_qty = existing["open_qty"] + int(quantity)
            new_rem_qty = existing["remaining_qty"] + int(quantity)
            new_avg_fill = (
                (existing["avg_entry_fill"] * existing["open_qty"]) + (float(fill_price) * quantity)
            ) / new_open_qty
            new_avg_mid = (
                (existing["avg_entry_staged_mid"] * existing["open_qty"]) + (float(staged_mid) * quantity)
            ) / new_open_qty
            new_entry_comm = existing["entry_commission_usd"] + float(commission_usd)
            new_entry_slip = existing["entry_slippage_usd"] + entry_slip
            merged_thesis = existing["thesis_note"]
            if thesis_note:
                merged_thesis = f"{merged_thesis}\n{thesis_note}".strip() if merged_thesis else thesis_note

            with self._conn:
                self._conn.execute(
                    """
                    UPDATE trades SET
                        open_qty = ?, remaining_qty = ?, avg_entry_fill = ?, avg_entry_staged_mid = ?,
                        entry_commission_usd = ?, entry_slippage_usd = ?, entry_lots_json = ?,
                        thesis_note = ?, updated_at_utc = ?
                    WHERE trade_id = ?
                    """,
                    (
                        new_open_qty,
                        new_rem_qty,
                        new_avg_fill,
                        new_avg_mid,
                        new_entry_comm,
                        new_entry_slip,
                        json.dumps(lots, ensure_ascii=False),
                        merged_thesis,
                        now,
                        trade_id,
                    ),
                )
            return trade_id

        trade_id = f"TRD-{uuid.uuid4().hex[:8].upper()}"
        snap_id = self.save_greeks_snapshot(
            trade_id=trade_id, ticket_id=ticket_id, phase="ENTRY", snapshot=entry_snapshot
        )
        lots = [
            {
                "ticket_id": ticket_id,
                "orig_qty": int(quantity),
                "rem_qty": int(quantity),
                "fill_price": float(fill_price),
                "staged_mid": float(staged_mid),
                "commission_usd": float(commission_usd),
                "snapshot_id": snap_id,
            }
        ]
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trades (
                    trade_id, mode, account, symbol, strategy_tag, direction, instrument_key,
                    instrument_json, status, open_qty, remaining_qty, avg_entry_fill,
                    avg_entry_staged_mid, entry_commission_usd, entry_slippage_usd,
                    entry_lots_json, thesis_note, opened_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade_id,
                    mode,
                    account,
                    instrument.symbol,
                    instrument.strategy_tag,
                    direction,
                    instrument.canonical_key(),
                    json.dumps(instrument.to_dict(), ensure_ascii=False),
                    int(quantity),
                    int(quantity),
                    float(fill_price),
                    float(staged_mid),
                    float(commission_usd),
                    entry_slip,
                    json.dumps(lots, ensure_ascii=False),
                    thesis_note,
                    now,
                    now,
                ),
            )
        return trade_id

    def record_partial_or_full_close(
        self,
        *,
        trade_id: str,
        close_qty: int,
        exit_fill_price: float,
        exit_ref_mid: float,
        exit_commission_usd: float,
        exit_snapshot: GreeksSnapshot,
        ticket_id: str | None = None,
    ) -> dict[str, Any]:
        trade = self.get_trade(trade_id)
        if trade is None:
            raise KeyError(f"Unknown trade_id: {trade_id}")
        if close_qty <= 0 or close_qty > trade["remaining_qty"]:
            raise ValueError(
                f"Invalid close_qty={close_qty} for trade {trade_id} with remaining_qty={trade['remaining_qty']}"
            )

        now = utc_now_iso()
        self.save_greeks_snapshot(
            trade_id=trade_id, ticket_id=ticket_id, phase="EXIT", snapshot=exit_snapshot
        )

        inst = InstrumentSpec.from_dict(trade["instrument"])
        mult = inst.package_multiplier()
        lots = [dict(l) for l in trade["entry_lots"]]

        prev_attr = dict(trade["attribution"] or {})
        agg = {
            "delta_pnl_usd": float(prev_attr.get("delta_pnl_usd", 0.0)),
            "gamma_pnl_usd": float(prev_attr.get("gamma_pnl_usd", 0.0)),
            "theta_pnl_usd": float(prev_attr.get("theta_pnl_usd", 0.0)),
            "vega_pnl_usd": float(prev_attr.get("vega_pnl_usd", 0.0)),
            "explained_theo_pnl_usd": float(prev_attr.get("explained_theo_pnl_usd", 0.0)),
            "higher_order_residual_usd": float(prev_attr.get("higher_order_residual_usd", 0.0)),
            "entry_slippage_usd": float(prev_attr.get("entry_slippage_usd", 0.0)),
            "exit_slippage_usd": float(prev_attr.get("exit_slippage_usd", 0.0)),
            "total_slippage_usd": float(prev_attr.get("total_slippage_usd", 0.0)),
            "gross_mid_pnl_usd": float(prev_attr.get("gross_mid_pnl_usd", 0.0)),
            "gross_fill_pnl_usd": float(prev_attr.get("gross_fill_pnl_usd", 0.0)),
            "commission_usd": float(prev_attr.get("commission_usd", 0.0)),
            "net_realized_pnl_usd": float(prev_attr.get("net_realized_pnl_usd", 0.0)),
        }

        qty_left_to_match = int(close_qty)
        inc_gross_fill = 0.0
        inc_exit_slip = 0.0

        for lot in lots:
            if qty_left_to_match <= 0:
                break
            rem_in_lot = int(lot["rem_qty"])
            if rem_in_lot <= 0:
                continue
            slice_qty = min(qty_left_to_match, rem_in_lot)
            lot["rem_qty"] = rem_in_lot - slice_qty
            qty_left_to_match -= slice_qty

            entry_comm_slice = float(lot["commission_usd"]) * (slice_qty / float(lot["orig_qty"]))
            exit_comm_slice = float(exit_commission_usd) * (slice_qty / float(close_qty))
            entry_snap = self.get_greeks_snapshot(lot["snapshot_id"]) or exit_snapshot

            slice_attr = compute_pnl_attribution(
                entry_snapshot=entry_snap,
                exit_snapshot=exit_snapshot,
                quantity=slice_qty,
                direction=trade["direction"],
                entry_staged_mid=float(lot["staged_mid"]),
                entry_fill_price=float(lot["fill_price"]),
                exit_ref_mid=float(exit_ref_mid),
                exit_fill_price=float(exit_fill_price),
                commission_usd=entry_comm_slice + exit_comm_slice,
                multiplier=mult,
            )
            for k in agg:
                agg[k] = round(agg[k] + float(slice_attr[k]), 6)
            inc_gross_fill += float(slice_attr["gross_fill_pnl_usd"])
            inc_exit_slip += float(slice_attr["exit_slippage_usd"])

        prev_closed_qty = trade["open_qty"] - trade["remaining_qty"]
        new_closed_qty = prev_closed_qty + int(close_qty)
        new_rem_qty = trade["remaining_qty"] - int(close_qty)

        prev_avg_exit = float(trade["avg_exit_fill"] or 0.0)
        prev_avg_exit_mid = float(trade["avg_exit_ref_mid"] or 0.0)
        new_avg_exit = ((prev_avg_exit * prev_closed_qty) + (float(exit_fill_price) * close_qty)) / new_closed_qty
        new_avg_exit_mid = (
            (prev_avg_exit_mid * prev_closed_qty) + (float(exit_ref_mid) * close_qty)
        ) / new_closed_qty

        new_exit_comm = trade["exit_commission_usd"] + float(exit_commission_usd)
        new_gross_pnl = trade["realized_gross_pnl_usd"] + inc_gross_fill
        new_net_pnl = new_gross_pnl - trade["entry_commission_usd"] - new_exit_comm
        new_exit_slip = trade["exit_slippage_usd"] + inc_exit_slip
        new_status = "CLOSED" if new_rem_qty == 0 else "OPEN"
        closed_at = now if new_status == "CLOSED" else None

        with self._conn:
            self._conn.execute(
                """
                UPDATE trades SET
                    status = ?, remaining_qty = ?, avg_exit_fill = ?, avg_exit_ref_mid = ?,
                    exit_commission_usd = ?, realized_gross_pnl_usd = ?, realized_net_pnl_usd = ?,
                    exit_slippage_usd = ?, attribution_json = ?, entry_lots_json = ?,
                    closed_at_utc = COALESCE(?, closed_at_utc), updated_at_utc = ?
                WHERE trade_id = ?
                """,
                (
                    new_status,
                    new_rem_qty,
                    round(new_avg_exit, 6),
                    round(new_avg_exit_mid, 6),
                    round(new_exit_comm, 6),
                    round(new_gross_pnl, 6),
                    round(new_net_pnl, 6),
                    round(new_exit_slip, 6),
                    json.dumps(agg, ensure_ascii=False),
                    json.dumps(lots, ensure_ascii=False),
                    closed_at,
                    now,
                    trade_id,
                ),
            )
        return self.get_trade(trade_id)  # type: ignore[return-value]

    def add_trade_note(
        self,
        trade_id: str,
        *,
        thesis_note: str | None = None,
        postmortem_note: str | None = None,
    ) -> dict[str, Any]:
        trade = self.get_trade(trade_id)
        if trade is None:
            raise KeyError(f"Unknown trade_id: {trade_id}")
        now = utc_now_iso()
        new_thesis = thesis_note if thesis_note is not None else trade["thesis_note"]
        new_post = postmortem_note if postmortem_note is not None else trade["postmortem_note"]
        with self._conn:
            self._conn.execute(
                "UPDATE trades SET thesis_note = ?, postmortem_note = ?, updated_at_utc = ? WHERE trade_id = ?",
                (new_thesis, new_post, now, trade_id),
            )
        return self.get_trade(trade_id)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Guardians & Revisions
    # ------------------------------------------------------------------
    def save_guardian(self, config: GuardConfig, state: GuardState, *, mode: str, status: str) -> None:
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO guardians (guard_id, trade_id, account, mode, status, config_json, state_json, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(guard_id) DO UPDATE SET
                    status = excluded.status,
                    config_json = excluded.config_json,
                    state_json = excluded.state_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    config.guard_id,
                    config.trade_id,
                    config.account,
                    mode,
                    status,
                    json.dumps(config.to_dict(), ensure_ascii=False),
                    json.dumps(state.to_dict(), ensure_ascii=False),
                    now,
                ),
            )

    def load_guardians(self, *, active_only: bool = True, mode: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM guardians WHERE 1=1"
        params: list[Any] = []
        if active_only:
            sql += " AND status IN ('ACTIVE', 'PAUSED')"
        if mode:
            sql += " AND mode = ?"
            params.append(mode)
        sql += " ORDER BY updated_at_utc DESC"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "guard_id": r["guard_id"],
                "trade_id": r["trade_id"],
                "account": r["account"],
                "mode": r["mode"],
                "status": r["status"],
                "config": GuardConfig.from_dict(json.loads(r["config_json"])),
                "state": GuardState.from_dict(json.loads(r["state_json"])),
                "updated_at_utc": r["updated_at_utc"],
            }
            for r in rows
        ]

    def record_guardian_revision(
        self,
        *,
        guard_id: str,
        trade_id: str,
        classification: str,
        old_config: GuardConfig,
        new_config: GuardConfig,
        current_mid: float | None,
        floating_pnl_usd: float | None,
        note: str | None = None,
    ) -> int:
        ts = utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO guardian_revisions (
                    guard_id, trade_id, classification, old_config_json, new_config_json,
                    current_mid, floating_pnl_usd, note, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    guard_id,
                    trade_id,
                    classification,
                    json.dumps(old_config.to_dict(), ensure_ascii=False),
                    json.dumps(new_config.to_dict(), ensure_ascii=False),
                    current_mid,
                    floating_pnl_usd,
                    note,
                    ts,
                ),
            )
            return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # Reporting, Attribution & Discipline Counterfactuals
    # ------------------------------------------------------------------
    def _build_discipline_report(self) -> dict[str, Any]:
        rev_rows = self._conn.execute(
            "SELECT * FROM guardian_revisions ORDER BY revision_id DESC LIMIT 100"
        ).fetchall()

        revisions: list[dict[str, Any]] = []
        loosen_count = 0
        tighten_count = 0
        neutral_count = 0

        for r in rev_rows:
            cls = r["classification"]
            if cls == "DISCIPLINE_LOOSEN":
                loosen_count += 1
            elif cls == "DISCIPLINE_TIGHTEN":
                tighten_count += 1
            else:
                neutral_count += 1

            old_cfg = json.loads(r["old_config_json"])
            new_cfg = json.loads(r["new_config_json"])
            g_row = self._conn.execute(
                "SELECT state_json, config_json FROM guardians WHERE guard_id = ?",
                (r["guard_id"],),
            ).fetchone()
            t_row = self._conn.execute(
                "SELECT * FROM trades WHERE trade_id = ?",
                (r["trade_id"],),
            ).fetchone()

            counterfactual: dict[str, Any] | None = None
            if cls == "DISCIPLINE_LOOSEN" and g_row and t_row:
                g_state = json.loads(g_row["state_json"])
                g_cfg = json.loads(g_row["config_json"])
                init_stop = float(g_state.get("initial_stop_loss", old_cfg.get("stop_loss", 0.0)))
                worst_mid = g_state.get("worst_seen_mid")
                direction = str(g_cfg.get("direction", "LONG")).upper()
                inst = InstrumentSpec.from_dict(g_cfg["instrument"])
                mult = inst.package_multiplier()
                open_qty = int(t_row["open_qty"])
                avg_entry = float(t_row["avg_entry_fill"])
                total_comm = float(t_row["entry_commission_usd"]) + float(t_row["exit_commission_usd"])

                if worst_mid is not None:
                    worst_val = float(worst_mid)
                    triggered = worst_val >= init_stop if direction == "SHORT_CREDIT" else worst_val <= init_stop
                else:
                    triggered = False

                if direction == "SHORT_CREDIT":
                    cf_gross = (avg_entry - init_stop) * open_qty * mult
                else:
                    cf_gross = (init_stop - avg_entry) * open_qty * mult
                cf_net = round(cf_gross - total_comm, 2)
                actual_net = float(t_row["realized_net_pnl_usd"]) if t_row["status"] == "CLOSED" else None
                cost_usd = round(actual_net - cf_net, 2) if (actual_net is not None and triggered) else None
                counterfactual = {
                    "initial_stop_loss": init_stop,
                    "worst_seen_mid": worst_mid,
                    "would_original_stop_have_triggered": triggered,
                    "estimated_counterfactual_net_pnl_usd": cf_net,
                    "actual_net_pnl_usd": actual_net,
                    "discipline_impact_usd": cost_usd,
                }

            revisions.append(
                {
                    "revision_id": int(r["revision_id"]),
                    "guard_id": r["guard_id"],
                    "trade_id": r["trade_id"],
                    "classification": cls,
                    "old_stop_loss": old_cfg.get("stop_loss"),
                    "new_stop_loss": new_cfg.get("stop_loss"),
                    "old_time_stop_et": old_cfg.get("time_stop_et"),
                    "new_time_stop_et": new_cfg.get("time_stop_et"),
                    "current_mid": r["current_mid"],
                    "floating_pnl_usd": r["floating_pnl_usd"],
                    "note": r["note"],
                    "created_at_utc": r["created_at_utc"],
                    "counterfactual": counterfactual,
                }
            )

        return {
            "summary": {
                "total_revisions": len(revisions),
                "loosen_count": loosen_count,
                "tighten_count": tighten_count,
                "neutral_count": neutral_count,
            },
            "revisions": revisions,
        }

    def query_journal(
        self,
        *,
        symbol: str | None = None,
        status: str | None = None,
        limit: int = 30,
        include_audit: bool = False,
    ) -> dict[str, Any]:
        sql = "SELECT * FROM trades WHERE 1=1"
        params: list[Any] = []
        if symbol:
            sql += " AND symbol = ?"
            params.append(symbol.strip().upper())
        if status:
            sql += " AND status = ?"
            params.append(status.strip().upper())
        sql += " ORDER BY opened_at_utc DESC LIMIT ?"
        params.append(int(limit))

        rows = self._conn.execute(sql, params).fetchall()
        trades = [self._row_to_trade_dict(r) for r in rows]

        closed = [t for t in trades if t["status"] == "CLOSED"]
        wins = [t for t in closed if t["realized_net_pnl_usd"] > 0]
        sum_attr = {
            "delta_pnl_usd": 0.0,
            "gamma_pnl_usd": 0.0,
            "theta_pnl_usd": 0.0,
            "vega_pnl_usd": 0.0,
            "higher_order_residual_usd": 0.0,
            "total_slippage_usd": 0.0,
            "commission_usd": 0.0,
            "net_realized_pnl_usd": 0.0,
        }
        for t in closed:
            attr = t.get("attribution") or {}
            for k in sum_attr:
                sum_attr[k] = round(sum_attr[k] + float(attr.get(k, 0.0)), 4)

        result: dict[str, Any] = {
            "aggregate": {
                "trade_count": len(trades),
                "closed_count": len(closed),
                "open_count": len(trades) - len(closed),
                "win_rate": round(len(wins) / len(closed), 4) if closed else None,
                "total_gross_pnl_usd": round(sum(t["realized_gross_pnl_usd"] for t in closed), 2),
                "total_net_pnl_usd": round(sum(t["realized_net_pnl_usd"] for t in closed), 2),
                "attribution_totals": sum_attr,
            },
            "trades": trades,
            "discipline_report": self._build_discipline_report(),
        }
        if include_audit:
            audit_rows = self._conn.execute(
                "SELECT * FROM audit_events ORDER BY id DESC LIMIT 50"
            ).fetchall()
            result["recent_audit"] = [
                {
                    "id": int(a["id"]),
                    "ts_utc": a["ts_utc"],
                    "event_type": a["event_type"],
                    "actor": a["actor"],
                    "ref_id": a["ref_id"],
                    "payload": json.loads(a["payload_json"]),
                }
                for a in audit_rows
            ]
        return result

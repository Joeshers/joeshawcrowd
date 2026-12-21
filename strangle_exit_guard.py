"""Live TWS Exit Guardian for QQQ Long Strangle (tiered trailing take-profit & stop-loss).

Default strategy rules for QQQ 2026-11-24 630P + 660C on account U12786852:
- Hard Stop-Loss: combo Mid <= $5.00 (3 consecutive valid 1s ticks)
- Tier 1 Profit Lock: combo Mid >= $9.00 (2 consecutive valid 1s ticks) -> raise floor to $8.00
- Tier 2 Trailing Stop: combo Mid >= $10.00 (2 consecutive valid 1s ticks) -> track 2-tick confirmed
  peak and ratchet floor to max($8.00, confirmed_peak * 0.90)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

from ib_insync import ComboLeg, Contract, IB, LimitOrder, Option, Stock

from connect_tws import connect_tws

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_FILE = BASE_DIR / "output" / "strangle_guard.log"
DEFAULT_STATE_FILE = BASE_DIR / "data" / "strangle_guard_state.json"

ET = ZoneInfo("America/New_York")
BJT = ZoneInfo("Asia/Shanghai")

BENIGN_TWS_CODES = {2100, 2103, 2104, 2105, 2106, 2107, 2108, 2119, 2157, 2158}


def _is_valid_pos(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0.0


def is_us_rth(dt_et: datetime) -> bool:
    """Return True iff dt_et falls inside regular US equities/options hours (Mon-Fri 09:30-16:00 ET)."""
    local = dt_et.astimezone(ET) if dt_et.tzinfo is not None else dt_et.replace(tzinfo=ET)
    if local.weekday() >= 5:
        return False
    hms = (local.hour, local.minute, local.second)
    return (9, 30, 0) <= hms < (16, 0, 0)


def validate_quotes(
    put_bid: float,
    put_ask: float,
    call_bid: float,
    call_ask: float,
    max_combo_spread: float = 1.50,
) -> tuple[bool, str, float, float, float, float]:
    """Validate option leg quotes and return (ok, reason, combo_bid, combo_ask, combo_mid, combo_spread)."""
    if not (_is_valid_pos(put_bid) and _is_valid_pos(put_ask) and _is_valid_pos(call_bid) and _is_valid_pos(call_ask)):
        return False, "NON_POSITIVE_OR_NAN_QUOTE", 0.0, 0.0, 0.0, 0.0
    if put_ask < put_bid or call_ask < call_bid:
        return False, "CROSSED_LEG_QUOTE", 0.0, 0.0, 0.0, 0.0

    combo_bid = round(float(put_bid) + float(call_bid), 4)
    combo_ask = round(float(put_ask) + float(call_ask), 4)
    combo_spread = round(combo_ask - combo_bid, 4)
    combo_mid = round(0.5 * (combo_bid + combo_ask), 4)

    if not (0.0 < combo_spread <= max_combo_spread):
        return False, f"INVALID_OR_WIDE_SPREAD({combo_spread:.2f})", combo_bid, combo_ask, combo_mid, combo_spread

    return True, "OK", combo_bid, combo_ask, combo_mid, combo_spread


@dataclass
class ExitConfig:
    account: str = "U12786852"
    symbol: str = "QQQ"
    expiry: str = "20261124"
    put_strike: float = 630.0
    call_strike: float = 660.0
    stop_loss: float = 5.00
    tier1_trigger: float = 9.00
    tier1_floor: float = 8.00
    tier2_trigger: float = 10.00
    tier2_trail_pct: float = 0.10
    arm_confirm_ticks: int = 2
    exit_confirm_ticks: int = 3
    max_combo_spread: float = 1.50
    time_stop_et: str | None = None

    def signature(self) -> dict[str, Any]:
        return {
            "account": self.account,
            "symbol": self.symbol,
            "expiry": self.expiry,
            "put_strike": float(self.put_strike),
            "call_strike": float(self.call_strike),
            "stop_loss": float(self.stop_loss),
            "tier1_trigger": float(self.tier1_trigger),
            "tier1_floor": float(self.tier1_floor),
            "tier2_trigger": float(self.tier2_trigger),
            "tier2_trail_pct": float(self.tier2_trail_pct),
            "time_stop_et": self.time_stop_et,
        }

    def contract_matches(self, other_sig: dict[str, Any] | None) -> bool:
        if not isinstance(other_sig, dict):
            return False
        return (
            other_sig.get("account") == self.account
            and other_sig.get("symbol") == self.symbol
            and str(other_sig.get("expiry")) == str(self.expiry)
            and float(other_sig.get("put_strike", -1.0)) == float(self.put_strike)
            and float(other_sig.get("call_strike", -1.0)) == float(self.call_strike)
        )


@dataclass
class GuardState:
    tier: int = 0
    peak_price: float | None = None
    active_stop: float = 5.00
    entry_cost: float | None = None
    last_valid_price: float | None = None
    tier1_streak: int = 0
    tier2_streak: int = 0
    exit_streak: int = 0
    closed: bool = False
    exit_reason: str | None = None
    last_heartbeat: str | None = None
    last_quote: dict[str, Any] | None = None
    execution_summary: dict[str, Any] | None = None


@dataclass
class TickResult:
    status: str
    reason: str
    combo_bid: float = 0.0
    combo_ask: float = 0.0
    combo_mid: float = 0.0
    combo_spread: float = 0.0
    tier: int = 0
    peak_price: float | None = None
    active_stop: float = 0.0
    tier1_streak: int = 0
    tier2_streak: int = 0
    exit_streak: int = 0
    exit_reason: str | None = None
    events: list[str] = field(default_factory=list)


class ExitGuardStateMachine:
    """Pure, deterministic tiered trailing-stop & hard stop-loss state machine."""

    def __init__(self, config: ExitConfig, state: GuardState | None = None) -> None:
        self.config = config
        if state is None:
            self.state = GuardState(active_stop=float(config.stop_loss))
        else:
            self.state = state
            self.state.active_stop = max(float(self.state.active_stop), float(config.stop_loss))
            if self.state.tier >= 1:
                self.state.active_stop = max(self.state.active_stop, float(config.tier1_floor))

    def _parse_time_stop(self) -> tuple[int, int] | None:
        if not self.config.time_stop_et:
            return None
        parts = self.config.time_stop_et.strip().split(":")
        if len(parts) != 2:
            return None
        return int(parts[0]), int(parts[1])

    def _exit_reason_for_tier(self) -> str:
        if self.state.tier >= 2:
            return "TIER2_TRAILING_STOP"
        if self.state.tier == 1:
            return "TIER1_PROFIT_LOCK"
        return "HARD_STOP_LOSS"

    def _update_stop_floor(self, events: list[str]) -> None:
        prev_stop = self.state.active_stop
        candidate = float(self.config.stop_loss)
        if self.state.tier >= 1:
            candidate = max(candidate, float(self.config.tier1_floor))
        if self.state.tier >= 2 and self.state.peak_price is not None:
            trail_stop = round(self.state.peak_price * (1.0 - float(self.config.tier2_trail_pct)), 2)
            candidate = max(candidate, trail_stop)

        new_stop = max(prev_stop, candidate)
        if new_stop > prev_stop + 1e-9:
            self.state.active_stop = new_stop
            events.append(f"STOP_RAISED:{prev_stop:.2f}->{new_stop:.2f}")

    def on_tick(
        self,
        put_bid: float,
        put_ask: float,
        call_bid: float,
        call_ask: float,
        spot: float | None = None,
        now_et: datetime | None = None,
    ) -> TickResult:
        if self.state.closed:
            return TickResult(
                status="CLOSED",
                reason=self.state.exit_reason or "ALREADY_CLOSED",
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                active_stop=self.state.active_stop,
                exit_reason=self.state.exit_reason,
            )

        events: list[str] = []

        # Optional time stop check (disabled unless configured)
        ts_hm = self._parse_time_stop()
        if ts_hm is not None and now_et is not None and is_us_rth(now_et):
            local_et = now_et.astimezone(ET) if now_et.tzinfo is not None else now_et.replace(tzinfo=ET)
            if (local_et.hour, local_et.minute) >= ts_hm:
                self.state.exit_reason = "TIME_STOP"
                events.append(f"TIME_STOP_TRIGGERED:{self.config.time_stop_et}")
                ok, _, cb, ca, cm, cs = validate_quotes(
                    put_bid, put_ask, call_bid, call_ask, self.config.max_combo_spread
                )
                return TickResult(
                    status="EXIT_TRIGGERED",
                    reason="TIME_STOP",
                    combo_bid=cb if ok else 0.0,
                    combo_ask=ca if ok else 0.0,
                    combo_mid=cm if ok else 0.0,
                    combo_spread=cs if ok else 0.0,
                    tier=self.state.tier,
                    peak_price=self.state.peak_price,
                    active_stop=self.state.active_stop,
                    tier1_streak=self.state.tier1_streak,
                    tier2_streak=self.state.tier2_streak,
                    exit_streak=self.state.exit_streak,
                    exit_reason="TIME_STOP",
                    events=events,
                )

        ok, q_reason, combo_bid, combo_ask, combo_mid, combo_spread = validate_quotes(
            put_bid, put_ask, call_bid, call_ask, self.config.max_combo_spread
        )
        if not ok:
            return TickResult(
                status="BAD_QUOTE",
                reason=q_reason,
                combo_bid=combo_bid,
                combo_ask=combo_ask,
                combo_mid=combo_mid,
                combo_spread=combo_spread,
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                active_stop=self.state.active_stop,
                tier1_streak=self.state.tier1_streak,
                tier2_streak=self.state.tier2_streak,
                exit_streak=self.state.exit_streak,
                events=[f"BAD_QUOTE:{q_reason}"],
            )

        # Two-tick spike-resistant peak tracking
        if self.state.last_valid_price is not None:
            confirmed_high = min(self.state.last_valid_price, combo_mid)
            if self.state.peak_price is None or confirmed_high > self.state.peak_price + 1e-9:
                prev_pk = self.state.peak_price
                self.state.peak_price = confirmed_high
                if prev_pk is not None:
                    events.append(f"NEW_PEAK:{prev_pk:.2f}->{confirmed_high:.2f}")
        self.state.last_valid_price = combo_mid

        # Independent Tier 1 / Tier 2 arming streaks (monotonic tier upgrade)
        if combo_mid >= self.config.tier1_trigger:
            self.state.tier1_streak += 1
        else:
            self.state.tier1_streak = 0

        if combo_mid >= self.config.tier2_trigger:
            self.state.tier2_streak += 1
        else:
            self.state.tier2_streak = 0

        if self.state.tier < 1 and self.state.tier1_streak >= self.config.arm_confirm_ticks:
            self.state.tier = 1
            events.append(f"TIER1_ARMED:mid={combo_mid:.2f}")

        if self.state.tier < 2 and self.state.tier2_streak >= self.config.arm_confirm_ticks:
            self.state.tier = 2
            if self.state.peak_price is None:
                self.state.peak_price = combo_mid
            events.append(f"TIER2_ARMED:mid={combo_mid:.2f},peak={self.state.peak_price:.2f}")

        self._update_stop_floor(events)

        # Exit confirmation check
        if combo_mid <= self.state.active_stop:
            self.state.exit_streak += 1
            events.append(f"EXIT_STREAK:{self.state.exit_streak}/{self.config.exit_confirm_ticks}@mid={combo_mid:.2f}")
        else:
            if self.state.exit_streak > 0:
                events.append(f"EXIT_STREAK_RESET:mid={combo_mid:.2f}")
            self.state.exit_streak = 0

        self.state.last_quote = {
            "spot": spot,
            "put_bid": float(put_bid),
            "put_ask": float(put_ask),
            "call_bid": float(call_bid),
            "call_ask": float(call_ask),
            "combo_bid": combo_bid,
            "combo_ask": combo_ask,
            "combo_mid": combo_mid,
            "combo_spread": combo_spread,
        }

        if self.state.exit_streak >= self.config.exit_confirm_ticks:
            reason = self._exit_reason_for_tier()
            self.state.exit_reason = reason
            events.append(f"EXIT_TRIGGERED:{reason}@mid={combo_mid:.2f},stop={self.state.active_stop:.2f}")
            return TickResult(
                status="EXIT_TRIGGERED",
                reason=reason,
                combo_bid=combo_bid,
                combo_ask=combo_ask,
                combo_mid=combo_mid,
                combo_spread=combo_spread,
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                active_stop=self.state.active_stop,
                tier1_streak=self.state.tier1_streak,
                tier2_streak=self.state.tier2_streak,
                exit_streak=self.state.exit_streak,
                exit_reason=reason,
                events=events,
            )

        return TickResult(
            status="OK",
            reason="MONITORING",
            combo_bid=combo_bid,
            combo_ask=combo_ask,
            combo_mid=combo_mid,
            combo_spread=combo_spread,
            tier=self.state.tier,
            peak_price=self.state.peak_price,
            active_stop=self.state.active_stop,
            tier1_streak=self.state.tier1_streak,
            tier2_streak=self.state.tier2_streak,
            exit_streak=self.state.exit_streak,
            events=events,
        )


def save_state(state_file: Path, config: ExitConfig, state: GuardState) -> None:
    """Atomically persist guardian state and config signature to JSON."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config.signature(),
        "state": asdict(state),
    }
    fd, tmp_path = tempfile.mkstemp(prefix=".guard_state_", suffix=".tmp", dir=str(state_file.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, state_file)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_state(state_file: Path, config: ExitConfig, reset: bool = False) -> GuardState:
    """Load persisted GuardState if file exists and matches config contract; otherwise fresh GuardState."""
    if reset or not state_file.exists():
        return GuardState(active_stop=float(config.stop_loss))
    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
        saved_cfg = raw.get("config")
        if not config.contract_matches(saved_cfg):
            return GuardState(active_stop=float(config.stop_loss))
        st_dict = raw.get("state") or {}
        loaded = GuardState(
            tier=int(st_dict.get("tier", 0)),
            peak_price=st_dict.get("peak_price"),
            active_stop=max(float(st_dict.get("active_stop", config.stop_loss)), float(config.stop_loss)),
            entry_cost=st_dict.get("entry_cost"),
            last_valid_price=st_dict.get("last_valid_price"),
            tier1_streak=int(st_dict.get("tier1_streak", 0)),
            tier2_streak=int(st_dict.get("tier2_streak", 0)),
            exit_streak=int(st_dict.get("exit_streak", 0)),
            closed=bool(st_dict.get("closed", False)),
            exit_reason=st_dict.get("exit_reason"),
            last_heartbeat=st_dict.get("last_heartbeat"),
            last_quote=st_dict.get("last_quote"),
            execution_summary=st_dict.get("execution_summary"),
        )
        if loaded.tier >= 1:
            loaded.active_stop = max(loaded.active_stop, float(config.tier1_floor))
        return loaded
    except Exception:
        return GuardState(active_stop=float(config.stop_loss))


def _format_ts(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(ZoneInfo("UTC"))
    dt_bj = dt.astimezone(BJT).strftime("%Y-%m-%d %H:%M:%S")
    dt_et = dt.astimezone(ET).strftime("%H:%M:%S")
    return f"[BJT {dt_bj} | ET {dt_et}]"


def _make_logger(log_file: Path) -> Callable[[str], None]:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{_format_ts()} {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    return log


def inspect_target_positions(ib: IB, config: ExitConfig) -> dict[str, Any]:
    """Inspect TWS positions for target put and call legs and compute entry_cost."""
    qty_p = 0
    qty_c = 0
    avg_p: float | None = None
    avg_c: float | None = None
    put_contract = None
    call_contract = None

    for pos in ib.positions():
        if config.account and pos.account and pos.account != config.account:
            continue
        c = pos.contract
        if (
            c.symbol == config.symbol
            and c.secType == "OPT"
            and str(c.lastTradeDateOrContractMonth) == str(config.expiry)
        ):
            strike = float(c.strike)
            if strike == float(config.put_strike) and c.right == "P":
                qty_p = int(round(pos.position))
                avg_p = float(pos.avgCost) / 100.0
                put_contract = c
            elif strike == float(config.call_strike) and c.right == "C":
                qty_c = int(round(pos.position))
                avg_c = float(pos.avgCost) / 100.0
                call_contract = c

    entry_cost = None
    if qty_p > 0 and qty_c > 0 and avg_p is not None and avg_c is not None:
        entry_cost = round(avg_p + avg_c, 4)

    return {
        "qty_p": qty_p,
        "qty_c": qty_c,
        "avg_p": avg_p,
        "avg_c": avg_c,
        "entry_cost": entry_cost,
        "put_contract": put_contract,
        "call_contract": call_contract,
    }


def _live_leg_quote(ib: IB, ticker: Any, contract: Any) -> tuple[float, float]:
    """Read fresh valid bid/ask for a leg, falling back to temporary market data if needed."""
    if ticker is not None and _is_valid_pos(ticker.bid) and _is_valid_pos(ticker.ask):
        return float(ticker.bid), float(ticker.ask)
    temp_tk = ib.reqMktData(contract, "", False, False)
    for _ in range(6):
        ib.sleep(0.35)
        if _is_valid_pos(temp_tk.bid) and _is_valid_pos(temp_tk.ask):
            bid, ask = float(temp_tk.bid), float(temp_tk.ask)
            ib.cancelMktData(contract)
            return bid, ask
    ib.cancelMktData(contract)
    b = float(temp_tk.bid) if _is_valid_pos(temp_tk.bid) else 0.0
    a = float(temp_tk.ask) if _is_valid_pos(temp_tk.ask) else 0.0
    return b, a


def _record_trade_fills(trade: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for fl in getattr(trade, "fills", []) or []:
        ex = fl.execution
        cr = getattr(fl, "commissionReport", None)
        c = fl.contract
        records.append(
            {
                "symbol": getattr(c, "localSymbol", "") or c.symbol,
                "secType": c.secType,
                "strike": getattr(c, "strike", None),
                "right": getattr(c, "right", None),
                "side": ex.side,
                "shares": float(ex.shares),
                "price": float(ex.price),
                "commission": float(cr.commission) if cr and cr.commission is not None else None,
                "execId": ex.execId,
            }
        )
    return records


def execute_exit_position(
    ib: IB,
    config: ExitConfig,
    state: GuardState,
    put_contract: Any,
    call_contract: Any,
    put_ticker: Any = None,
    call_ticker: Any = None,
    *,
    dry_run: bool = True,
    log: Callable[[str], None] = print,
    state_file: Path | None = None,
    bag_step_wait: float = 10.0,
    leg_step_wait: float = 8.0,
) -> dict[str, Any]:
    """Safely close held long strangle legs (never short), preferring BAG then split-leg fallback."""
    pos_info = inspect_target_positions(ib, config)
    qty_p = pos_info["qty_p"]
    qty_c = pos_info["qty_c"]

    if qty_p <= 0 and qty_c <= 0:
        log("SAFE_GUARD: Target QQQ positions are already flat (0 contracts). Placing zero orders.")
        state.closed = True
        state.exit_reason = state.exit_reason or "ALREADY_FLAT"
        summary = {"status": "ALREADY_FLAT", "fills": [], "qty_p": qty_p, "qty_c": qty_c}
        state.execution_summary = summary
        if state_file is not None:
            save_state(state_file, config, state)
        return summary

    # Cancel any open orders on target symbol/account first to avoid duplicate fills
    cancelled_any = False
    for tr in ib.openTrades():
        st = tr.orderStatus.status
        if st in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
            continue
        tr_acct = getattr(tr.order, "account", "")
        if tr.contract.symbol == config.symbol and (not tr_acct or tr_acct == config.account):
            log(f"CANCEL_OPEN_ORDER: Cancelling orderId={tr.order.orderId} ({tr.contract.secType} {tr.order.action} {tr.order.totalQuantity})")
            ib.cancelOrder(tr.order)
            cancelled_any = True
    if cancelled_any:
        ib.sleep(1.0)

    p_bid, p_ask = _live_leg_quote(ib, put_ticker, put_contract) if qty_p > 0 else (0.0, 0.0)
    c_bid, c_ask = _live_leg_quote(ib, call_ticker, call_contract) if qty_c > 0 else (0.0, 0.0)

    if dry_run:
        log(
            f"DRY_RUN_EXIT: reason={state.exit_reason}, qty_p={qty_p} (bid={p_bid:.2f}/ask={p_ask:.2f}), "
            f"qty_c={qty_c} (bid={c_bid:.2f}/ask={c_ask:.2f}) — no live order submitted."
        )
        return {
            "status": "DRY_RUN_TRIGGERED",
            "reason": state.exit_reason,
            "qty_p": qty_p,
            "qty_c": qty_c,
            "p_bid": p_bid,
            "c_bid": c_bid,
        }

    all_fills: list[dict[str, Any]] = []

    # Path A: BAG combo exit when both legs have equal positive qty and both bids >= $0.30
    if qty_p > 0 and qty_p == qty_c and p_bid >= 0.30 and c_bid >= 0.30:
        combo = Contract(
            symbol=config.symbol,
            secType="BAG",
            currency="USD",
            exchange="SMART",
            comboLegs=[
                ComboLeg(conId=put_contract.conId, ratio=1, action="SELL", exchange="SMART"),
                ComboLeg(conId=call_contract.conId, ratio=1, action="SELL", exchange="SMART"),
            ],
        )
        p_mid = 0.5 * (p_bid + p_ask) if p_ask >= p_bid and p_ask > 0 else p_bid
        c_mid = 0.5 * (c_bid + c_ask) if c_ask >= c_bid and c_ask > 0 else c_bid
        init_lmt = round(p_mid + c_mid, 2)
        order = LimitOrder(
            action="SELL",
            totalQuantity=qty_p,
            lmtPrice=init_lmt,
            tif="DAY",
            outsideRth=False,
            account=config.account,
            transmit=True,
        )
        log(f"EXIT_BAG_START: SELL {qty_p} BAG {config.expiry} {config.put_strike:g}P+{config.call_strike:g}C LMT @ {init_lmt:.2f}")
        trade = ib.placeOrder(combo, order)

        for step in range(4):
            if step > 0:
                pb, pa = _live_leg_quote(ib, put_ticker, put_contract)
                cb, ca = _live_leg_quote(ib, call_ticker, call_contract)
                pb_ok = pb if pb > 0 else p_bid
                cb_ok = cb if cb > 0 else c_bid
                pa_ok = pa if pa >= pb_ok and pa > 0 else pb_ok
                ca_ok = ca if ca >= cb_ok and ca > 0 else cb_ok
                live_bid = pb_ok + cb_ok
                live_ask = pa_ok + ca_ok
                live_mid = 0.5 * (live_bid + live_ask)
                if step == 1:
                    next_lmt = round(0.5 * (live_mid + live_bid), 2)
                elif step == 2:
                    next_lmt = round(live_bid, 2)
                else:
                    next_lmt = round(max(0.05, live_bid - 0.05), 2)
                order.lmtPrice = min(order.lmtPrice, next_lmt) if next_lmt > 0 else order.lmtPrice
                log(f"EXIT_BAG_STEP_{step}: Modifying LMT -> {order.lmtPrice:.2f} (live_bid={live_bid:.2f})")
                ib.placeOrder(combo, order)

            polls = max(1, int(round(bag_step_wait)))
            for _ in range(polls):
                ib.sleep(1.0)
                if trade.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                    break
            if trade.orderStatus.status == "Filled":
                break

        all_fills.extend(_record_trade_fills(trade))
        if trade.orderStatus.status == "Filled":
            log(f"EXIT_BAG_FILLED: avgFillPrice={trade.orderStatus.avgFillPrice:.4f}")
        else:
            log(f"EXIT_BAG_INCOMPLETE: status={trade.orderStatus.status}; cancelling BAG and checking remaining legs.")
            ib.cancelOrder(trade.order)
            ib.sleep(1.5)

    # Re-check live positions (covers Path B directly or fallback after incomplete BAG)
    pos_after = inspect_target_positions(ib, config)
    rem_legs: list[tuple[str, int, Any, Any, float, float]] = []
    if pos_after["qty_p"] > 0:
        pb, pa = _live_leg_quote(ib, put_ticker, put_contract)
        rem_legs.append(("P", pos_after["qty_p"], put_contract, put_ticker, pb, pa))
    if pos_after["qty_c"] > 0:
        cb, ca = _live_leg_quote(ib, call_ticker, call_contract)
        rem_legs.append(("C", pos_after["qty_c"], call_contract, call_ticker, cb, ca))

    # Sort descending by live bid so winning/valuable leg closes first
    rem_legs.sort(key=lambda item: item[4], reverse=True)
    skipped_dust: list[str] = []
    skipped_dust_rights: set[str] = set()

    for right, qty, contract, ticker, init_bid, init_ask in rem_legs:
        if init_bid < 0.05:
            msg = f"{contract.strike:g}{right} bid={init_bid:.2f} < $0.05 (dust leg; skipping $0.00 order)"
            log(f"EXIT_LEG_SKIP_DUST: {msg}")
            skipped_dust.append(msg)
            skipped_dust_rights.add(right)
            continue

        leg_mid = 0.5 * (init_bid + init_ask) if init_ask >= init_bid and init_ask > 0 else init_bid
        order = LimitOrder(
            action="SELL",
            totalQuantity=qty,
            lmtPrice=round(leg_mid, 2),
            tif="DAY",
            outsideRth=False,
            account=config.account,
            transmit=True,
        )
        log(f"EXIT_LEG_START: SELL {qty} {config.expiry} {contract.strike:g}{right} LMT @ {order.lmtPrice:.2f} (bid={init_bid:.2f}/ask={init_ask:.2f})")
        trade = ib.placeOrder(contract, order)

        for step in range(4):
            if step > 0:
                lb, la = _live_leg_quote(ib, ticker, contract)
                ref_b = lb if lb > 0 else init_bid
                ref_a = la if la >= ref_b and la > 0 else ref_b
                ref_m = 0.5 * (ref_b + ref_a)
                if step == 1:
                    next_lmt = round(0.5 * (ref_m + ref_b), 2)
                elif step == 2:
                    next_lmt = round(ref_b, 2)
                else:
                    next_lmt = round(max(0.01, ref_b - 0.05), 2)
                order.lmtPrice = min(order.lmtPrice, next_lmt)
                log(f"EXIT_LEG_STEP_{step}: {contract.strike:g}{right} LMT -> {order.lmtPrice:.2f} (bid={ref_b:.2f})")
                ib.placeOrder(contract, order)

            polls = max(1, int(round(leg_step_wait)))
            for _ in range(polls):
                ib.sleep(1.0)
                if trade.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                    break
            if trade.orderStatus.status == "Filled":
                break

        all_fills.extend(_record_trade_fills(trade))
        if trade.orderStatus.status != "Filled":
            log(f"EXIT_LEG_UNFILLED: {contract.strike:g}{right} ended in status={trade.orderStatus.status}; cancelling.")
            ib.cancelOrder(trade.order)
            ib.sleep(1.0)
        else:
            log(f"EXIT_LEG_FILLED: {contract.strike:g}{right} avgFillPrice={trade.orderStatus.avgFillPrice:.4f}")

    # Final position & PnL verification
    ib.sleep(0.5)
    final_pos = inspect_target_positions(ib, config)
    remaining_non_dust = (
        (final_pos["qty_p"] > 0 and "P" not in skipped_dust_rights)
        or (final_pos["qty_c"] > 0 and "C" not in skipped_dust_rights)
    )

    total_proceeds = 0.0
    total_comm = 0.0
    for f in all_fills:
        if f.get("secType") == "OPT":
            total_proceeds += float(f["price"]) * float(f["shares"]) * 100.0
        if f.get("commission") is not None:
            total_comm += float(f["commission"])

    entry_dollars = (state.entry_cost * 100.0) if state.entry_cost is not None else None
    realized_pnl = (total_proceeds - total_comm - entry_dollars) if (entry_dollars is not None and total_proceeds > 0) else None

    summary = {
        "status": "CLOSED" if not remaining_non_dust else "PARTIAL",
        "exit_reason": state.exit_reason,
        "fills": all_fills,
        "total_proceeds_usd": round(total_proceeds, 2),
        "total_commission_usd": round(total_comm, 4),
        "entry_cost_usd": round(entry_dollars, 2) if entry_dollars is not None else None,
        "realized_pnl_usd": round(realized_pnl, 2) if realized_pnl is not None else None,
        "skipped_dust": skipped_dust,
        "remaining_qty_p": final_pos["qty_p"],
        "remaining_qty_c": final_pos["qty_c"],
    }
    state.execution_summary = summary
    if not remaining_non_dust:
        state.closed = True
    if state_file is not None:
        save_state(state_file, config, state)

    pnl_str = f"RealizedPnL=${realized_pnl:+.2f}" if realized_pnl is not None else "RealizedPnL=N/A"
    log(f"EXIT_COMPLETE: status={summary['status']} proceeds=${total_proceeds:.2f} comm=${total_comm:.2f} {pnl_str} remP={final_pos['qty_p']} remC={final_pos['qty_c']}")
    return summary


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live TWS Exit Guardian for QQQ Long Strangle.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--live", action="store_true", help="Enable live order execution when exit triggers.")
    mode_grp.add_argument("--dry-run", action="store_true", help="Monitor only; never place orders (default).")
    parser.add_argument("--once", action="store_true", help="Run a single snapshot check and exit.")
    parser.add_argument("--reset-state", action="store_true", help="Ignore existing saved state file.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=30)
    parser.add_argument("--account", default="U12786852")
    parser.add_argument("--symbol", default="QQQ")
    parser.add_argument("--expiry", default="20261124")
    parser.add_argument("--put-strike", type=float, default=630.0)
    parser.add_argument("--call-strike", type=float, default=660.0)
    parser.add_argument("--stop", type=float, default=5.00, help="Initial hard stop-loss on combo Mid ($).")
    parser.add_argument("--t1", type=float, default=9.00, help="Tier 1 activation price on combo Mid ($).")
    parser.add_argument("--t1-floor", type=float, default=8.00, help="Tier 1 locked floor stop ($).")
    parser.add_argument("--t2", type=float, default=10.00, help="Tier 2 trailing stop activation ($).")
    parser.add_argument("--t2-trail", type=float, default=0.10, help="Tier 2 trailing drawdown fraction (0.10 = 10%%).")
    parser.add_argument("--max-spread", type=float, default=1.50, help="Max valid combo bid-ask spread ($).")
    parser.add_argument("--time-stop", default=None, help="Optional US ET HH:MM forced close (disabled if omitted).")
    parser.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    parser.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    return parser.parse_args(list(argv) if argv is not None else None)


def _connect_and_subscribe(
    host: str,
    port: int,
    client_id: int,
    readonly: bool,
    config: ExitConfig,
    log: Callable[[str], None],
) -> tuple[IB, Any, Any, Any, Any, Any, Any]:
    ib = connect_tws(host=host, port=port, client_id=client_id, timeout=10.0, readonly=readonly)

    def _on_error(reqId: int, errorCode: int, errorString: str, contract: Any) -> None:
        if errorCode in BENIGN_TWS_CODES:
            return
        c_desc = f" ({getattr(contract, 'symbol', '')} {getattr(contract, 'secType', '')})" if contract else ""
        log(f"TWS_EVENT reqId={reqId} code={errorCode}{c_desc}: {errorString}")

    ib.errorEvent += _on_error
    ib.reqMarketDataType(1)

    qqq = Stock(config.symbol, "SMART", "USD")
    put = Option(config.symbol, config.expiry, config.put_strike, "P", "SMART", tradingClass=config.symbol)
    call = Option(config.symbol, config.expiry, config.call_strike, "C", "SMART", tradingClass=config.symbol)
    ib.qualifyContracts(qqq, put, call)
    if not (qqq.conId and put.conId and call.conId):
        ib.disconnect()
        raise RuntimeError(f"Failed to qualify contracts: qqq={qqq.conId}, put={put.conId}, call={call.conId}")

    tq = ib.reqMktData(qqq, "", False, False)
    tp = ib.reqMktData(put, "", False, False)
    tc = ib.reqMktData(call, "", False, False)
    ib.sleep(2.0)
    return ib, qqq, put, call, tq, tp, tc


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    live_mode = bool(args.live)
    log_file = Path(args.log_file)
    state_file = Path(args.state_file)
    log = _make_logger(log_file)

    config = ExitConfig(
        account=args.account,
        symbol=args.symbol,
        expiry=args.expiry,
        put_strike=args.put_strike,
        call_strike=args.call_strike,
        stop_loss=args.stop,
        tier1_trigger=args.t1,
        tier1_floor=args.t1_floor,
        tier2_trigger=args.t2,
        tier2_trail_pct=args.t2_trail,
        max_combo_spread=args.max_spread,
        time_stop_et=args.time_stop,
    )
    state = load_state(state_file, config, reset=args.reset_state)

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    ib: IB | None = None
    backoff = 2.0

    try:
        ib, qqq, put, call, tq, tp, tc = _connect_and_subscribe(
            args.host, args.port, args.client_id, not live_mode, config, log
        )

        accounts = ib.managedAccounts()
        if config.account not in accounts:
            log(f"ABORT: Target account {config.account} not found in managedAccounts={accounts}")
            return 1

        pos_info = inspect_target_positions(ib, config)
        if pos_info["entry_cost"] is not None:
            state.entry_cost = pos_info["entry_cost"]

        mode_label = "LIVE_ARMED" if live_mode else "DRY_RUN"
        log(
            f"GUARD_START [{mode_label}] acct={config.account} clientId={args.client_id} "
            f"| {config.symbol} {config.expiry} {config.put_strike:g}P(qty={pos_info['qty_p']}) + {config.call_strike:g}C(qty={pos_info['qty_c']}) "
            f"| entry_cost=${state.entry_cost or 0.0:.4f} "
            f"| rules: Stop=${config.stop_loss:.2f}, T1>=${config.tier1_trigger:.2f}->${config.tier1_floor:.2f}, "
            f"T2>=${config.tier2_trigger:.2f}->-{config.tier2_trail_pct*100:.0f}% trail, "
            f"TimeStop={config.time_stop_et or 'OFF'} ET "
            f"| restored: Tier={state.tier}, Peak={state.peak_price}, ActiveStop=${state.active_stop:.2f}"
        )

        if pos_info["qty_p"] <= 0 and pos_info["qty_c"] <= 0:
            log("ABORT_NO_POSITION: No active 630P/660C positions found in TWS.")
            return 1

        save_state(state_file, config, state)
        sm = ExitGuardStateMachine(config, state)

        last_hb_ts = 0.0
        last_pos_check_ts = time.monotonic()
        rth_notice_logged = False

        while not stop_requested:
            # Ensure TWS connection is healthy
            if not ib.isConnected():
                log(f"RECONNECT: TWS disconnected. Retrying in {backoff:.0f}s...")
                ib.sleep(backoff)
                try:
                    ib, qqq, put, call, tq, tp, tc = _connect_and_subscribe(
                        args.host, args.port, args.client_id, not live_mode, config, log
                    )
                    backoff = 2.0
                    log("RECONNECT_OK: Re-subscribed to QQQ, 630P, and 660C live quotes.")
                except Exception as exc:
                    log(f"RECONNECT_FAIL: {exc}")
                    backoff = min(15.0, backoff * 2.0)
                    continue

            now_utc = datetime.now(ZoneInfo("UTC"))
            now_et = now_utc.astimezone(ET)

            # Periodic manual-close check every 15s
            now_mono = time.monotonic()
            if not args.once and (now_mono - last_pos_check_ts) >= 15.0:
                last_pos_check_ts = now_mono
                chk = inspect_target_positions(ib, config)
                if chk["qty_p"] <= 0 and chk["qty_c"] <= 0:
                    log("MANUAL_CLOSE_DETECTED: Both legs are flat in TWS. Exiting guardian cleanly.")
                    state.closed = True
                    state.exit_reason = state.exit_reason or "MANUAL_CLOSE"
                    state.last_heartbeat = now_utc.isoformat()
                    save_state(state_file, config, state)
                    return 0

            # RTH window gate
            if not is_us_rth(now_et) and not args.once:
                if not rth_notice_logged:
                    log("OUTSIDE_RTH: Pausing quote/trigger evaluation until US RTH (09:30-16:00 ET).")
                    rth_notice_logged = True
                ib.sleep(5.0)
                continue
            rth_notice_logged = False

            spot = float(tq.marketPrice()) if _is_valid_pos(tq.marketPrice()) else None
            p_bid = float(tp.bid) if tp.bid is not None else float("nan")
            p_ask = float(tp.ask) if tp.ask is not None else float("nan")
            c_bid = float(tc.bid) if tc.bid is not None else float("nan")
            c_ask = float(tc.ask) if tc.ask is not None else float("nan")

            res = sm.on_tick(p_bid, p_ask, c_bid, c_ask, spot=spot, now_et=now_et)
            state.last_heartbeat = now_utc.isoformat()

            for ev in res.events:
                if not ev.startswith("BAD_QUOTE") or args.once:
                    log(f"EVENT: {ev} | Tier={res.tier} ActiveStop=${res.active_stop:.2f} Peak={res.peak_price}")

            if res.events or args.once or (now_mono - last_hb_ts) >= 30.0:
                last_hb_ts = now_mono
                spot_s = f"{spot:.2f}" if spot is not None else "N/A"
                if state.entry_cost and res.combo_mid > 0:
                    pnl_d = (res.combo_mid - state.entry_cost) * 100.0
                    pnl_pct = (res.combo_mid / state.entry_cost - 1.0) * 100.0
                    pnl_s = f"PnL=${pnl_d:+.2f}({pnl_pct:+.1f}%)"
                else:
                    pnl_s = "PnL=N/A"
                pk_s = f"${res.peak_price:.2f}" if res.peak_price is not None else "N/A"
                log(
                    f"HEARTBEAT [{res.status}] QQQ={spot_s} | 630P={p_bid:.2f}/{p_ask:.2f} 660C={c_bid:.2f}/{c_ask:.2f} "
                    f"| Combo={res.combo_bid:.2f}/{res.combo_mid:.2f}/{res.combo_ask:.2f} (spr={res.combo_spread:.2f}) "
                    f"| {pnl_s} | Tier={res.tier} Peak={pk_s} Stop=${res.active_stop:.2f} ExitStreak={res.exit_streak}/{config.exit_confirm_ticks}"
                )
                save_state(state_file, config, state)

            if res.status == "EXIT_TRIGGERED":
                if res.reason == "TIME_STOP":
                    log(f"TRIGGER_FIRED: TIME_STOP ({config.time_stop_et} ET) at ComboMid=${res.combo_mid:.2f}")
                else:
                    log(f"TRIGGER_FIRED: {res.reason} at ComboMid=${res.combo_mid:.2f} <= ActiveStop=${res.active_stop:.2f}")
                exec_res = execute_exit_position(
                    ib,
                    config,
                    state,
                    put,
                    call,
                    put_ticker=tp,
                    call_ticker=tc,
                    dry_run=not live_mode,
                    log=log,
                    state_file=state_file,
                )
                if live_mode and exec_res.get("status") in ("CLOSED", "ALREADY_FLAT"):
                    return 0
                if not live_mode:
                    return 0

            if args.once:
                return 0

            ib.sleep(1.0)

        log("GUARD_STOPPED: Termination signal received; saving state and disconnecting.")
        save_state(state_file, config, state)
        return 0

    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()
            log("DISCONNECTED: TWS client disconnected cleanly.")


if __name__ == "__main__":
    sys.exit(main())

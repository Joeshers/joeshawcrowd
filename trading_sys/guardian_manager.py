"""Generalized multi-position Guardian state machine and manager."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable

from trading_sys.journal_db import JournalDB
from trading_sys.models import ET, GuardConfig, GuardState, PackageQuote, utc_now_iso


def is_us_rth(dt_et: datetime) -> bool:
    """Return True iff dt_et falls inside regular US equities/options hours (Mon-Fri 09:30-16:00 ET)."""
    local = dt_et.astimezone(ET) if dt_et.tzinfo is not None else dt_et.replace(tzinfo=ET)
    if local.weekday() >= 5:
        return False
    hms = (local.hour, local.minute, local.second)
    return (9, 30, 0) <= hms < (16, 0, 0)


def _is_valid_pos(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0.0


@dataclass
class GuardTickResult:
    guard_id: str
    status: str  # OK | BAD_QUOTE | EXIT_TRIGGERED | CLOSED | PAUSED
    reason: str
    bid: float = 0.0
    ask: float = 0.0
    mid: float = 0.0
    spread: float = 0.0
    tier: int = 0
    peak_price: float | None = None
    trough_price: float | None = None
    active_stop: float = 0.0
    exit_streak: int = 0
    exit_reason: str | None = None
    events: list[str] = field(default_factory=list)


def classify_guardian_revision(old_cfg: GuardConfig, new_cfg: GuardConfig) -> str:
    """Deterministically classify Guardian edit as DISCIPLINE_LOOSEN, DISCIPLINE_TIGHTEN, or NEUTRAL_EDIT."""
    direction = new_cfg.direction.upper()
    loosened = False
    tightened = False

    if direction == "SHORT_CREDIT":
        if new_cfg.stop_loss > old_cfg.stop_loss + 1e-9:
            loosened = True
        elif new_cfg.stop_loss < old_cfg.stop_loss - 1e-9:
            tightened = True
        if old_cfg.tier1_floor is not None and new_cfg.tier1_floor is not None:
            if new_cfg.tier1_floor > old_cfg.tier1_floor + 1e-9:
                loosened = True
            elif new_cfg.tier1_floor < old_cfg.tier1_floor - 1e-9:
                tightened = True
    else:
        if new_cfg.stop_loss < old_cfg.stop_loss - 1e-9:
            loosened = True
        elif new_cfg.stop_loss > old_cfg.stop_loss + 1e-9:
            tightened = True
        if old_cfg.tier1_floor is not None and new_cfg.tier1_floor is not None:
            if new_cfg.tier1_floor < old_cfg.tier1_floor - 1e-9:
                loosened = True
            elif new_cfg.tier1_floor > old_cfg.tier1_floor + 1e-9:
                tightened = True

    if old_cfg.time_stop_et is not None and new_cfg.time_stop_et is None:
        loosened = True
    elif old_cfg.time_stop_et is None and new_cfg.time_stop_et is not None:
        tightened = True
    elif old_cfg.time_stop_et and new_cfg.time_stop_et:
        if new_cfg.time_stop_et > old_cfg.time_stop_et:
            loosened = True
        elif new_cfg.time_stop_et < old_cfg.time_stop_et:
            tightened = True

    if new_cfg.tier2_trail_pct > old_cfg.tier2_trail_pct + 1e-9:
        loosened = True
    elif new_cfg.tier2_trail_pct < old_cfg.tier2_trail_pct - 1e-9:
        tightened = True

    if loosened:
        return "DISCIPLINE_LOOSEN"
    if tightened:
        return "DISCIPLINE_TIGHTEN"
    return "NEUTRAL_EDIT"


class PositionGuardianStateMachine:
    """Pure deterministic tiered trailing-stop & hard stop-loss state machine for STK, OPT, and 2-leg BAG."""

    def __init__(self, config: GuardConfig, state: GuardState | None = None) -> None:
        self.config = config
        if state is None:
            self.state = GuardState(
                initial_stop_loss=float(config.stop_loss),
                active_stop=float(config.stop_loss),
            )
        else:
            self.state = state
            if self.state.initial_stop_loss <= 0.0:
                self.state.initial_stop_loss = float(config.stop_loss)
            if self.state.active_stop <= 0.0:
                self.state.active_stop = float(config.stop_loss)

    def apply_config_update(self, new_config: GuardConfig) -> None:
        """Apply an explicitly approved Guardian configuration update."""
        self.config = new_config
        self.state.exit_streak = 0
        self.state.tier1_streak = 0
        self.state.tier2_streak = 0
        candidate = float(new_config.stop_loss)
        if new_config.direction == "SHORT_CREDIT":
            if self.state.tier >= 1 and new_config.tier1_floor is not None:
                candidate = min(candidate, float(new_config.tier1_floor))
            if self.state.tier >= 2 and self.state.trough_price is not None:
                trail = round(self.state.trough_price * (1.0 + float(new_config.tier2_trail_pct)), 2)
                candidate = min(candidate, trail)
        else:
            if self.state.tier >= 1 and new_config.tier1_floor is not None:
                candidate = max(candidate, float(new_config.tier1_floor))
            if self.state.tier >= 2 and self.state.peak_price is not None:
                trail = round(self.state.peak_price * (1.0 - float(new_config.tier2_trail_pct)), 2)
                candidate = max(candidate, trail)
        self.state.active_stop = candidate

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

    def _validate_package_quote(self, pq: PackageQuote) -> tuple[bool, str]:
        if not pq.leg_quotes:
            return False, "EMPTY_LEG_QUOTES"
        for leg in self.config.instrument.legs:
            lq = pq.leg_quotes.get(leg.leg_key())
            if lq is None:
                return False, f"MISSING_LEG:{leg.leg_key()}"
            if not _is_valid_pos(lq.bid) or not _is_valid_pos(lq.ask):
                return False, "NON_POSITIVE_OR_NAN_QUOTE"
            if lq.ask < lq.bid:
                return False, "CROSSED_LEG_QUOTE"
        if not _is_valid_pos(pq.mid) or not math.isfinite(pq.spread):
            return False, "INVALID_PACKAGE_MID"
        if pq.spread < 0.0 or pq.spread > self.config.max_spread + 1e-9:
            return False, f"INVALID_OR_WIDE_SPREAD({pq.spread:.2f})"
        return True, "OK"

    def _update_stop_anchor(self, events: list[str]) -> None:
        prev_stop = self.state.active_stop
        candidate = float(self.config.stop_loss)
        if self.config.direction == "SHORT_CREDIT":
            if self.state.tier >= 1 and self.config.tier1_floor is not None:
                candidate = min(candidate, float(self.config.tier1_floor))
            if self.state.tier >= 2 and self.state.trough_price is not None:
                trail_stop = round(self.state.trough_price * (1.0 + float(self.config.tier2_trail_pct)), 2)
                candidate = min(candidate, trail_stop)
            new_stop = min(prev_stop, candidate)
            if new_stop < prev_stop - 1e-9:
                self.state.active_stop = new_stop
                events.append(f"STOP_TIGHTENED:{prev_stop:.2f}->{new_stop:.2f}")
        else:
            if self.state.tier >= 1 and self.config.tier1_floor is not None:
                candidate = max(candidate, float(self.config.tier1_floor))
            if self.state.tier >= 2 and self.state.peak_price is not None:
                trail_stop = round(self.state.peak_price * (1.0 - float(self.config.tier2_trail_pct)), 2)
                candidate = max(candidate, trail_stop)
            new_stop = max(prev_stop, candidate)
            if new_stop > prev_stop + 1e-9:
                self.state.active_stop = new_stop
                events.append(f"STOP_RAISED:{prev_stop:.2f}->{new_stop:.2f}")

    def on_tick(self, package_quote: PackageQuote, now_et: datetime | None = None) -> GuardTickResult:
        self.state.last_heartbeat_utc = utc_now_iso()
        if self.state.closed:
            return GuardTickResult(
                guard_id=self.config.guard_id,
                status="CLOSED",
                reason=self.state.exit_reason or "ALREADY_CLOSED",
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                trough_price=self.state.trough_price,
                active_stop=self.state.active_stop,
                exit_reason=self.state.exit_reason,
            )

        if self.state.paused:
            return GuardTickResult(
                guard_id=self.config.guard_id,
                status="PAUSED",
                reason="GUARDIAN_PAUSED",
                bid=package_quote.bid,
                ask=package_quote.ask,
                mid=package_quote.mid,
                spread=package_quote.spread,
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                trough_price=self.state.trough_price,
                active_stop=self.state.active_stop,
            )

        events: list[str] = []
        ts_hm = self._parse_time_stop()
        if ts_hm is not None and now_et is not None and is_us_rth(now_et):
            local_et = now_et.astimezone(ET) if now_et.tzinfo is not None else now_et.replace(tzinfo=ET)
            if (local_et.hour, local_et.minute) >= ts_hm:
                self.state.exit_reason = "TIME_STOP"
                events.append(f"TIME_STOP_TRIGGERED:{self.config.time_stop_et}")
                ok_q, _ = self._validate_package_quote(package_quote)
                return GuardTickResult(
                    guard_id=self.config.guard_id,
                    status="EXIT_TRIGGERED",
                    reason="TIME_STOP",
                    bid=package_quote.bid if ok_q else 0.0,
                    ask=package_quote.ask if ok_q else 0.0,
                    mid=package_quote.mid if ok_q else 0.0,
                    spread=package_quote.spread if ok_q else 0.0,
                    tier=self.state.tier,
                    peak_price=self.state.peak_price,
                    trough_price=self.state.trough_price,
                    active_stop=self.state.active_stop,
                    exit_streak=self.state.exit_streak,
                    exit_reason="TIME_STOP",
                    events=events,
                )

        ok, q_reason = self._validate_package_quote(package_quote)
        if not ok:
            return GuardTickResult(
                guard_id=self.config.guard_id,
                status="BAD_QUOTE",
                reason=q_reason,
                bid=package_quote.bid,
                ask=package_quote.ask,
                mid=package_quote.mid,
                spread=package_quote.spread,
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                trough_price=self.state.trough_price,
                active_stop=self.state.active_stop,
                exit_streak=self.state.exit_streak,
                events=[f"BAD_QUOTE:{q_reason}"],
            )

        mid = float(package_quote.mid)
        if self.config.direction == "SHORT_CREDIT":
            self.state.worst_seen_mid = (
                max(self.state.worst_seen_mid, mid) if self.state.worst_seen_mid is not None else mid
            )
            self.state.best_seen_mid = (
                min(self.state.best_seen_mid, mid) if self.state.best_seen_mid is not None else mid
            )
            if self.state.last_valid_mid is not None:
                confirmed_low = max(self.state.last_valid_mid, mid)
                if self.state.trough_price is None or confirmed_low < self.state.trough_price - 1e-9:
                    prev_tr = self.state.trough_price
                    self.state.trough_price = confirmed_low
                    if prev_tr is not None:
                        events.append(f"NEW_TROUGH:{prev_tr:.2f}->{confirmed_low:.2f}")
        else:
            self.state.worst_seen_mid = (
                min(self.state.worst_seen_mid, mid) if self.state.worst_seen_mid is not None else mid
            )
            self.state.best_seen_mid = (
                max(self.state.best_seen_mid, mid) if self.state.best_seen_mid is not None else mid
            )
            if self.state.last_valid_mid is not None:
                confirmed_high = min(self.state.last_valid_mid, mid)
                if self.state.peak_price is None or confirmed_high > self.state.peak_price + 1e-9:
                    prev_pk = self.state.peak_price
                    self.state.peak_price = confirmed_high
                    if prev_pk is not None:
                        events.append(f"NEW_PEAK:{prev_pk:.2f}->{confirmed_high:.2f}")
        self.state.last_valid_mid = mid

        # Tier arming streaks
        if self.config.direction == "SHORT_CREDIT":
            t1_ok = self.config.tier1_trigger is not None and mid <= self.config.tier1_trigger
            t2_ok = self.config.tier2_trigger is not None and mid <= self.config.tier2_trigger
        else:
            t1_ok = self.config.tier1_trigger is not None and mid >= self.config.tier1_trigger
            t2_ok = self.config.tier2_trigger is not None and mid >= self.config.tier2_trigger

        self.state.tier1_streak = self.state.tier1_streak + 1 if t1_ok else 0
        self.state.tier2_streak = self.state.tier2_streak + 1 if t2_ok else 0

        if self.state.tier < 1 and self.state.tier1_streak >= self.config.arm_confirm_ticks:
            self.state.tier = 1
            events.append(f"TIER1_ARMED:mid={mid:.2f}")

        if self.state.tier < 2 and self.state.tier2_streak >= self.config.arm_confirm_ticks:
            self.state.tier = 2
            if self.config.direction == "SHORT_CREDIT":
                if self.state.trough_price is None:
                    self.state.trough_price = mid
                events.append(f"TIER2_ARMED:mid={mid:.2f},trough={self.state.trough_price:.2f}")
            else:
                if self.state.peak_price is None:
                    self.state.peak_price = mid
                events.append(f"TIER2_ARMED:mid={mid:.2f},peak={self.state.peak_price:.2f}")

        self._update_stop_anchor(events)

        breached = mid >= self.state.active_stop if self.config.direction == "SHORT_CREDIT" else mid <= self.state.active_stop
        if breached:
            self.state.exit_streak += 1
            events.append(f"EXIT_STREAK:{self.state.exit_streak}/{self.config.exit_confirm_ticks}@mid={mid:.2f}")
        else:
            if self.state.exit_streak > 0:
                events.append(f"EXIT_STREAK_RESET:mid={mid:.2f}")
            self.state.exit_streak = 0

        self.state.last_quote = {
            "spot": package_quote.spot,
            "bid": package_quote.bid,
            "ask": package_quote.ask,
            "mid": package_quote.mid,
            "spread": package_quote.spread,
            "quote_ts_utc": package_quote.quote_ts_utc,
        }

        if self.state.exit_streak >= self.config.exit_confirm_ticks:
            reason = self._exit_reason_for_tier()
            self.state.exit_reason = reason
            events.append(f"EXIT_TRIGGERED:{reason}@mid={mid:.2f},stop={self.state.active_stop:.2f}")
            return GuardTickResult(
                guard_id=self.config.guard_id,
                status="EXIT_TRIGGERED",
                reason=reason,
                bid=package_quote.bid,
                ask=package_quote.ask,
                mid=package_quote.mid,
                spread=package_quote.spread,
                tier=self.state.tier,
                peak_price=self.state.peak_price,
                trough_price=self.state.trough_price,
                active_stop=self.state.active_stop,
                exit_streak=self.state.exit_streak,
                exit_reason=reason,
                events=events,
            )

        return GuardTickResult(
            guard_id=self.config.guard_id,
            status="OK",
            reason="MONITORING",
            bid=package_quote.bid,
            ask=package_quote.ask,
            mid=package_quote.mid,
            spread=package_quote.spread,
            tier=self.state.tier,
            peak_price=self.state.peak_price,
            trough_price=self.state.trough_price,
            active_stop=self.state.active_stop,
            exit_streak=self.state.exit_streak,
            events=events,
        )


class GuardianManager:
    """Manages multiple active PositionGuardian instances in the daemon asyncio loop."""

    def __init__(
        self,
        *,
        mode: str,
        db: JournalDB,
        quote_fetcher: Callable[[Any], Awaitable[PackageQuote]],
        on_exit_triggered: Callable[[GuardConfig, GuardTickResult], Awaitable[None]],
        on_external_close: Callable[[str, str], Awaitable[None]] | None = None,
        tick_interval_sec: float = 1.0,
    ) -> None:
        self.mode = mode
        self.db = db
        self.quote_fetcher = quote_fetcher
        self.on_exit_triggered = on_exit_triggered
        self.on_external_close = on_external_close
        self.tick_interval_sec = float(tick_interval_sec)
        self.machines: dict[str, PositionGuardianStateMachine] = {}
        self.global_paused = False
        self._in_flight_exits: set[str] = set()
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def reload_from_db(self) -> None:
        rows = self.db.load_guardians(active_only=True, mode=self.mode)
        self.machines.clear()
        for row in rows:
            cfg: GuardConfig = row["config"]
            st: GuardState = row["state"]
            self.machines[cfg.guard_id] = PositionGuardianStateMachine(cfg, st)

    def register_or_update(self, config: GuardConfig, *, is_update: bool = False) -> PositionGuardianStateMachine:
        existing = self.machines.get(config.guard_id)
        if existing is not None and is_update:
            existing.apply_config_update(config)
            sm = existing
        else:
            sm = PositionGuardianStateMachine(config)
            self.machines[config.guard_id] = sm
        status = "PAUSED" if sm.state.paused else "ACTIVE"
        self.db.save_guardian(sm.config, sm.state, mode=self.mode, status=status)
        return sm

    def get_by_trade_id(self, trade_id: str) -> PositionGuardianStateMachine | None:
        for sm in self.machines.values():
            if sm.config.trade_id == trade_id and not sm.state.closed:
                return sm
        return None

    def get(self, guard_id: str) -> PositionGuardianStateMachine | None:
        return self.machines.get(guard_id)

    def mark_closed(self, guard_id: str, reason: str, execution_summary: dict[str, Any] | None = None) -> None:
        sm = self.machines.get(guard_id)
        if sm is None:
            return
        sm.state.closed = True
        sm.state.exit_reason = reason
        if execution_summary is not None:
            sm.state.execution_summary = execution_summary
        self.db.save_guardian(sm.config, sm.state, mode=self.mode, status="CLOSED")

    def pause_all(self, paused: bool) -> None:
        self.global_paused = paused
        for sm in self.machines.values():
            if not sm.state.closed:
                sm.state.paused = paused
                self.db.save_guardian(
                    sm.config, sm.state, mode=self.mode, status="PAUSED" if paused else "ACTIVE"
                )

    def snapshot_all(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sm in self.machines.values():
            out.append(
                {
                    "guard_id": sm.config.guard_id,
                    "trade_id": sm.config.trade_id,
                    "symbol": sm.config.instrument.symbol,
                    "strategy_tag": sm.config.instrument.strategy_tag,
                    "direction": sm.config.direction,
                    "quantity": sm.config.quantity,
                    "config": sm.config.to_dict(),
                    "state": sm.state.to_dict(),
                }
            )
        return out

    async def reconcile_positions(self, live_positions_map: dict[str, int]) -> list[dict[str, Any]]:
        """Sync Guardian quantities down or close when TWS positions were reduced/closed externally."""
        actions: list[dict[str, Any]] = []
        for gid, sm in list(self.machines.items()):
            if sm.state.closed or gid in self._in_flight_exits:
                continue

            supported: list[int] = []
            for leg in sm.config.instrument.legs:
                held = int(live_positions_map.get(leg.leg_key(), 0))
                if leg.side == "BUY":
                    supported.append(max(0, held // leg.ratio) if held > 0 else 0)
                else:
                    supported.append(max(0, (-held) // leg.ratio) if held < 0 else 0)
            actual_pkg_qty = min(supported) if supported else 0

            if actual_pkg_qty == 0:
                sm.state.closed = True
                sm.state.exit_reason = "CLOSED_EXTERNALLY"
                self.db.save_guardian(sm.config, sm.state, mode=self.mode, status="CLOSED_EXTERNALLY")
                self.db.append_audit(
                    "GUARDIAN_EXTERNAL_CLOSE",
                    "guardian_manager",
                    gid,
                    {"trade_id": sm.config.trade_id, "previous_qty": sm.config.quantity},
                )
                self.db.push_alert(
                    "WARN",
                    "EXTERNAL_POSITION_CLOSED",
                    f"Guardian {gid} ({sm.config.instrument.symbol}) closed: position zeroed externally.",
                    {"guard_id": gid, "trade_id": sm.config.trade_id},
                )
                if self.on_external_close is not None:
                    await self.on_external_close(sm.config.trade_id, gid)
                actions.append({"guard_id": gid, "action": "CLOSED_EXTERNALLY"})
            elif actual_pkg_qty < sm.config.quantity:
                old_qty = sm.config.quantity
                sm.config.quantity = actual_pkg_qty
                self.db.save_guardian(
                    sm.config,
                    sm.state,
                    mode=self.mode,
                    status="PAUSED" if sm.state.paused else "ACTIVE",
                )
                self.db.append_audit(
                    "GUARDIAN_EXTERNAL_REDUCE",
                    "guardian_manager",
                    gid,
                    {"trade_id": sm.config.trade_id, "old_qty": old_qty, "new_qty": actual_pkg_qty},
                )
                self.db.push_alert(
                    "INFO",
                    "EXTERNAL_POSITION_REDUCED",
                    f"Guardian {gid} scaled qty {old_qty} -> {actual_pkg_qty} after external TWS reduction.",
                    {"guard_id": gid, "trade_id": sm.config.trade_id, "old_qty": old_qty, "new_qty": actual_pkg_qty},
                )
                actions.append({"guard_id": gid, "action": "REDUCED", "old_qty": old_qty, "new_qty": actual_pkg_qty})
        return actions

    async def step_all_once(self, now_et: datetime | None = None) -> list[GuardTickResult]:
        results: list[GuardTickResult] = []
        ref_et = now_et or datetime.now(ET)
        for gid, sm in list(self.machines.items()):
            if sm.state.closed or gid in self._in_flight_exits:
                continue
            try:
                pq = await self.quote_fetcher(sm.config.instrument)
            except Exception as exc:
                self.db.append_audit("GUARDIAN_QUOTE_ERROR", "guardian_manager", gid, {"error": str(exc)})
                continue

            if self.global_paused:
                sm.state.paused = True
            res = sm.on_tick(pq, now_et=ref_et)
            results.append(res)

            status_str = "PAUSED" if sm.state.paused else "ACTIVE"
            self.db.save_guardian(sm.config, sm.state, mode=self.mode, status=status_str)

            if res.events:
                self.db.append_audit(
                    "GUARDIAN_TICK_EVENTS",
                    "guardian_manager",
                    gid,
                    {"events": res.events, "mid": res.mid, "active_stop": res.active_stop, "tier": res.tier},
                )

            if res.status == "EXIT_TRIGGERED":
                self._in_flight_exits.add(gid)
                try:
                    await self.on_exit_triggered(sm.config, res)
                finally:
                    self._in_flight_exits.discard(gid)
        return results

    async def run_loop(self) -> None:
        while not self._stop_event.is_set():
            await self.step_all_once()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.tick_interval_sec)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self.run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

"""Live TWS Exit Guardian for SOXX 2026-12-18 Narrow-Wing Iron Condor.

Default strategy rules for SOXX 2026-12-18 (+105P / -110P / -155C / +160C) on U12786852
(entry gross credit $1.42 = Put $1.01 + Call $0.41; existing GTC take-profit BUY BAG @ $0.60):

Priority Order (P1 > P2 > P3 > P4):
- P1 Dual-Factor Hard Stop + Anti-Glitch:
  * Factor 1 (Spot, spread-noise immune):
    - Normal: spot <= $110.50 or >= $154.50 sustained 180s (hysteresis reset $111.00 / $154.00)
    - Emergency: spot <= $108.50 or >= $156.50 sustained 15s (allowed from 09:33 ET)
  * Factor 2 (Option Fair Value, anti-IV-explosion, active >= 09:40 ET):
    - Normal: ModelCost >= effective_credit + $0.88 ($2.30 full IC) AND MidCost >= thresh - $0.15 for 180s
    - Emergency: ModelCost >= effective_credit + $1.18 ($2.60 full IC) AND MidCost >= thresh - $0.15 for 15s
  * Opening Cooldown: 09:30-09:40 ET disables Factor 2 and Normal Spot; 09:33-09:40 ET allows Emergency Spot only.
- P2 Pre-FOMC Hard Time Stop:
  * 2026-12-08 15:00 ET (during US RTH) -> unconditionally cancel GTC and flatten all legs.
- P3 Profit-Lock Floor (active >= 09:40 ET):
  * Arm when ModelCost <= effective_credit - $0.67 ($0.75) & MidCost <= thresh + $0.07 for 120s.
  * Trigger full exit if rebound ModelCost >= effective_credit - $0.47 ($0.95) & MidCost >= thresh - $0.05 for 30s.
- P4 Single-Side Sweep & Defuse (FULL_IC only, active >= 09:40 ET, outside alert zone):
  * Sweep Call (155/160C): spot >= $114.00, Call Model <= $0.08 & Mid <= $0.10 for 120s (buyback cap $0.08).
  * Sweep Put (105/110P): spot <= $151.00, Put Model <= $0.15 & Mid <= $0.18 for 120s (buyback cap $0.15).
  * Always cancels 4-leg GTC before sweeping, and re-hangs 2-leg GTC (or restores 4-leg GTC on timeout).
"""

from __future__ import annotations

import argparse
import asyncio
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
DEFAULT_LOG_FILE = BASE_DIR / "output" / "ic_guard.log"
DEFAULT_STATE_FILE = BASE_DIR / "data" / "ic_guard_state.json"

ET = ZoneInfo("America/New_York")
BJT = ZoneInfo("Asia/Shanghai")
UTC = ZoneInfo("UTC")

BENIGN_TWS_CODES = set(range(2100, 2159))

MODE_FULL_IC = "FULL_IC"
MODE_PUT_ONLY = "PUT_SPREAD_ONLY"
MODE_CALL_ONLY = "CALL_SPREAD_ONLY"
MODE_CLOSED = "CLOSED"


def _is_valid_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_valid_pos(x: Any) -> bool:
    return _is_valid_num(x) and float(x) > 0.0


def is_us_rth(dt_et: datetime) -> bool:
    """Return True iff dt_et falls inside regular US market hours (Mon-Fri 09:30-16:00 ET)."""
    local = dt_et.astimezone(ET) if dt_et.tzinfo is not None else dt_et.replace(tzinfo=ET)
    if local.weekday() >= 5:
        return False
    hms = (local.hour, local.minute, local.second)
    return (9, 30, 0) <= hms < (16, 0, 0)


def _parse_hhmm(hhmm: str) -> tuple[int, int]:
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time string: {hhmm!r}")
    return int(parts[0]), int(parts[1])


def parse_et_datetime(dt_str: str | None) -> datetime | None:
    """Parse 'YYYY-MM-DD HH:MM' into a timezone-aware America/New_York datetime."""
    if not dt_str or not dt_str.strip():
        return None
    raw = dt_str.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=ET)
        except ValueError:
            continue
    raise ValueError(f"Invalid ET datetime string: {dt_str!r}")


@dataclass
class LegQuote:
    bid: float
    ask: float
    model_price: float

    @property
    def mid(self) -> float:
        return 0.5 * (float(self.bid) + float(self.ask))

    @property
    def spread(self) -> float:
        return float(self.ask) - float(self.bid)

    def is_valid(self, max_leg_spread: float = 1.20) -> bool:
        if not (_is_valid_num(self.bid) and _is_valid_num(self.ask) and _is_valid_num(self.model_price)):
            return False
        b = float(self.bid)
        a = float(self.ask)
        m = float(self.model_price)
        if b < 0.0 or a <= 0.0 or a < b or m < 0.0:
            return False
        # Allow bid == 0.0 only for far-OTM dust legs (ask <= $0.15)
        if b == 0.0 and a > 0.15:
            return False
        if (a - b) > max_leg_spread + 1e-9:
            return False
        return True


@dataclass
class IronCondorConfig:
    account: str = "U12786852"
    symbol: str = "SOXX"
    expiry: str = "20261218"
    long_put_strike: float = 105.0
    short_put_strike: float = 110.0
    short_call_strike: float = 155.0
    long_call_strike: float = 160.0

    entry_credit: float = 1.42
    put_entry_credit: float = 1.01
    call_entry_credit: float = 0.41

    tp_target_profit: float = 0.82
    enable_profit_lock: bool = True
    profit_lock_arm_profit: float = 0.67
    profit_lock_floor_profit: float = 0.47
    profit_lock_arm_secs: float = 120.0
    profit_lock_exit_secs: float = 30.0
    profit_lock_mid_tol: float = 0.07
    profit_lock_exit_mid_tol: float = 0.05

    spot_alert_low: float = 113.00
    spot_alert_high: float = 152.00
    spot_stop_low: float = 110.50
    spot_stop_high: float = 154.50
    spot_reset_low: float = 111.00
    spot_reset_high: float = 154.00
    spot_emergency_low: float = 108.50
    spot_emergency_high: float = 156.50
    normal_confirm_secs: float = 180.0
    emergency_confirm_secs: float = 15.0

    model_stop_loss: float = 0.88
    model_emergency_loss: float = 1.18
    mid_confirm_tolerance: float = 0.15
    model_reset_buffer: float = 0.10

    open_cooldown_end_et: str = "09:40"
    emergency_open_start_et: str = "09:33"
    max_leg_spread: float = 1.20
    max_total_spread_4leg: float = 2.80
    max_total_spread_2leg: float = 1.60
    max_quote_gap_secs: float = 20.0

    enable_single_side_sweep: bool = True
    call_sweep_min_spot: float = 114.00
    call_sweep_model_max: float = 0.08
    call_sweep_mid_max: float = 0.10
    call_sweep_limit: float = 0.08
    put_sweep_max_spot: float = 151.00
    put_sweep_model_max: float = 0.15
    put_sweep_mid_max: float = 0.18
    put_sweep_limit: float = 0.15
    sweep_confirm_secs: float = 120.0
    sweep_order_timeout_secs: float = 60.0
    sweep_retry_cooldown_secs: float = 600.0

    time_stop_dt_et: str | None = "2026-12-08 15:00"
    exit_bag_step_wait: float = 15.0
    exit_vert_step_wait: float = 12.0

    def signature(self) -> dict[str, Any]:
        return {
            "account": self.account,
            "symbol": self.symbol,
            "expiry": str(self.expiry),
            "long_put_strike": float(self.long_put_strike),
            "short_put_strike": float(self.short_put_strike),
            "short_call_strike": float(self.short_call_strike),
            "long_call_strike": float(self.long_call_strike),
        }

    def contract_matches(self, other_sig: dict[str, Any] | None) -> bool:
        if not isinstance(other_sig, dict):
            return False
        return (
            other_sig.get("account") == self.account
            and other_sig.get("symbol") == self.symbol
            and str(other_sig.get("expiry")) == str(self.expiry)
            and float(other_sig.get("long_put_strike", -1.0)) == float(self.long_put_strike)
            and float(other_sig.get("short_put_strike", -1.0)) == float(self.short_put_strike)
            and float(other_sig.get("short_call_strike", -1.0)) == float(self.short_call_strike)
            and float(other_sig.get("long_call_strike", -1.0)) == float(self.long_call_strike)
        )


@dataclass
class ICGuardState:
    mode: str = MODE_FULL_IC
    entry_credit: float = 1.42
    sweep_cost: float = 0.0
    swept_side: str | None = None
    profit_lock_armed: bool = False
    lowest_model_cost: float | None = None

    spot_normal_since: float | None = None
    spot_emergency_since: float | None = None
    model_normal_since: float | None = None
    model_emergency_since: float | None = None
    profit_arm_since: float | None = None
    profit_exit_since: float | None = None
    call_sweep_since: float | None = None
    put_sweep_since: float | None = None
    last_eval_ts: float | None = None
    last_valid_opt_ts: float | None = None
    last_sweep_attempt_ts: float | None = None

    active_gtc_order_id: int | None = None
    active_gtc_perm_id: int | None = None
    active_gtc_limit: float | None = None

    closed: bool = False
    exit_reason: str | None = None
    alert_active: bool = False
    last_heartbeat: str | None = None
    last_snapshot: dict[str, Any] | None = None
    execution_summary: dict[str, Any] | None = None

    @property
    def effective_credit(self) -> float:
        return round(float(self.entry_credit) - float(self.sweep_cost), 4)


@dataclass
class QuoteEval:
    opt_ok: bool
    reason: str
    put_mid: float = 0.0
    put_model: float = 0.0
    put_spread: float = 0.0
    call_mid: float = 0.0
    call_model: float = 0.0
    call_spread: float = 0.0
    active_mid: float = 0.0
    active_model: float = 0.0
    active_spread: float = 0.0


@dataclass
class Decision:
    action: str  # HOLD | EXIT_ALL | SWEEP_CALL | SWEEP_PUT | CLOSED
    reason: str
    status: str  # OK | BAD_QUOTE | COOLDOWN | EXIT_TRIGGERED | SWEEP_TRIGGERED | CLOSED
    stressed_side: str | None = None
    spot: float | None = None
    quote_eval: QuoteEval | None = None
    alert: bool = False
    events: list[str] = field(default_factory=list)


def evaluate_quotes(
    mode: str,
    put_long_q: LegQuote | None,
    put_short_q: LegQuote | None,
    call_short_q: LegQuote | None,
    call_long_q: LegQuote | None,
    config: IronCondorConfig,
) -> QuoteEval:
    """Validate leg quotes for the active position mode and compute spread mid/model costs."""
    need_put = mode in (MODE_FULL_IC, MODE_PUT_ONLY)
    need_call = mode in (MODE_FULL_IC, MODE_CALL_ONLY)

    put_mid = put_model = put_spread = 0.0
    call_mid = call_model = call_spread = 0.0

    if need_put:
        if put_long_q is None or put_short_q is None:
            return QuoteEval(False, "MISSING_PUT_QUOTES")
        if not put_long_q.is_valid(config.max_leg_spread):
            return QuoteEval(False, "INVALID_LONG_PUT_QUOTE")
        if not put_short_q.is_valid(config.max_leg_spread):
            return QuoteEval(False, "INVALID_SHORT_PUT_QUOTE")
        put_mid = round(max(0.0, put_short_q.mid - put_long_q.mid), 4)
        put_model = round(max(0.0, put_short_q.model_price - put_long_q.model_price), 4)
        put_spread = round(put_short_q.spread + put_long_q.spread, 4)

    if need_call:
        if call_short_q is None or call_long_q is None:
            return QuoteEval(False, "MISSING_CALL_QUOTES")
        if not call_short_q.is_valid(config.max_leg_spread):
            return QuoteEval(False, "INVALID_SHORT_CALL_QUOTE")
        if not call_long_q.is_valid(config.max_leg_spread):
            return QuoteEval(False, "INVALID_LONG_CALL_QUOTE")
        call_mid = round(max(0.0, call_short_q.mid - call_long_q.mid), 4)
        call_model = round(max(0.0, call_short_q.model_price - call_long_q.model_price), 4)
        call_spread = round(call_short_q.spread + call_long_q.spread, 4)

    active_mid = round(put_mid + call_mid, 4)
    active_model = round(put_model + call_model, 4)
    active_spread = round(put_spread + call_spread, 4)

    max_tot = config.max_total_spread_4leg if mode == MODE_FULL_IC else config.max_total_spread_2leg
    if active_spread > max_tot + 1e-9:
        return QuoteEval(
            False,
            f"WIDE_TOTAL_SPREAD({active_spread:.2f}>{max_tot:.2f})",
            put_mid=put_mid,
            put_model=put_model,
            put_spread=put_spread,
            call_mid=call_mid,
            call_model=call_model,
            call_spread=call_spread,
            active_mid=active_mid,
            active_model=active_model,
            active_spread=active_spread,
        )

    return QuoteEval(
        True,
        "OK",
        put_mid=put_mid,
        put_model=put_model,
        put_spread=put_spread,
        call_mid=call_mid,
        call_model=call_model,
        call_spread=call_spread,
        active_mid=active_mid,
        active_model=active_model,
        active_spread=active_spread,
    )


class IronCondorStateMachine:
    """Pure, deterministic state machine for dual-factor stops, profit-lock, and single-side sweep."""

    def __init__(self, config: IronCondorConfig, state: ICGuardState | None = None) -> None:
        self.config = config
        self.state = state if state is not None else ICGuardState(entry_credit=float(config.entry_credit))
        self._time_stop_dt = parse_et_datetime(config.time_stop_dt_et)
        self._cooldown_end_hm = _parse_hhmm(config.open_cooldown_end_et)
        self._emergency_open_hm = _parse_hhmm(config.emergency_open_start_et)

    def _reset_option_timers(self) -> None:
        self.state.model_normal_since = None
        self.state.model_emergency_since = None
        self.state.profit_arm_since = None
        self.state.profit_exit_since = None
        self.state.call_sweep_since = None
        self.state.put_sweep_since = None

    def _reset_all_timers(self) -> None:
        self.state.spot_normal_since = None
        self.state.spot_emergency_since = None
        self._reset_option_timers()

    @staticmethod
    def _advance_hysteresis_timer(
        since_ts: float | None,
        cond_active: bool,
        cond_reset: bool,
        now_ts: float,
        dt: float,
    ) -> tuple[float | None, float]:
        """Advance timer if cond_active, freeze in hysteresis band, or reset if cond_reset."""
        if cond_active:
            if since_ts is None:
                since_ts = now_ts
            return since_ts, max(0.0, now_ts - since_ts)
        if cond_reset:
            return None, 0.0
        # Inside hysteresis deadband: preserve accumulated time by shifting anchor forward
        if since_ts is not None and dt > 0.0:
            since_ts += dt
        return since_ts, 0.0

    def _stressed_side_from_spot(self, spot: float) -> str:
        if self.state.mode == MODE_PUT_ONLY:
            return "PUT"
        if self.state.mode == MODE_CALL_ONLY:
            return "CALL"
        mid_center = 0.5 * (self.config.short_put_strike + self.config.short_call_strike)
        return "PUT" if spot <= mid_center else "CALL"

    def _stressed_side_from_model(self, qeval: QuoteEval, spot: float | None) -> str:
        if self.state.mode == MODE_PUT_ONLY:
            return "PUT"
        if self.state.mode == MODE_CALL_ONLY:
            return "CALL"
        if qeval.opt_ok:
            put_loss = qeval.put_model - float(self.config.put_entry_credit)
            call_loss = qeval.call_model - float(self.config.call_entry_credit)
            return "PUT" if put_loss >= call_loss else "CALL"
        if spot is not None:
            return self._stressed_side_from_spot(spot)
        return "PUT"

    def record_sweep_filled(self, side: str, fill_cost: float, order_info: tuple[int | None, int | None, float | None] | None = None) -> None:
        """Transition state after a successful single-side sweep fill."""
        self.state.swept_side = side.upper()
        self.state.sweep_cost = round(float(fill_cost), 4)
        self.state.mode = MODE_PUT_ONLY if self.state.swept_side == "CALL" else MODE_CALL_ONLY
        self._reset_all_timers()
        self.state.profit_lock_armed = False
        self.state.lowest_model_cost = None
        if order_info is not None:
            self.state.active_gtc_order_id, self.state.active_gtc_perm_id, self.state.active_gtc_limit = order_info

    def on_tick(
        self,
        spot: float | None,
        put_long_q: LegQuote | None,
        put_short_q: LegQuote | None,
        call_short_q: LegQuote | None,
        call_long_q: LegQuote | None,
        now_et: datetime,
    ) -> Decision:
        if self.state.closed or self.state.mode == MODE_CLOSED:
            return Decision(
                action="CLOSED",
                reason=self.state.exit_reason or "ALREADY_CLOSED",
                status="CLOSED",
                spot=spot,
            )

        local_et = now_et.astimezone(ET) if now_et.tzinfo is not None else now_et.replace(tzinfo=ET)
        now_ts = local_et.timestamp()
        raw_dt = (now_ts - self.state.last_eval_ts) if self.state.last_eval_ts is not None else 0.0
        prev_et = datetime.fromtimestamp(self.state.last_eval_ts, tz=ET) if self.state.last_eval_ts is not None else None
        new_trading_day = prev_et is not None and prev_et.date() != local_et.date()
        if new_trading_day or raw_dt > 900.0:
            # Do not carry short-horizon confirmation streaks across overnight or >15m restart gaps
            self._reset_all_timers()
            self.state.last_valid_opt_ts = None
            raw_dt = 0.0
        dt = max(0.0, raw_dt)
        self.state.last_eval_ts = now_ts

        events: list[str] = []
        hm = (local_et.hour, local_et.minute)
        spot_ok = _is_valid_pos(spot)
        spot_val = float(spot) if spot_ok else None

        qeval = evaluate_quotes(
            self.state.mode,
            put_long_q,
            put_short_q,
            call_short_q,
            call_long_q,
            self.config,
        )

        # Evaluate outside RTH as non-triggering hold (and clear intraday timers)
        if not is_us_rth(local_et):
            self._reset_all_timers()
            self.state.last_valid_opt_ts = None
            return Decision(
                action="HOLD",
                reason="OUTSIDE_RTH",
                status="OK",
                spot=spot_val,
                quote_eval=qeval,
                events=events,
            )

        in_opening_pre_emergency = hm < self._emergency_open_hm
        in_opening_cooldown = hm < self._cooldown_end_hm

        # Active directional boundaries by current mode
        watch_put = self.state.mode in (MODE_FULL_IC, MODE_PUT_ONLY)
        watch_call = self.state.mode in (MODE_FULL_IC, MODE_CALL_ONLY)

        # =====================================================================
        # P1-A: Factor 1 (Spot Price Boundaries - active even if options wide!)
        # =====================================================================
        if spot_val is not None and not in_opening_pre_emergency:
            emerg_hit = (watch_put and spot_val <= self.config.spot_emergency_low) or (
                watch_call and spot_val >= self.config.spot_emergency_high
            )
            self.state.spot_emergency_since, emerg_elapsed = self._advance_hysteresis_timer(
                self.state.spot_emergency_since,
                cond_active=emerg_hit,
                cond_reset=not emerg_hit,
                now_ts=now_ts,
                dt=dt,
            )
            if emerg_hit and emerg_elapsed >= self.config.emergency_confirm_secs - 1e-9:
                side = self._stressed_side_from_spot(spot_val)
                reason = "SPOT_EMERGENCY_LOW" if side == "PUT" else "SPOT_EMERGENCY_HIGH"
                self.state.exit_reason = reason
                events.append(f"P1_EXIT:{reason}@spot={spot_val:.2f}({emerg_elapsed:.0f}s)")
                return Decision("EXIT_ALL", reason, "EXIT_TRIGGERED", side, spot_val, qeval, True, events)

            if not in_opening_cooldown:
                norm_hit = (watch_put and spot_val <= self.config.spot_stop_low) or (
                    watch_call and spot_val >= self.config.spot_stop_high
                )
                norm_safe = (not watch_put or spot_val >= self.config.spot_reset_low) and (
                    not watch_call or spot_val <= self.config.spot_reset_high
                )
                was_none = self.state.spot_normal_since is None
                self.state.spot_normal_since, norm_elapsed = self._advance_hysteresis_timer(
                    self.state.spot_normal_since,
                    cond_active=norm_hit,
                    cond_reset=norm_safe,
                    now_ts=now_ts,
                    dt=dt,
                )
                if was_none and self.state.spot_normal_since is not None:
                    events.append(f"SPOT_STOP_TIMER_START:spot={spot_val:.2f}")
                elif not was_none and self.state.spot_normal_since is None:
                    events.append(f"SPOT_STOP_TIMER_RESET:spot={spot_val:.2f}")

                if norm_hit and norm_elapsed >= self.config.normal_confirm_secs - 1e-9:
                    side = self._stressed_side_from_spot(spot_val)
                    reason = "SPOT_STOP_LOW" if side == "PUT" else "SPOT_STOP_HIGH"
                    self.state.exit_reason = reason
                    events.append(f"P1_EXIT:{reason}@spot={spot_val:.2f}({norm_elapsed:.0f}s)")
                    return Decision("EXIT_ALL", reason, "EXIT_TRIGGERED", side, spot_val, qeval, True, events)
            else:
                self.state.spot_normal_since = None

        # =====================================================================
        # P1-B: Factor 2 (Option Model + Mid Dual Confirmation, >= 09:40 ET)
        # =====================================================================
        eff_credit = self.state.effective_credit
        model_stop_thresh = round(eff_credit + float(self.config.model_stop_loss), 4)
        model_emerg_thresh = round(eff_credit + float(self.config.model_emergency_loss), 4)

        if in_opening_cooldown:
            self._reset_option_timers()
            self.state.last_valid_opt_ts = None
        elif not qeval.opt_ok:
            # Brief bad-quote gap <= max_quote_gap_secs preserves option timers; longer gap resets
            if self.state.last_valid_opt_ts is None or (now_ts - self.state.last_valid_opt_ts) > self.config.max_quote_gap_secs:
                self._reset_option_timers()
        else:
            if self.state.last_valid_opt_ts is not None and (now_ts - self.state.last_valid_opt_ts) > self.config.max_quote_gap_secs:
                self._reset_option_timers()
            opt_dt = (now_ts - self.state.last_valid_opt_ts) if self.state.last_valid_opt_ts is not None else dt
            opt_dt = max(0.0, min(opt_dt, self.config.max_quote_gap_secs))
            self.state.last_valid_opt_ts = now_ts

            # Track lowest observed model cost (for telemetry)
            if self.state.lowest_model_cost is None or qeval.active_model < self.state.lowest_model_cost:
                self.state.lowest_model_cost = qeval.active_model

            # Emergency Option Fair-Value Stop
            m_emerg_hit = (
                qeval.active_model >= model_emerg_thresh - 1e-9
                and qeval.active_mid >= (model_emerg_thresh - self.config.mid_confirm_tolerance) - 1e-9
            )
            self.state.model_emergency_since, m_emerg_elapsed = self._advance_hysteresis_timer(
                self.state.model_emergency_since,
                cond_active=m_emerg_hit,
                cond_reset=not m_emerg_hit,
                now_ts=now_ts,
                dt=opt_dt,
            )
            if m_emerg_hit and m_emerg_elapsed >= self.config.emergency_confirm_secs - 1e-9:
                side = self._stressed_side_from_model(qeval, spot_val)
                reason = "MODEL_EMERGENCY_STOP"
                self.state.exit_reason = reason
                events.append(
                    f"P1_EXIT:{reason}@mod={qeval.active_model:.2f},mid={qeval.active_mid:.2f}>={model_emerg_thresh:.2f}"
                )
                return Decision("EXIT_ALL", reason, "EXIT_TRIGGERED", side, spot_val, qeval, True, events)

            # Normal Option Fair-Value Stop
            m_norm_hit = (
                qeval.active_model >= model_stop_thresh - 1e-9
                and qeval.active_mid >= (model_stop_thresh - self.config.mid_confirm_tolerance) - 1e-9
            )
            m_norm_safe = qeval.active_model < (model_stop_thresh - self.config.model_reset_buffer) - 1e-9
            was_m_none = self.state.model_normal_since is None
            self.state.model_normal_since, m_norm_elapsed = self._advance_hysteresis_timer(
                self.state.model_normal_since,
                cond_active=m_norm_hit,
                cond_reset=m_norm_safe,
                now_ts=now_ts,
                dt=opt_dt,
            )
            if was_m_none and self.state.model_normal_since is not None:
                events.append(f"MODEL_STOP_TIMER_START:mod={qeval.active_model:.2f},mid={qeval.active_mid:.2f}")
            elif not was_m_none and self.state.model_normal_since is None:
                events.append(f"MODEL_STOP_TIMER_RESET:mod={qeval.active_model:.2f}")

            if m_norm_hit and m_norm_elapsed >= self.config.normal_confirm_secs - 1e-9:
                side = self._stressed_side_from_model(qeval, spot_val)
                reason = "MODEL_STOP_LOSS"
                self.state.exit_reason = reason
                events.append(
                    f"P1_EXIT:{reason}@mod={qeval.active_model:.2f},mid={qeval.active_mid:.2f}>={model_stop_thresh:.2f}"
                )
                return Decision("EXIT_ALL", reason, "EXIT_TRIGGERED", side, spot_val, qeval, True, events)

        # =====================================================================
        # P2: Pre-FOMC Hard Time Stop (regardless of option quote quality)
        # =====================================================================
        if self._time_stop_dt is not None and local_et >= self._time_stop_dt:
            self.state.exit_reason = "PRE_FOMC_TIME_STOP"
            events.append(f"P2_EXIT:PRE_FOMC_TIME_STOP({self.config.time_stop_dt_et} ET)")
            side = self._stressed_side_from_model(qeval, spot_val)
            return Decision("EXIT_ALL", "PRE_FOMC_TIME_STOP", "EXIT_TRIGGERED", side, spot_val, qeval, False, events)

        # Cooldown or bad option quotes stop evaluation before P3/P4
        if in_opening_cooldown:
            return Decision("HOLD", "OPEN_COOLDOWN", "COOLDOWN", spot=spot_val, quote_eval=qeval, events=events)

        if not qeval.opt_ok:
            events.append(f"BAD_QUOTE:{qeval.reason}")
            return Decision("HOLD", qeval.reason, "BAD_QUOTE", spot=spot_val, quote_eval=qeval, events=events)

        # =====================================================================
        # P3: Profit-Lock Trailing Floor
        # =====================================================================
        if self.config.enable_profit_lock:
            arm_thresh = max(0.0, round(eff_credit - float(self.config.profit_lock_arm_profit), 4))
            floor_thresh = max(0.0, round(eff_credit - float(self.config.profit_lock_floor_profit), 4))
            if not self.state.profit_lock_armed:
                arm_hit = (
                    qeval.active_model <= arm_thresh + 1e-9
                    and qeval.active_mid <= (arm_thresh + self.config.profit_lock_mid_tol) + 1e-9
                )
                self.state.profit_arm_since, arm_elapsed = self._advance_hysteresis_timer(
                    self.state.profit_arm_since,
                    cond_active=arm_hit,
                    cond_reset=not arm_hit,
                    now_ts=now_ts,
                    dt=opt_dt,
                )
                if arm_hit and arm_elapsed >= self.config.profit_lock_arm_secs - 1e-9:
                    self.state.profit_lock_armed = True
                    self.state.profit_arm_since = None
                    events.append(f"PROFIT_LOCK_ARMED:mod={qeval.active_model:.2f}<={arm_thresh:.2f},floor={floor_thresh:.2f}")
            else:
                exit_hit = (
                    qeval.active_model >= floor_thresh - 1e-9
                    and qeval.active_mid >= (floor_thresh - self.config.profit_lock_exit_mid_tol) - 1e-9
                )
                self.state.profit_exit_since, p_exit_elapsed = self._advance_hysteresis_timer(
                    self.state.profit_exit_since,
                    cond_active=exit_hit,
                    cond_reset=qeval.active_model < (floor_thresh - 0.05) - 1e-9,
                    now_ts=now_ts,
                    dt=opt_dt,
                )
                if exit_hit and p_exit_elapsed >= self.config.profit_lock_exit_secs - 1e-9:
                    self.state.exit_reason = "PROFIT_LOCK_EXIT"
                    events.append(f"P3_EXIT:PROFIT_LOCK_EXIT@mod={qeval.active_model:.2f}>={floor_thresh:.2f}")
                    side = self._stressed_side_from_model(qeval, spot_val)
                    return Decision("EXIT_ALL", "PROFIT_LOCK_EXIT", "EXIT_TRIGGERED", side, spot_val, qeval, False, events)

        # Alert zone calculation (for telemetry and gating P4 single-side sweep)
        alert_spot = spot_val is not None and (
            (watch_put and spot_val <= self.config.spot_alert_low)
            or (watch_call and spot_val >= self.config.spot_alert_high)
        )
        alert_model = qeval.active_model >= round(eff_credit + 0.53, 4) - 1e-9
        is_alert = bool(alert_spot or alert_model)
        if is_alert and not self.state.alert_active:
            events.append(f"ALERT_ZONE_ENTER:spot={spot_val},mod={qeval.active_model:.2f}")
        elif not is_alert and self.state.alert_active:
            events.append(f"ALERT_ZONE_EXIT:spot={spot_val},mod={qeval.active_model:.2f}")
        self.state.alert_active = is_alert

        # =====================================================================
        # P4: Single-Side Sweep & Defuse (FULL_IC only, outside alert zone)
        # =====================================================================
        cooldown_ok = (
            self.state.last_sweep_attempt_ts is None
            or (now_ts - self.state.last_sweep_attempt_ts) >= self.config.sweep_retry_cooldown_secs - 1e-9
        )
        if self.config.enable_single_side_sweep and self.state.mode == MODE_FULL_IC and spot_val is not None and not is_alert and cooldown_ok:
            call_sweep_hit = (
                spot_val >= self.config.call_sweep_min_spot - 1e-9
                and qeval.call_model <= self.config.call_sweep_model_max + 1e-9
                and qeval.call_mid <= self.config.call_sweep_mid_max + 1e-9
            )
            self.state.call_sweep_since, c_sw_elapsed = self._advance_hysteresis_timer(
                self.state.call_sweep_since,
                cond_active=call_sweep_hit,
                cond_reset=not call_sweep_hit,
                now_ts=now_ts,
                dt=opt_dt,
            )
            if call_sweep_hit and c_sw_elapsed >= self.config.sweep_confirm_secs - 1e-9:
                events.append(f"P4_SWEEP_CALL:call_mod={qeval.call_model:.2f},call_mid={qeval.call_mid:.2f}")
                return Decision("SWEEP_CALL", "SWEEP_CALL_DEFUSE", "SWEEP_TRIGGERED", "CALL", spot_val, qeval, False, events)

            put_sweep_hit = (
                spot_val <= self.config.put_sweep_max_spot + 1e-9
                and qeval.put_model <= self.config.put_sweep_model_max + 1e-9
                and qeval.put_mid <= self.config.put_sweep_mid_max + 1e-9
            )
            self.state.put_sweep_since, p_sw_elapsed = self._advance_hysteresis_timer(
                self.state.put_sweep_since,
                cond_active=put_sweep_hit,
                cond_reset=not put_sweep_hit,
                now_ts=now_ts,
                dt=opt_dt,
            )
            if put_sweep_hit and p_sw_elapsed >= self.config.sweep_confirm_secs - 1e-9:
                events.append(f"P4_SWEEP_PUT:put_mod={qeval.put_model:.2f},put_mid={qeval.put_mid:.2f}")
                return Decision("SWEEP_PUT", "SWEEP_PUT_DEFUSE", "SWEEP_TRIGGERED", "PUT", spot_val, qeval, False, events)
        else:
            self.state.call_sweep_since = None
            self.state.put_sweep_since = None

        return Decision(
            action="HOLD",
            reason="MONITORING",
            status="OK",
            spot=spot_val,
            quote_eval=qeval,
            alert=is_alert,
            events=events,
        )


def save_state(state_file: Path, config: IronCondorConfig, state: ICGuardState) -> None:
    """Atomically persist IC guardian state and config signature to JSON."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config.signature(),
        "state": asdict(state),
    }
    fd, tmp_path = tempfile.mkstemp(prefix=".ic_guard_state_", suffix=".tmp", dir=str(state_file.parent))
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


def load_state(state_file: Path, config: IronCondorConfig, reset: bool = False) -> ICGuardState:
    """Load persisted ICGuardState if file exists and matches config contract; otherwise fresh state."""
    if reset or not state_file.exists():
        return ICGuardState(entry_credit=float(config.entry_credit))
    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
        saved_cfg = raw.get("config")
        if not config.contract_matches(saved_cfg):
            return ICGuardState(entry_credit=float(config.entry_credit))
        st_dict = raw.get("state") or {}
        valid_fields = set(ICGuardState.__dataclass_fields__.keys())
        filtered = {k: v for k, v in st_dict.items() if k in valid_fields}
        return ICGuardState(**filtered)
    except Exception:
        return ICGuardState(entry_credit=float(config.entry_credit))


def _format_ts(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(UTC)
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


def inspect_ic_positions(ib: IB, config: IronCondorConfig) -> dict[str, Any]:
    """Inspect TWS positions for the 4 target SOXX Iron Condor legs."""
    qty_lp = 0
    qty_sp = 0
    qty_sc = 0
    qty_lc = 0
    contracts: dict[str, Any] = {"lp": None, "sp": None, "sc": None, "lc": None}
    avg_costs: dict[str, float | None] = {"lp": None, "sp": None, "sc": None, "lc": None}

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
            q = int(round(pos.position))
            if c.right == "P" and strike == float(config.long_put_strike):
                qty_lp = q
                contracts["lp"] = c
                avg_costs["lp"] = float(pos.avgCost) / 100.0
            elif c.right == "P" and strike == float(config.short_put_strike):
                qty_sp = q
                contracts["sp"] = c
                avg_costs["sp"] = float(pos.avgCost) / 100.0
            elif c.right == "C" and strike == float(config.short_call_strike):
                qty_sc = q
                contracts["sc"] = c
                avg_costs["sc"] = float(pos.avgCost) / 100.0
            elif c.right == "C" and strike == float(config.long_call_strike):
                qty_lc = q
                contracts["lc"] = c
                avg_costs["lc"] = float(pos.avgCost) / 100.0

    put_intact = qty_lp > 0 and qty_sp < 0 and qty_lp == -qty_sp
    call_intact = qty_sc < 0 and qty_lc > 0 and qty_lc == -qty_sc
    any_open = any(q != 0 for q in (qty_lp, qty_sp, qty_sc, qty_lc))

    if put_intact and call_intact:
        derived_mode = MODE_FULL_IC
    elif put_intact and qty_sc == 0 and qty_lc == 0:
        derived_mode = MODE_PUT_ONLY
    elif call_intact and qty_lp == 0 and qty_sp == 0:
        derived_mode = MODE_CALL_ONLY
    elif not any_open:
        derived_mode = MODE_CLOSED
    else:
        derived_mode = "PARTIAL_OR_BROKEN"

    return {
        "qty_lp": qty_lp,
        "qty_sp": qty_sp,
        "qty_sc": qty_sc,
        "qty_lc": qty_lc,
        "put_intact": put_intact,
        "call_intact": call_intact,
        "any_open": any_open,
        "derived_mode": derived_mode,
        "contracts": contracts,
        "avg_costs": avg_costs,
    }


def build_close_bag(config: IronCondorConfig, con_ids: dict[str, int], mode: str) -> Contract:
    """Build a clean SMART BAG contract for BUYING back the held credit position.

    Using action='BUY' on the LimitOrder executes these exact leg directions:
    - PUT close:  SELL long_put (105P), BUY short_put (110P)
    - CALL close: BUY short_call (155C), SELL long_call (160C)
    """
    legs: list[ComboLeg] = []
    if mode in (MODE_FULL_IC, MODE_PUT_ONLY):
        legs.append(ComboLeg(conId=int(con_ids["lp"]), ratio=1, action="SELL", exchange="SMART"))
        legs.append(ComboLeg(conId=int(con_ids["sp"]), ratio=1, action="BUY", exchange="SMART"))
    if mode in (MODE_FULL_IC, MODE_CALL_ONLY):
        legs.append(ComboLeg(conId=int(con_ids["sc"]), ratio=1, action="BUY", exchange="SMART"))
        legs.append(ComboLeg(conId=int(con_ids["lc"]), ratio=1, action="SELL", exchange="SMART"))
    if not legs:
        raise ValueError(f"Cannot build close BAG for mode={mode!r}")
    return Contract(
        symbol=config.symbol,
        secType="BAG",
        currency="USD",
        exchange="SMART",
        comboLegs=legs,
    )


def make_clean_buy_order(
    config: IronCondorConfig,
    qty: int,
    lmt_price: float,
    tif: str = "DAY",
    order_id: int = 0,
    perm_id: int = 0,
) -> LimitOrder:
    """Build a fresh LimitOrder free of localized TWS-echoed strings (e.g., '无')."""
    kwargs: dict[str, Any] = {
        "action": "BUY",
        "totalQuantity": int(qty),
        "lmtPrice": round(float(lmt_price), 2),
        "tif": tif,
        "outsideRth": False,
        "account": config.account,
        "overridePercentageConstraints": True,
        "transmit": True,
    }
    if order_id:
        kwargs["orderId"] = int(order_id)
    if perm_id:
        kwargs["permId"] = int(perm_id)
    return LimitOrder(**kwargs)


def _fetch_soxx_open_trades(ib: IB, config: IronCondorConfig) -> list[Any]:
    req_all = ib.reqAllOpenOrders() if hasattr(ib, "reqAllOpenOrders") else []
    local_open = ib.openTrades() if hasattr(ib, "openTrades") else []
    done_states = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
    seen: dict[Any, Any] = {}
    for tr in list(req_all or []) + list(local_open or []):
        if getattr(tr.contract, "symbol", "") != config.symbol:
            continue
        tr_acct = getattr(tr.order, "account", "")
        if config.account and tr_acct and tr_acct != config.account:
            continue
        if tr.orderStatus.status in done_states:
            continue
        key = tr.order.permId or tr.order.orderId
        seen[key] = tr
    return list(seen.values())


def cancel_all_soxx_open_orders(ib: IB, config: IronCondorConfig, log: Callable[[str], None]) -> bool:
    """Cancel all active SOXX orders on config.account and verify none remain."""
    open_soxx = _fetch_soxx_open_trades(ib, config)
    if not open_soxx:
        return True
    for tr in open_soxx:
        log(
            f"CANCEL_OPEN_ORDER: orderId={tr.order.orderId} permId={tr.order.permId} "
            f"({tr.contract.secType} {tr.order.action} {tr.order.totalQuantity} @ {tr.order.lmtPrice} {tr.order.tif})"
        )
        ib.cancelOrder(tr.order)
    for _ in range(8):
        ib.sleep(0.25)
        rem = _fetch_soxx_open_trades(ib, config)
        if not rem:
            return True
    rem = _fetch_soxx_open_trades(ib, config)
    if rem:
        log(f"CANCEL_FAILED: Remaining active SOXX orders could not be cancelled: {len(rem)}")
        return False
    return True


def place_gtc_take_profit(
    ib: IB,
    config: IronCondorConfig,
    state: ICGuardState,
    con_ids: dict[str, int],
    mode: str,
    target_limit: float,
    qty: int,
    log: Callable[[str], None],
) -> bool:
    """Validate margin release via whatIfOrder and place a closing GTC BUY BAG take-profit."""
    bag = build_close_bag(config, con_ids, mode)
    lmt = max(0.05, round(float(target_limit), 2))
    test_order = make_clean_buy_order(config, qty=qty, lmt_price=lmt, tif="GTC")

    whatif = ib.whatIfOrder(bag, test_order)
    if whatif is None:
        log("GTC_WHATIF_ABORT: whatIfOrder returned None.")
        return False
    warn = str(getattr(whatif, "warningText", "") or "").strip()
    if warn:
        log(f"GTC_WHATIF_ABORT: Non-empty warningText={warn!r}")
        return False
    try:
        margin_chg = float(whatif.initMarginChange)
    except (TypeError, ValueError):
        log(f"GTC_WHATIF_ABORT: Unparseable initMarginChange={whatif.initMarginChange!r}")
        return False
    if not math.isfinite(margin_chg) or margin_chg > -1500.0:
        log(f"GTC_WHATIF_ABORT: initMarginChange={margin_chg:.2f} HKD is not <= -1500.0 (safety gate).")
        return False

    live_order = make_clean_buy_order(config, qty=qty, lmt_price=lmt, tif="GTC")
    trade = ib.placeOrder(bag, live_order)
    for _ in range(20):
        ib.sleep(0.5)
        st = trade.orderStatus.status
        pid = trade.order.permId
        if st in ("Cancelled", "ApiCancelled", "Inactive"):
            log(f"GTC_ORDER_REJECTED: orderId={trade.order.orderId} status={st}")
            return False
        if st in ("Submitted", "PreSubmitted") and pid != 0:
            break
        if st == "Filled":
            break

    state.active_gtc_order_id = int(trade.order.orderId)
    state.active_gtc_perm_id = int(trade.order.permId)
    state.active_gtc_limit = lmt
    log(
        f"GTC_PLACED: mode={mode} orderId={trade.order.orderId} permId={trade.order.permId} "
        f"BUY {qty} BAG LMT @ ${lmt:.2f} GTC status={trade.orderStatus.status} (whatIf dMargin={margin_chg:.2f} HKD)"
    )
    return trade.orderStatus.status in ("Submitted", "PreSubmitted", "Filled")


def _extract_leg_quote(ticker: Any) -> LegQuote | None:
    if ticker is None:
        return None
    b = getattr(ticker, "bid", None)
    a = getattr(ticker, "ask", None)
    g = getattr(ticker, "modelGreeks", None)
    mp = getattr(g, "optPrice", None) if g is not None else None
    if not (_is_valid_num(b) and _is_valid_num(a) and _is_valid_num(mp)):
        return None
    return LegQuote(float(b), float(a), float(mp))


def _record_trade_fills(trade: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for fl in getattr(trade, "fills", []) or []:
        ex = fl.execution
        cr = getattr(fl, "commissionReport", None)
        c = fl.contract
        if getattr(c, "secType", "") == "BAG":
            continue
        comm = getattr(cr, "commission", None) if cr else None
        if comm is not None and comm >= 1e100:
            comm = None
        records.append(
            {
                "symbol": getattr(c, "localSymbol", "") or c.symbol,
                "secType": c.secType,
                "strike": getattr(c, "strike", None),
                "right": getattr(c, "right", None),
                "side": ex.side,
                "shares": float(ex.shares),
                "price": float(ex.price),
                "commission": float(comm) if comm is not None else None,
                "execId": ex.execId,
            }
        )
    return records


def execute_full_exit(
    ib: IB,
    config: IronCondorConfig,
    state: ICGuardState,
    con_ids: dict[str, int],
    tickers: dict[str, Any],
    stressed_side: str | None = None,
    *,
    dry_run: bool = True,
    log: Callable[[str], None] = print,
    state_file: Path | None = None,
) -> dict[str, Any]:
    """Safely close all held SOXX Iron Condor legs (cancels GTC first, 4-leg BAG -> 2-leg verticals)."""
    pos_info = inspect_ic_positions(ib, config)
    if not pos_info["any_open"]:
        log("SAFE_GUARD: SOXX Iron Condor positions are already flat. Placing zero orders.")
        state.closed = True
        state.mode = MODE_CLOSED
        state.exit_reason = state.exit_reason or "ALREADY_FLAT"
        summary = {"status": "ALREADY_FLAT", "fills": []}
        state.execution_summary = summary
        if state_file is not None:
            save_state(state_file, config, state)
        return summary

    if dry_run:
        log(
            f"DRY_RUN_EXIT: reason={state.exit_reason}, mode={pos_info['derived_mode']}, "
            f"stressed_side={stressed_side}, qtys=({pos_info['qty_lp']},{pos_info['qty_sp']},{pos_info['qty_sc']},{pos_info['qty_lc']}) "
            f"— no live order submitted."
        )
        return {"status": "DRY_RUN_TRIGGERED", "reason": state.exit_reason, "mode": pos_info["derived_mode"]}

    if not cancel_all_soxx_open_orders(ib, config, log):
        return {"status": "CANCEL_FAILED", "reason": state.exit_reason}

    state.active_gtc_order_id = None
    state.active_gtc_perm_id = None
    state.active_gtc_limit = None

    all_fills: list[dict[str, Any]] = []
    pos_now = inspect_ic_positions(ib, config)

    # Path A: 4-leg atomic BAG step-up if full IC held
    if pos_now["derived_mode"] == MODE_FULL_IC:
        qty = pos_now["qty_lp"]
        q_eval = evaluate_quotes(
            MODE_FULL_IC,
            _extract_leg_quote(tickers.get("lp")),
            _extract_leg_quote(tickers.get("sp")),
            _extract_leg_quote(tickers.get("sc")),
            _extract_leg_quote(tickers.get("lc")),
            config,
        )
        init_ref = min(q_eval.active_model, q_eval.active_mid) if q_eval.opt_ok else max(0.20, state.effective_credit + 0.50)
        init_lmt = min(4.95, max(0.05, round(init_ref, 2)))
        max_cap = min(4.95, round((q_eval.active_model if q_eval.opt_ok else init_lmt) + 0.25, 2))
        bag = build_close_bag(config, con_ids, MODE_FULL_IC)
        order = make_clean_buy_order(config, qty=qty, lmt_price=init_lmt, tif="DAY")
        log(f"EXIT_4LEG_START: BUY {qty} BAG LMT @ ${init_lmt:.2f} (cap=${max_cap:.2f})")
        trade = ib.placeOrder(bag, order)

        cur_lmt = init_lmt
        for step in range(4):
            if step > 0:
                q_live = evaluate_quotes(
                    MODE_FULL_IC,
                    _extract_leg_quote(tickers.get("lp")),
                    _extract_leg_quote(tickers.get("sp")),
                    _extract_leg_quote(tickers.get("sc")),
                    _extract_leg_quote(tickers.get("lc")),
                    config,
                )
                ref = round(0.5 * (q_live.active_model + q_live.active_mid), 2) if q_live.opt_ok else cur_lmt
                cur_lmt = min(max_cap, max(round(cur_lmt + 0.04, 2), ref))
                mod_order = make_clean_buy_order(
                    config,
                    qty=qty,
                    lmt_price=cur_lmt,
                    tif="DAY",
                    order_id=trade.order.orderId,
                    perm_id=trade.order.permId,
                )
                log(f"EXIT_4LEG_STEP_{step}: Modifying LMT -> ${cur_lmt:.2f}")
                trade = ib.placeOrder(bag, mod_order)

            polls = max(1, int(round(config.exit_bag_step_wait)))
            for _ in range(polls):
                ib.sleep(1.0)
                if trade.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                    break
            if trade.orderStatus.status == "Filled":
                break

        all_fills.extend(_record_trade_fills(trade))
        if trade.orderStatus.status == "Filled":
            log(f"EXIT_4LEG_FILLED: avgFillPrice={trade.orderStatus.avgFillPrice:.4f}")
        else:
            log(f"EXIT_4LEG_INCOMPLETE: status={trade.orderStatus.status}; cancelling 4-leg BAG for 2-leg vertical fallback.")
            ib.cancelOrder(trade.order)
            ib.sleep(1.5)

    # Path B: Safe 2-leg vertical fallback (stressed side first; NEVER strips protection from open short!)
    pos_rem = inspect_ic_positions(ib, config)
    verticals: list[tuple[str, int, str]] = []
    if pos_rem["put_intact"]:
        verticals.append(("PUT", pos_rem["qty_lp"], MODE_PUT_ONLY))
    if pos_rem["call_intact"]:
        verticals.append(("CALL", pos_rem["qty_lc"], MODE_CALL_ONLY))

    if stressed_side == "CALL":
        verticals.sort(key=lambda item: 0 if item[0] == "CALL" else 1)
    else:
        verticals.sort(key=lambda item: 0 if item[0] == "PUT" else 1)

    for v_side, v_qty, v_mode in verticals:
        v_bag = build_close_bag(config, con_ids, v_mode)
        short_tk = tickers.get("sp") if v_side == "PUT" else tickers.get("sc")
        long_tk = tickers.get("lp") if v_side == "PUT" else tickers.get("lc")

        def _vert_ref_prices() -> tuple[float, float]:
            q_v = evaluate_quotes(
                v_mode,
                _extract_leg_quote(tickers.get("lp")),
                _extract_leg_quote(tickers.get("sp")),
                _extract_leg_quote(tickers.get("sc")),
                _extract_leg_quote(tickers.get("lc")),
                config,
            )
            sb = getattr(short_tk, "bid", None)
            sa = getattr(short_tk, "ask", None)
            lb = getattr(long_tk, "bid", None)
            la = getattr(long_tk, "ask", None)
            nat_ask = 0.0
            if _is_valid_num(sa) and _is_valid_num(lb) and float(sa) > 0 and float(lb) >= 0:
                nat_ask = max(0.02, round(float(sa) - float(lb), 2))
            if q_v.opt_ok:
                mid_v = q_v.put_mid if v_side == "PUT" else q_v.call_mid
                mod_v = q_v.put_model if v_side == "PUT" else q_v.call_model
                base_mid = max(0.02, round(0.5 * (mid_v + mod_v), 2))
                return min(4.95, base_mid), min(4.95, max(base_mid, nat_ask or base_mid))
            if _is_valid_num(sb) and _is_valid_num(sa) and _is_valid_num(lb) and _is_valid_num(la) and float(sa) > 0:
                raw_mid = max(0.02, round(0.5 * (float(sb) + float(sa)) - 0.5 * (float(lb) + float(la)), 2))
                return min(4.95, raw_mid), min(4.95, max(raw_mid, nat_ask or raw_mid))
            return 2.20, 4.95

        v_mid, v_nat_ask = _vert_ref_prices()
        v_lmt = min(4.95, max(0.02, round(v_mid, 2)))
        v_order = make_clean_buy_order(config, qty=v_qty, lmt_price=v_lmt, tif="DAY")
        log(f"EXIT_VERT_START ({v_side}): BUY {v_qty} BAG LMT @ ${v_lmt:.2f} (natAsk=${v_nat_ask:.2f})")
        v_trade = ib.placeOrder(v_bag, v_order)

        for step in range(4):
            if step > 0:
                cur_mid, cur_nat = _vert_ref_prices()
                if step == 1:
                    next_v = round(0.5 * (cur_mid + cur_nat), 2)
                elif step == 2:
                    next_v = round(cur_nat, 2)
                else:
                    next_v = round(cur_nat + 0.05, 2)
                v_lmt = min(4.95, max(round(v_lmt + 0.03, 2), next_v))
                mod_v = make_clean_buy_order(
                    config,
                    qty=v_qty,
                    lmt_price=v_lmt,
                    tif="DAY",
                    order_id=v_trade.order.orderId,
                    perm_id=v_trade.order.permId,
                )
                log(f"EXIT_VERT_STEP_{step} ({v_side}): Modifying LMT -> ${v_lmt:.2f}")
                v_trade = ib.placeOrder(v_bag, mod_v)

            polls = max(1, int(round(config.exit_vert_step_wait)))
            for _ in range(polls):
                ib.sleep(1.0)
                if v_trade.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                    break
            if v_trade.orderStatus.status == "Filled":
                break

        all_fills.extend(_record_trade_fills(v_trade))
        if v_trade.orderStatus.status == "Filled":
            log(f"EXIT_VERT_FILLED ({v_side}): avgFillPrice={v_trade.orderStatus.avgFillPrice:.4f}")
        else:
            log(f"EXIT_VERT_UNFILLED ({v_side}): status={v_trade.orderStatus.status}; cancelling.")
            ib.cancelOrder(v_trade.order)
            ib.sleep(1.0)

    ib.sleep(0.5)
    final_pos = inspect_ic_positions(ib, config)
    if final_pos["derived_mode"] == "PARTIAL_OR_BROKEN":
        log(
            f"CRITICAL_PARTIAL_POSITION: Manual attention required! "
            f"qtys=(LP={final_pos['qty_lp']}, SP={final_pos['qty_sp']}, SC={final_pos['qty_sc']}, LC={final_pos['qty_lc']})"
        )

    total_debit = 0.0
    total_comm = 0.0
    for f in all_fills:
        sgn = +1.0 if f["side"] == "BOT" else -1.0
        total_debit += sgn * float(f["price"]) * float(f["shares"]) * 100.0
        if f.get("commission") is not None:
            total_comm += float(f["commission"])

    summary = {
        "status": "CLOSED" if not final_pos["any_open"] else "PARTIAL",
        "exit_reason": state.exit_reason,
        "fills": all_fills,
        "close_debit_usd": round(total_debit, 2),
        "close_commission_usd": round(total_comm, 4),
        "remaining_mode": final_pos["derived_mode"],
    }
    state.execution_summary = summary
    if not final_pos["any_open"]:
        state.closed = True
        state.mode = MODE_CLOSED
    if state_file is not None:
        save_state(state_file, config, state)

    log(
        f"EXIT_COMPLETE: status={summary['status']} closeDebit=${total_debit:.2f} "
        f"comm=${total_comm:.2f} remMode={final_pos['derived_mode']}"
    )
    return summary


def execute_single_side_sweep(
    ib: IB,
    config: IronCondorConfig,
    state: ICGuardState,
    sm: IronCondorStateMachine,
    con_ids: dict[str, int],
    tickers: dict[str, Any],
    side: str,
    *,
    dry_run: bool = True,
    log: Callable[[str], None] = print,
    state_file: Path | None = None,
) -> dict[str, Any]:
    """Passively sweep the near-worthless wing spread and re-hang GTC on the remaining spread."""
    side_u = side.upper()
    cap = float(config.call_sweep_limit if side_u == "CALL" else config.put_sweep_limit)
    pos_info = inspect_ic_positions(ib, config)
    if pos_info["derived_mode"] != MODE_FULL_IC:
        log(f"SWEEP_SKIP ({side_u}): Position mode is {pos_info['derived_mode']}, expected FULL_IC.")
        return {"status": "SKIPPED", "reason": pos_info["derived_mode"]}

    qty = pos_info["qty_lp"]
    qeval = evaluate_quotes(
        MODE_FULL_IC,
        _extract_leg_quote(tickers.get("lp")),
        _extract_leg_quote(tickers.get("sp")),
        _extract_leg_quote(tickers.get("sc")),
        _extract_leg_quote(tickers.get("lc")),
        config,
    )
    ref_mid = (qeval.call_mid if side_u == "CALL" else qeval.put_mid) if qeval.opt_ok else cap
    sweep_lmt = min(cap, max(0.01, round(ref_mid, 2)))

    if dry_run:
        log(
            f"DRY_RUN_SWEEP ({side_u}): Would cancel 4-leg GTC, BUY 2-leg {side_u} spread @ <= ${sweep_lmt:.2f} "
            f"(cap=${cap:.2f}), then re-hang 2-leg GTC."
        )
        return {"status": "DRY_RUN_SWEEP", "side": side_u, "limit": sweep_lmt}

    state.last_sweep_attempt_ts = time.time()
    if state_file is not None:
        save_state(state_file, config, state)

    if not cancel_all_soxx_open_orders(ib, config, log):
        return {"status": "CANCEL_FAILED", "side": side_u}

    state.active_gtc_order_id = None
    state.active_gtc_perm_id = None
    state.active_gtc_limit = None

    sweep_mode = MODE_CALL_ONLY if side_u == "CALL" else MODE_PUT_ONLY
    rem_mode = MODE_PUT_ONLY if side_u == "CALL" else MODE_CALL_ONLY
    sweep_bag = build_close_bag(config, con_ids, sweep_mode)
    sweep_order = make_clean_buy_order(config, qty=qty, lmt_price=sweep_lmt, tif="DAY")

    log(f"SWEEP_START ({side_u}): BUY {qty} BAG LMT @ ${sweep_lmt:.2f} (cap=${cap:.2f}, timeout={config.sweep_order_timeout_secs:.0f}s)")
    trade = ib.placeOrder(sweep_bag, sweep_order)

    polls = max(1, int(round(config.sweep_order_timeout_secs)))
    for _ in range(polls):
        ib.sleep(1.0)
        if trade.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
            break

    filled = trade.orderStatus.status == "Filled"
    if not filled:
        log(f"SWEEP_UNFILLED ({side_u}): status={trade.orderStatus.status}; cancelling sweep order.")
        ib.cancelOrder(trade.order)
        ib.sleep(1.5)

    # Re-verify real TWS positions in case of cancel-fill race
    pos_after = inspect_ic_positions(ib, config)
    if pos_after["derived_mode"] == rem_mode:
        raw_fill = float(trade.orderStatus.avgFillPrice or 0.0)
        fill_cost = raw_fill if raw_fill > 0.0 else sweep_lmt
        new_gtc_lmt = max(0.05, round(float(state.entry_credit) - fill_cost - float(config.tp_target_profit), 2))
        sm.record_sweep_filled(side_u, fill_cost)
        gtc_ok = place_gtc_take_profit(ib, config, state, con_ids, rem_mode, new_gtc_lmt, qty, log)
        if state_file is not None:
            save_state(state_file, config, state)
        log(
            f"SWEEP_COMPLETE ({side_u}): fill=${fill_cost:.4f} -> mode={state.mode}, "
            f"eff_credit=${state.effective_credit:.4f}, new_GTC=${new_gtc_lmt:.2f} (ok={gtc_ok})"
        )
        return {"status": "SWEPT", "side": side_u, "fill_cost": fill_cost, "new_gtc_limit": new_gtc_lmt, "gtc_ok": gtc_ok}

    if pos_after["derived_mode"] == MODE_FULL_IC:
        orig_gtc = max(0.05, round(float(state.entry_credit) - float(config.tp_target_profit), 2))
        gtc_ok = place_gtc_take_profit(ib, config, state, con_ids, MODE_FULL_IC, orig_gtc, qty, log)
        if state_file is not None:
            save_state(state_file, config, state)
        log(f"SWEEP_RESTORED_4LEG_GTC: target=${orig_gtc:.2f} (ok={gtc_ok})")
        return {"status": "SWEEP_TIMEOUT_RESTORED", "side": side_u, "gtc_ok": gtc_ok}

    log(f"SWEEP_UNEXPECTED_POS ({side_u}): mode={pos_after['derived_mode']}")
    return {"status": "UNEXPECTED_POSITION", "mode": pos_after["derived_mode"]}


def _sync_active_gtc_info(ib: IB, config: IronCondorConfig, state: ICGuardState) -> None:
    open_soxx = _fetch_soxx_open_trades(ib, config)
    for tr in open_soxx:
        if tr.contract.secType == "BAG" and tr.order.action == "BUY" and tr.order.tif == "GTC":
            state.active_gtc_order_id = int(tr.order.orderId)
            state.active_gtc_perm_id = int(tr.order.permId)
            state.active_gtc_limit = float(tr.order.lmtPrice)
            return


def _connect_and_subscribe(
    host: str,
    port: int,
    client_id: int,
    readonly: bool,
    config: IronCondorConfig,
    log: Callable[[str], None],
) -> tuple[IB, Any, dict[str, Any], dict[str, Any]]:
    ib = connect_tws(host=host, port=port, client_id=client_id, timeout=10.0, readonly=readonly)

    def _on_error(reqId: int, errorCode: int, errorString: str, contract: Any) -> None:
        if errorCode in BENIGN_TWS_CODES:
            return
        c_desc = f" ({getattr(contract, 'symbol', '')} {getattr(contract, 'secType', '')})" if contract else ""
        log(f"TWS_EVENT reqId={reqId} code={errorCode}{c_desc}: {errorString}")

    ib.errorEvent += _on_error
    ib.reqMarketDataType(1)

    stk = Stock(config.symbol, "SMART", "USD")
    lp = Option(config.symbol, config.expiry, config.long_put_strike, "P", "SMART", currency="USD", multiplier="100")
    sp = Option(config.symbol, config.expiry, config.short_put_strike, "P", "SMART", currency="USD", multiplier="100")
    sc = Option(config.symbol, config.expiry, config.short_call_strike, "C", "SMART", currency="USD", multiplier="100")
    lc = Option(config.symbol, config.expiry, config.long_call_strike, "C", "SMART", currency="USD", multiplier="100")

    ib.qualifyContracts(stk, lp, sp, sc, lc)
    if not (stk.conId and lp.conId and sp.conId and sc.conId and lc.conId):
        ib.disconnect()
        raise RuntimeError("Failed to qualify SOXX stock or option contracts.")

    contracts = {"stk": stk, "lp": lp, "sp": sp, "sc": sc, "lc": lc}
    tickers = {
        "stk": ib.reqMktData(stk, "", False, False),
        "lp": ib.reqMktData(lp, "106", False, False),
        "sp": ib.reqMktData(sp, "106", False, False),
        "sc": ib.reqMktData(sc, "106", False, False),
        "lc": ib.reqMktData(lc, "106", False, False),
    }

    for _ in range(7):
        ib.sleep(0.5)
        ready = sum(
            1
            for k in ("lp", "sp", "sc", "lc")
            if _extract_leg_quote(tickers[k]) is not None
        )
        if ready == 4 and _is_valid_pos(tickers["stk"].marketPrice()):
            break

    return ib, stk, contracts, tickers


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live TWS Exit Guardian for SOXX 2026-12-18 Iron Condor.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--live", action="store_true", help="Enable live order modifications/exits.")
    mode_grp.add_argument("--dry-run", action="store_true", help="Monitor only; never submit/cancel orders (default).")
    parser.add_argument("--once", action="store_true", help="Run a single snapshot check and exit.")
    parser.add_argument("--reset-state", action="store_true", help="Ignore existing saved state file.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=89, help="API client ID (default 89 matches live GTC order).")
    parser.add_argument("--account", default="U12786852")
    parser.add_argument("--entry-credit", type=float, default=1.42)
    parser.add_argument("--spot-low", type=float, default=110.50)
    parser.add_argument("--spot-high", type=float, default=154.50)
    parser.add_argument("--model-stop-loss", type=float, default=0.88)
    parser.add_argument("--time-stop", default="2026-12-08 15:00", help="ET YYYY-MM-DD HH:MM hard exit before FOMC.")
    parser.add_argument("--no-profit-lock", action="store_true", help="Disable profit-lock trailing exit.")
    parser.add_argument("--no-sweep", action="store_true", help="Disable single-side sweep & defuse.")
    parser.add_argument(
        "--wait-for-tws",
        action="store_true",
        help="Wait in quiet exponential-backoff standby if TWS is offline at startup.",
    )
    parser.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    parser.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    return parser.parse_args(list(argv) if argv is not None else None)


def _sleep_interruptible(seconds: float, is_stopped: Callable[[], bool]) -> None:
    """Sleep in short slices using stdlib time.sleep so disconnected waits never invoke ib.sleep."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while not is_stopped():
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return
        time.sleep(min(0.5, rem))


def run_guard_loop(
    args: argparse.Namespace,
    config: IronCondorConfig,
    state: ICGuardState,
    state_file: Path,
    log: Callable[[str], None],
    is_stopped: Callable[[], bool],
) -> int:
    """Run main monitoring/reconnect loop until exit condition or stop signal."""
    live_mode = bool(args.live)
    wait_for_tws = bool(getattr(args, "wait_for_tws", False))

    ib: IB | None = None
    contracts: dict[str, Any] = {}
    tickers: dict[str, Any] = {}
    con_ids: dict[str, int] = {}
    has_connected_once = False
    retry_delay = 0.0
    last_wait_log_ts = 0.0

    sm = IronCondorStateMachine(config, state)
    last_hb_ts = 0.0
    last_pos_check_ts = time.monotonic()
    rth_notice_logged = False

    try:
        while not is_stopped():
            if ib is None or not ib.isConnected():
                if retry_delay > 0.0:
                    _sleep_interruptible(retry_delay, is_stopped)
                    if is_stopped():
                        break
                try:
                    ib, _stk, contracts, tickers = _connect_and_subscribe(
                        args.host, args.port, args.client_id, not live_mode, config, log
                    )
                    accounts = ib.managedAccounts()
                    if config.account not in accounts:
                        log(f"ABORT: Target account {config.account} not found in managedAccounts={accounts}")
                        return 1

                    con_ids = {k: int(contracts[k].conId) for k in ("lp", "sp", "sc", "lc")}
                    pos_info = inspect_ic_positions(ib, config)
                    _sync_active_gtc_info(ib, config, state)

                    if has_connected_once:
                        if not pos_info["any_open"]:
                            log("GTC_OR_MANUAL_CLOSE: All SOXX legs are now flat in TWS after reconnect. Exiting guardian cleanly.")
                            state.closed = True
                            state.mode = MODE_CLOSED
                            state.exit_reason = state.exit_reason or "GTC_OR_MANUAL_CLOSE"
                            state.last_heartbeat = datetime.now(UTC).isoformat()
                            save_state(state_file, config, state)
                            return 0
                        if pos_info["derived_mode"] in (MODE_FULL_IC, MODE_PUT_ONLY, MODE_CALL_ONLY) and pos_info["derived_mode"] != state.mode:
                            log(f"MODE_SYNC: TWS position mode changed {state.mode} -> {pos_info['derived_mode']}")
                            state.mode = pos_info["derived_mode"]
                        log(
                            f"RECONNECT_OK: Re-subscribed to SOXX spot and 4 option legs "
                            f"(mode={state.mode}, GTC={state.active_gtc_order_id})."
                        )
                    else:
                        if pos_info["derived_mode"] in (MODE_FULL_IC, MODE_PUT_ONLY, MODE_CALL_ONLY):
                            state.mode = pos_info["derived_mode"]
                        mode_label = "LIVE_ARMED" if live_mode else "DRY_RUN"
                        log(
                            f"IC_GUARD_START [{mode_label}] acct={config.account} clientId={args.client_id} "
                            f"| {config.symbol} {config.expiry} {config.long_put_strike:g}/{config.short_put_strike:g}P-"
                            f"{config.short_call_strike:g}/{config.long_call_strike:g}C "
                            f"| pos_mode={pos_info['derived_mode']} eff_credit=${state.effective_credit:.2f} "
                            f"| GTC(id={state.active_gtc_order_id}, lmt={state.active_gtc_limit}) "
                            f"| SpotStop=[${config.spot_stop_low:.2f}, ${config.spot_stop_high:.2f}] "
                            f"ModelStop=+${config.model_stop_loss:.2f} TimeStop='{config.time_stop_dt_et} ET' "
                            f"ProfitLock={config.enable_profit_lock} Sweep={config.enable_single_side_sweep}"
                        )
                        if not pos_info["any_open"]:
                            log("ABORT_NO_POSITION: No active SOXX 2026-12-18 Iron Condor positions found in TWS.")
                            return 1
                        save_state(state_file, config, state)
                        has_connected_once = True

                    retry_delay = 0.0
                    last_wait_log_ts = 0.0
                    last_pos_check_ts = time.monotonic()
                    rth_notice_logged = False
                except (ConnectionError, OSError, TimeoutError, asyncio.CancelledError, RuntimeError) as exc:
                    if ib is not None:
                        try:
                            ib.disconnect()
                        except Exception:
                            pass
                        ib = None
                    if not has_connected_once and not wait_for_tws:
                        raise
                    now_m = time.monotonic()
                    if last_wait_log_ts == 0.0 or (now_m - last_wait_log_ts) >= 600.0:
                        prefix = "RECONNECT_FAIL" if has_connected_once else "WAITING_FOR_TWS"
                        log(f"{prefix}: TWS unavailable ({exc}); retrying quietly up to 30s backoff.")
                        last_wait_log_ts = now_m
                    retry_delay = 2.0 if retry_delay <= 0.0 else min(30.0, retry_delay * 2.0)
                    continue

            try:
                now_utc = datetime.now(UTC)
                now_et = now_utc.astimezone(ET)
                now_mono = time.monotonic()

                if not args.once and (now_mono - last_pos_check_ts) >= 15.0:
                    last_pos_check_ts = now_mono
                    chk = inspect_ic_positions(ib, config)
                    if not chk["any_open"]:
                        log("GTC_OR_MANUAL_CLOSE: All SOXX legs are now flat in TWS. Exiting guardian cleanly.")
                        state.closed = True
                        state.mode = MODE_CLOSED
                        state.exit_reason = state.exit_reason or "GTC_OR_MANUAL_CLOSE"
                        state.last_heartbeat = now_utc.isoformat()
                        save_state(state_file, config, state)
                        return 0
                    if chk["derived_mode"] in (MODE_FULL_IC, MODE_PUT_ONLY, MODE_CALL_ONLY) and chk["derived_mode"] != state.mode:
                        log(f"MODE_SYNC: TWS position mode changed {state.mode} -> {chk['derived_mode']}")
                        state.mode = chk["derived_mode"]

                if not is_us_rth(now_et) and not args.once:
                    if not rth_notice_logged:
                        log("OUTSIDE_RTH: Pausing trigger evaluation until US RTH (09:30-16:00 ET).")
                        rth_notice_logged = True
                    ib.sleep(5.0)
                    continue
                rth_notice_logged = False

                raw_mp = tickers["stk"].marketPrice()
                spot = float(raw_mp) if _is_valid_pos(raw_mp) else None
                q_lp = _extract_leg_quote(tickers["lp"])
                q_sp = _extract_leg_quote(tickers["sp"])
                q_sc = _extract_leg_quote(tickers["sc"])
                q_lc = _extract_leg_quote(tickers["lc"])

                dec = sm.on_tick(spot, q_lp, q_sp, q_sc, q_lc, now_et=now_et)
                state.last_heartbeat = now_utc.isoformat()
                qe = dec.quote_eval

                for ev in dec.events:
                    if not ev.startswith("BAD_QUOTE") or args.once:
                        log(f"EVENT: {ev} | Mode={state.mode} ProfitLockArmed={state.profit_lock_armed}")

                if dec.events or args.once or (now_mono - last_hb_ts) >= 30.0:
                    last_hb_ts = now_mono
                    spot_s = f"{spot:.2f}" if spot is not None else "N/A"
                    if qe is not None and qe.opt_ok:
                        pnl_est = (state.effective_credit - qe.active_model) * 100.0
                        opt_s = (
                            f"Put(M={qe.put_mid:.2f}/Mod={qe.put_model:.2f}) "
                            f"Call(M={qe.call_mid:.2f}/Mod={qe.call_model:.2f}) "
                            f"IC(M={qe.active_mid:.2f}/Mod={qe.active_model:.2f},spr={qe.active_spread:.2f}) "
                            f"| EstPnL=${pnl_est:+.2f}"
                        )
                    else:
                        opt_s = f"OptStatus={qe.reason if qe else 'N/A'}"
                    mod_stop = state.effective_credit + config.model_stop_loss
                    state.last_snapshot = {
                        "spot": spot,
                        "mode": state.mode,
                        "active_mid": qe.active_mid if qe else None,
                        "active_model": qe.active_model if qe else None,
                        "put_model": qe.put_model if qe else None,
                        "call_model": qe.call_model if qe else None,
                    }
                    log(
                        f"HEARTBEAT [{dec.status}] Mode={state.mode} SOXX={spot_s} | {opt_s} "
                        f"| Stop=[${config.spot_stop_low:.2f}-${config.spot_stop_high:.2f} | Mod>=${mod_stop:.2f}] "
                        f"LockArmed={state.profit_lock_armed} GTC=${state.active_gtc_limit or 0.0:.2f}"
                    )
                    save_state(state_file, config, state)

                if dec.action == "EXIT_ALL":
                    log(f"TRIGGER_FIRED: {dec.reason} (stressed={dec.stressed_side})")
                    res = execute_full_exit(
                        ib,
                        config,
                        state,
                        con_ids,
                        tickers,
                        stressed_side=dec.stressed_side,
                        dry_run=not live_mode,
                        log=log,
                        state_file=state_file,
                    )
                    if not live_mode or res.get("status") in ("CLOSED", "ALREADY_FLAT"):
                        return 0
                elif dec.action in ("SWEEP_CALL", "SWEEP_PUT"):
                    sw_side = "CALL" if dec.action == "SWEEP_CALL" else "PUT"
                    log(f"SWEEP_TRIGGERED: {sw_side} side")
                    execute_single_side_sweep(
                        ib,
                        config,
                        state,
                        sm,
                        con_ids,
                        tickers,
                        sw_side,
                        dry_run=not live_mode,
                        log=log,
                        state_file=state_file,
                    )
                    if not live_mode and args.once:
                        return 0

                if args.once:
                    return 0

                ib.sleep(1.0)
            except (ConnectionError, OSError, TimeoutError, asyncio.CancelledError) as exc:
                log(f"TWS_DISCONNECTED: {exc}; saving state and entering auto-reconnect standby.")
                save_state(state_file, config, state)
                if ib is not None:
                    try:
                        ib.disconnect()
                    except Exception:
                        pass
                ib = None
                retry_delay = 2.0
                last_wait_log_ts = 0.0
                rth_notice_logged = False
                continue

        log("GUARD_STOPPED: Termination signal received; saving state and disconnecting.")
        save_state(state_file, config, state)
        return 0
    finally:
        if ib is not None and ib.isConnected():
            try:
                ib.disconnect()
                log("DISCONNECTED: TWS client disconnected cleanly.")
            except Exception:
                pass


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    log_file = Path(args.log_file)
    state_file = Path(args.state_file)
    log = _make_logger(log_file)

    config = IronCondorConfig(
        account=args.account,
        entry_credit=args.entry_credit,
        spot_stop_low=args.spot_low,
        spot_stop_high=args.spot_high,
        model_stop_loss=args.model_stop_loss,
        time_stop_dt_et=args.time_stop or None,
        enable_profit_lock=not args.no_profit_lock,
        enable_single_side_sweep=not args.no_sweep,
    )
    state = load_state(state_file, config, reset=args.reset_state)

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    return run_guard_loop(args, config, state, state_file, log, lambda: stop_requested)


if __name__ == "__main__":
    sys.exit(main())

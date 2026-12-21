"""Unit tests for iron_condor_exit_guard.py state machine, safety gates, and execution."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import iron_condor_exit_guard as ic_mod
from iron_condor_exit_guard import (
    ET,
    ICGuardState,
    IronCondorConfig,
    IronCondorStateMachine,
    LegQuote,
    MODE_CALL_ONLY,
    MODE_CLOSED,
    MODE_FULL_IC,
    MODE_PUT_ONLY,
    build_close_bag,
    execute_full_exit,
    execute_single_side_sweep,
    load_state,
    make_clean_buy_order,
    place_gtc_take_profit,
    save_state,
)


def _mk_ic_quotes(
    put_val: float,
    call_val: float,
    put_mod: float | None = None,
    call_mod: float | None = None,
    leg_sprd: float = 0.20,
) -> tuple[LegQuote, LegQuote, LegQuote, LegQuote]:
    """Create valid 4-leg quotes yielding exact spread mid/model values."""
    pm = put_val if put_mod is None else put_mod
    cm = call_val if call_mod is None else call_mod
    h = leg_sprd / 2.0
    lp_mid = 1.00
    sp_mid = lp_mid + put_val
    lc_mid = 0.80
    sc_mid = lc_mid + call_val
    lp = LegQuote(round(lp_mid - h, 4), round(lp_mid + h, 4), 1.00)
    sp = LegQuote(round(sp_mid - h, 4), round(sp_mid + h, 4), round(1.00 + pm, 4))
    sc = LegQuote(round(sc_mid - h, 4), round(sc_mid + h, 4), round(0.80 + cm, 4))
    lc = LegQuote(round(lc_mid - h, 4), round(lc_mid + h, 4), 0.80)
    return lp, sp, sc, lc


def _mk_pos(symbol: str, expiry: str, strike: float, right: str, qty: float, con_id: int, avg_cost: float = 100.0):
    return SimpleNamespace(
        account="U12786852",
        contract=SimpleNamespace(
            symbol=symbol,
            secType="OPT",
            lastTradeDateOrContractMonth=expiry,
            strike=strike,
            right=right,
            conId=con_id,
            localSymbol=f"{symbol} {expiry}{right}{strike:g}",
        ),
        position=qty,
        avgCost=avg_cost,
    )


def _mk_ticker(bid: float, ask: float, opt_price: float):
    return SimpleNamespace(
        bid=bid,
        ask=ask,
        modelGreeks=SimpleNamespace(optPrice=opt_price),
    )


class FakeIB:
    """Mock IB client supporting positions, open orders, whatIfOrder, and scripted fills."""

    def __init__(
        self,
        positions: list | None = None,
        open_trades: list | None = None,
        whatif_margin: float = -3369.0,
        fail_cancel: bool = False,
        fill_schedule: list[tuple[str, float]] | None = None,
    ) -> None:
        self._positions = list(positions or [])
        self._open_trades = list(open_trades or [])
        self.whatif_margin = whatif_margin
        self.fail_cancel = fail_cancel
        self.fill_schedule = list(fill_schedule or [])
        self.placed_orders: list[tuple[Any, Any]] = []
        self.cancelled_orders: list[Any] = []
        self._next_oid = 100

    def positions(self) -> list:
        return list(self._positions)

    def reqAllOpenOrders(self) -> list:
        return list(self._open_trades)

    def openTrades(self) -> list:
        return list(self._open_trades)

    def cancelOrder(self, order) -> None:
        self.cancelled_orders.append(order)
        if not self.fail_cancel:
            self._open_trades = [t for t in self._open_trades if t.order.orderId != order.orderId]

    def whatIfOrder(self, contract, order):
        return SimpleNamespace(
            status="PreSubmitted",
            initMarginChange=str(self.whatif_margin),
            warningText="",
        )

    def placeOrder(self, contract, order):
        if not getattr(order, "orderId", 0):
            self._next_oid += 1
            order.orderId = self._next_oid
        if not getattr(order, "permId", 0):
            order.permId = 900000 + order.orderId
        self.placed_orders.append((contract, order))

        status = "Submitted"
        avg_fill = 0.0
        fills = []
        if self.fill_schedule:
            status, avg_fill = self.fill_schedule.pop(0)
        else:
            status = "Filled"
            avg_fill = float(order.lmtPrice)

        if status == "Filled":
            # Flatten matching legs in mocked positions
            leg_actions = {leg.conId: leg.action for leg in (getattr(contract, "comboLegs", None) or [])}
            new_pos = []
            for p in self._positions:
                act = leg_actions.get(p.contract.conId)
                if act == "BUY":
                    p.position += float(order.totalQuantity)
                elif act == "SELL":
                    p.position -= float(order.totalQuantity)
                if abs(p.position) > 1e-6:
                    new_pos.append(p)
            self._positions = new_pos
            for leg in (getattr(contract, "comboLegs", None) or []):
                fills.append(
                    SimpleNamespace(
                        contract=SimpleNamespace(
                            symbol="SOXX",
                            secType="OPT",
                            localSymbol=f"LEG_{leg.conId}",
                            strike=0.0,
                            right="?",
                        ),
                        execution=SimpleNamespace(
                            side="BOT" if leg.action == "BUY" else "SLD",
                            shares=float(order.totalQuantity),
                            price=avg_fill,
                            execId=f"exec_{leg.conId}",
                        ),
                        commissionReport=SimpleNamespace(commission=0.25),
                    )
                )

        trade = SimpleNamespace(
            contract=contract,
            order=order,
            orderStatus=SimpleNamespace(status=status, avgFillPrice=avg_fill, filled=1.0 if status == "Filled" else 0.0, remaining=0.0 if status == "Filled" else 1.0),
            fills=fills,
        )
        if status in ("Submitted", "PreSubmitted"):
            self._open_trades.append(trade)
        return trade

    def sleep(self, _secs: float) -> None:
        pass


def _feed_ticks(
    sm: IronCondorStateMachine,
    spot: float | None,
    quotes: tuple[LegQuote | None, LegQuote | None, LegQuote | None, LegQuote | None],
    start_dt: datetime,
    total_secs: int,
    step_secs: int = 15,
):
    lp, sp, sc, lc = quotes
    last_d = None
    sec = 0
    while sec <= total_secs:
        last_d = sm.on_tick(spot, lp, sp, sc, lc, start_dt + timedelta(seconds=sec))
        if sec == total_secs:
            break
        sec = min(total_secs, sec + step_secs)
    return last_d


class TestIronCondorStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = IronCondorConfig()
        self.t0 = datetime(2026, 11, 25, 10, 0, 0, tzinfo=ET)

    def test_quote_validation_and_dust_tolerance(self) -> None:
        # Dust leg bid=0.0, ask=0.10 is allowed
        q_dust = LegQuote(0.0, 0.10, 0.03)
        self.assertTrue(q_dust.is_valid(1.20))
        # Non-dust zero bid (ask=0.25) is rejected
        self.assertFalse(LegQuote(0.0, 0.25, 0.05).is_valid(1.20))
        # Wide single-leg spread (> 1.20) is rejected
        self.assertFalse(LegQuote(2.00, 3.50, 2.50).is_valid(1.20))
        # Wide 4-leg combined spread (> 2.80) is rejected
        lp, sp, sc, lc = _mk_ic_quotes(0.80, 0.50, leg_sprd=0.80)  # total spread = 3.20
        sm = IronCondorStateMachine(self.cfg)
        d = sm.on_tick(130.0, lp, sp, sc, lc, self.t0)
        self.assertEqual(d.status, "BAD_QUOTE")

    def test_factor1_spot_normal_stop_3min_and_hysteresis(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        lp, sp, sc, lc = _mk_ic_quotes(1.20, 0.10)

        # Enter <= 110.50 for 120s
        d0 = sm.on_tick(110.40, lp, sp, sc, lc, self.t0)
        d1 = sm.on_tick(110.45, lp, sp, sc, lc, self.t0 + timedelta(seconds=120))
        self.assertEqual(d1.action, "HOLD")

        # Flicker into hysteresis deadband (110.80, between 110.50 and 111.00): freezes, does not reset
        d2 = sm.on_tick(110.80, lp, sp, sc, lc, self.t0 + timedelta(seconds=140))
        self.assertEqual(d2.action, "HOLD")
        self.assertIsNotNone(sm.state.spot_normal_since)

        # Return <= 110.50 for remaining 60s -> triggers at t=200s (120s + 60s = 180s active)
        d3 = sm.on_tick(110.40, lp, sp, sc, lc, self.t0 + timedelta(seconds=199))
        self.assertEqual(d3.action, "HOLD")
        d4 = sm.on_tick(110.40, lp, sp, sc, lc, self.t0 + timedelta(seconds=200))
        self.assertEqual(d4.action, "EXIT_ALL")
        self.assertEqual(d4.reason, "SPOT_STOP_LOW")
        self.assertEqual(d4.stressed_side, "PUT")

        # Verify full reset above 111.00
        sm2 = IronCondorStateMachine(self.cfg)
        sm2.on_tick(110.40, lp, sp, sc, lc, self.t0)
        sm2.on_tick(111.05, lp, sp, sc, lc, self.t0 + timedelta(seconds=30))
        self.assertIsNone(sm2.state.spot_normal_since)

    def test_factor1_works_even_with_bad_option_quotes(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        bad_q = LegQuote(math.nan, 3.0, 2.0)
        d0 = sm.on_tick(108.40, bad_q, bad_q, bad_q, bad_q, self.t0)
        self.assertEqual(d0.status, "BAD_QUOTE")
        d1 = sm.on_tick(108.40, bad_q, bad_q, bad_q, bad_q, self.t0 + timedelta(seconds=15))
        self.assertEqual(d1.action, "EXIT_ALL")
        self.assertEqual(d1.reason, "SPOT_EMERGENCY_LOW")
        self.assertEqual(d1.stressed_side, "PUT")

    def test_opening_cooldown_blocks_factor2_and_normal_allows_emergency_spot_after_0933(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        # Wide/expensive option quotes + spot 108.00 at 09:31 -> suppressed before 09:33
        lp, sp, sc, lc = _mk_ic_quotes(2.60, 0.10)
        t931 = datetime(2026, 11, 25, 9, 31, 0, tzinfo=ET)
        sm.on_tick(108.00, lp, sp, sc, lc, t931)
        d_pre = sm.on_tick(108.00, lp, sp, sc, lc, t931 + timedelta(seconds=20))
        self.assertEqual(d_pre.action, "HOLD")
        self.assertEqual(d_pre.status, "COOLDOWN")

        # At 09:35, spot=110.00 (normal stop) and model=2.70 (Factor 2) are still paused until 09:40
        t935 = datetime(2026, 11, 25, 9, 35, 0, tzinfo=ET)
        sm.on_tick(110.00, lp, sp, sc, lc, t935)
        d_norm_cd = sm.on_tick(110.00, lp, sp, sc, lc, t935 + timedelta(seconds=200))
        self.assertEqual(d_norm_cd.action, "HOLD")

        # At 09:38:30, spot=108.40 (emergency) sustained 15s -> triggers SPOT_EMERGENCY_LOW!
        t938 = datetime(2026, 11, 25, 9, 38, 30, tzinfo=ET)
        sm.on_tick(108.40, lp, sp, sc, lc, t938)
        d_em = sm.on_tick(108.40, lp, sp, sc, lc, t938 + timedelta(seconds=15))
        self.assertEqual(d_em.action, "EXIT_ALL")
        self.assertEqual(d_em.reason, "SPOT_EMERGENCY_LOW")

    def test_factor2_model_stop_with_mid_confirmation_and_bad_gap(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        # Spot is safely inside boundaries (118.0), but IV spikes so model=2.35 and mid=2.25
        lp, sp, sc, lc = _mk_ic_quotes(2.05, 0.20, put_mod=2.15, call_mod=0.20)
        sm.on_tick(118.0, lp, sp, sc, lc, self.t0)

        # Brief 10s bad-quote gap (<= 20s) preserves timer, then valid quotes resume at t=15s
        bad_q = LegQuote(0.5, 3.0, 2.0)
        sm.on_tick(118.0, bad_q, sp, sc, lc, self.t0 + timedelta(seconds=10))
        self.assertIsNotNone(sm.state.model_normal_since)
        sm.on_tick(118.0, lp, sp, sc, lc, self.t0 + timedelta(seconds=15))

        # Continue valid breached quotes in regular <=20s steps up to 180s
        for sec in range(30, 180, 15):
            d_mid = sm.on_tick(118.0, lp, sp, sc, lc, self.t0 + timedelta(seconds=sec))
            self.assertEqual(d_mid.action, "HOLD")
        d_almost = sm.on_tick(118.0, lp, sp, sc, lc, self.t0 + timedelta(seconds=179))
        self.assertEqual(d_almost.action, "HOLD")
        d_fire = sm.on_tick(118.0, lp, sp, sc, lc, self.t0 + timedelta(seconds=180))
        self.assertEqual(d_fire.action, "EXIT_ALL")
        self.assertEqual(d_fire.reason, "MODEL_STOP_LOSS")
        self.assertEqual(d_fire.stressed_side, "PUT")

        # Gap > 20s resets Factor 2 timer
        sm2 = IronCondorStateMachine(self.cfg)
        sm2.on_tick(118.0, lp, sp, sc, lc, self.t0)
        sm2.on_tick(118.0, bad_q, sp, sc, lc, self.t0 + timedelta(seconds=25))
        self.assertIsNone(sm2.state.model_normal_since)

    def test_overnight_gap_resets_streaks_but_preserves_profit_lock_and_mode(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        sm.state.mode = MODE_PUT_ONLY
        sm.state.sweep_cost = 0.08
        sm.state.profit_lock_armed = True
        lp, sp, sc, lc = _mk_ic_quotes(2.30, 0.0, put_mod=2.30, call_mod=0.0)

        day1 = datetime(2026, 12, 1, 15, 59, 0, tzinfo=ET)
        sm.on_tick(110.40, lp, sp, sc, lc, day1)
        self.assertIsNotNone(sm.state.spot_normal_since)

        # Next morning 09:40 ET: streak resets, mode & profit_lock_armed stay preserved
        day2 = datetime(2026, 12, 2, 9, 40, 0, tzinfo=ET)
        d = sm.on_tick(110.40, lp, sp, sc, lc, day2)
        self.assertEqual(d.action, "HOLD")
        self.assertEqual(sm.state.mode, MODE_PUT_ONLY)
        self.assertTrue(sm.state.profit_lock_armed)
        self.assertEqual(sm.state.spot_normal_since, day2.timestamp())

    def test_pre_fomc_time_stop_and_p1_priority(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        lp, sp, sc, lc = _mk_ic_quotes(0.45, 0.35)
        before = datetime(2026, 12, 8, 14, 59, 59, tzinfo=ET)
        self.assertEqual(sm.on_tick(130.0, lp, sp, sc, lc, before).action, "HOLD")

        # At 15:00 ET even with bad option quotes -> triggers PRE_FOMC_TIME_STOP
        at_stop = datetime(2026, 12, 8, 15, 0, 0, tzinfo=ET)
        bad_q = LegQuote(math.nan, 1.0, 0.5)
        d_ts = sm.on_tick(130.0, bad_q, bad_q, bad_q, bad_q, at_stop)
        self.assertEqual(d_ts.action, "EXIT_ALL")
        self.assertEqual(d_ts.reason, "PRE_FOMC_TIME_STOP")

        # P1 Hard Stop takes priority over P2 Time Stop if both ready
        sm2 = IronCondorStateMachine(self.cfg)
        sm2.on_tick(108.0, bad_q, bad_q, bad_q, bad_q, at_stop - timedelta(seconds=20))
        d_p1 = sm2.on_tick(108.0, bad_q, bad_q, bad_q, bad_q, at_stop)
        self.assertEqual(d_p1.action, "EXIT_ALL")
        self.assertEqual(d_p1.reason, "SPOT_EMERGENCY_LOW")

    def test_profit_lock_arm_and_exit_and_post_sweep_reanchor(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        # Arm at model <= 0.75 (0.45 + 0.30 = 0.75) for 120s
        lp, sp, sc, lc = _mk_ic_quotes(0.45, 0.30)
        _feed_ticks(sm, 131.0, (lp, sp, sc, lc), self.t0, 120, step_secs=15)
        self.assertTrue(sm.state.profit_lock_armed)

        # Rebound to model=0.96, mid=0.96 (>= 0.95) for 30s -> PROFIT_LOCK_EXIT
        lp2, sp2, sc2, lc2 = _mk_ic_quotes(0.56, 0.40)
        t1 = self.t0 + timedelta(seconds=135)
        d_exit = _feed_ticks(sm, 133.0, (lp2, sp2, sc2, lc2), t1, 30, step_secs=15)
        self.assertEqual(d_exit.action, "EXIT_ALL")
        self.assertEqual(d_exit.reason, "PROFIT_LOCK_EXIT")

        # Re-anchored after Call Sweep at $0.08: effective_credit = 1.34 -> floor = 0.87, stop = 2.22
        sm_sw = IronCondorStateMachine(self.cfg)
        sm_sw.record_sweep_filled("CALL", 0.08, (201, 900201, 0.52))
        self.assertAlmostEqual(sm_sw.state.effective_credit, 1.34)
        # Put model = 2.22 -> triggers MODEL_STOP_LOSS after 180s
        lp3, sp3, _, _ = _mk_ic_quotes(2.22, 0.0)
        d_sw_stop = _feed_ticks(sm_sw, 116.0, (lp3, sp3, None, None), self.t0, 180, step_secs=15)
        self.assertEqual(d_sw_stop.action, "EXIT_ALL")
        self.assertEqual(d_sw_stop.reason, "MODEL_STOP_LOSS")
        # Upside call spot >= 156.50 does NOT trigger Put-only mode!
        sm_sw2 = IronCondorStateMachine(self.cfg)
        sm_sw2.record_sweep_filled("CALL", 0.08)
        lp4, sp4, _, _ = _mk_ic_quotes(0.10, 0.0)
        d_up = _feed_ticks(sm_sw2, 160.0, (lp4, sp4, None, None), self.t0, 30, step_secs=15)
        self.assertEqual(d_up.action, "HOLD")

    def test_single_side_sweep_call_and_put_and_alert_suppression(self) -> None:
        sm = IronCondorStateMachine(self.cfg)
        # Call drops to 0.07 while Put is 1.15, spot=119.0 (>= 114.0)
        lp, sp, sc, lc = _mk_ic_quotes(1.15, 0.07)
        d_sw = _feed_ticks(sm, 119.0, (lp, sp, sc, lc), self.t0, 120, step_secs=15)
        self.assertEqual(d_sw.action, "SWEEP_CALL")

        # Suppressed when inside Alert Zone (spot = 112.80 <= 113.00)
        sm2 = IronCondorStateMachine(self.cfg)
        d_sup = _feed_ticks(sm2, 112.80, (lp, sp, sc, lc), self.t0, 130, step_secs=15)
        self.assertEqual(d_sup.action, "HOLD")
        self.assertTrue(d_sup.alert)

        # Put sweep on strong rally (spot = 148.0 <= 151.0, put <= 0.14)
        sm3 = IronCondorStateMachine(self.cfg)
        lp3, sp3, sc3, lc3 = _mk_ic_quotes(0.14, 1.10)
        d_psw = _feed_ticks(sm3, 148.0, (lp3, sp3, sc3, lc3), self.t0, 120, step_secs=15)
        self.assertEqual(d_psw.action, "SWEEP_PUT")


class TestIronCondorExecutionAndPersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = IronCondorConfig()
        self.con_ids = {"lp": 862024347, "sp": 862024537, "sc": 862022247, "lc": 862022398}
        self.held_positions = [
            _mk_pos("SOXX", "20261218", 105.0, "P", 1.0, 862024347),
            _mk_pos("SOXX", "20261218", 110.0, "P", -1.0, 862024537),
            _mk_pos("SOXX", "20261218", 155.0, "C", -1.0, 862022247),
            _mk_pos("SOXX", "20261218", 160.0, "C", 1.0, 862022398),
        ]
        self.gtc_trade = SimpleNamespace(
            contract=SimpleNamespace(symbol="SOXX", secType="BAG"),
            order=SimpleNamespace(orderId=46, permId=1136289163, action="BUY", totalQuantity=1, lmtPrice=0.60, tif="GTC", account="U12786852"),
            orderStatus=SimpleNamespace(status="Submitted"),
        )
        self.tickers = {
            "lp": _mk_ticker(3.50, 3.70, 3.60),
            "sp": _mk_ticker(5.70, 5.90, 5.80),
            "sc": _mk_ticker(0.15, 0.25, 0.20),
            "lc": _mk_ticker(0.10, 0.16, 0.12),
        }

    def test_clean_bag_and_order_conventions(self) -> None:
        bag = build_close_bag(self.cfg, self.con_ids, MODE_FULL_IC)
        legs = {l.conId: l.action for l in bag.comboLegs}
        self.assertEqual(legs, {862024347: "SELL", 862024537: "BUY", 862022247: "BUY", 862022398: "SELL"})
        o = make_clean_buy_order(self.cfg, qty=1, lmt_price=0.60, tif="GTC")
        self.assertEqual(o.action, "BUY")
        self.assertAlmostEqual(o.lmtPrice, 0.60)
        self.assertTrue(o.overridePercentageConstraints)
        self.assertEqual(o.deltaNeutralOrderType, "")

    def test_execute_full_exit_flat_and_dry_run_place_zero_orders(self) -> None:
        ib_flat = FakeIB(positions=[], open_trades=[])
        st = ICGuardState(exit_reason="SPOT_STOP_LOW")
        res_flat = execute_full_exit(ib_flat, self.cfg, st, self.con_ids, self.tickers, "PUT", dry_run=False, log=lambda _m: None)
        self.assertEqual(res_flat["status"], "ALREADY_FLAT")
        self.assertEqual(len(ib_flat.placed_orders), 0)
        self.assertTrue(st.closed)

        ib_dry = FakeIB(positions=self.held_positions, open_trades=[self.gtc_trade])
        st2 = ICGuardState(exit_reason="SPOT_STOP_LOW")
        res_dry = execute_full_exit(ib_dry, self.cfg, st2, self.con_ids, self.tickers, "PUT", dry_run=True, log=lambda _m: None)
        self.assertEqual(res_dry["status"], "DRY_RUN_TRIGGERED")
        self.assertEqual(len(ib_dry.placed_orders), 0)
        self.assertEqual(len(ib_dry.cancelled_orders), 0)

    def test_execute_full_exit_live_4leg_fallback_to_stressed_2leg_vertical_first(self) -> None:
        # 4-leg BAG stays Submitted (4 steps), then PUT vertical fills immediately, then CALL vertical fills immediately
        cfg = IronCondorConfig(exit_bag_step_wait=1.0, exit_vert_step_wait=1.0)
        schedule = [
            ("Submitted", 0.0),
            ("Submitted", 0.0),
            ("Submitted", 0.0),
            ("Submitted", 0.0),
            ("Filled", 2.25),  # PUT vertical (stressed first)
            ("Filled", 0.08),  # CALL vertical
        ]
        ib = FakeIB(positions=self.held_positions, open_trades=[self.gtc_trade], fill_schedule=schedule)
        st = ICGuardState(exit_reason="SPOT_STOP_LOW")
        res = execute_full_exit(ib, cfg, st, self.con_ids, self.tickers, "PUT", dry_run=False, log=lambda _m: None)

        self.assertEqual(res["status"], "CLOSED")
        self.assertTrue(st.closed)
        self.assertEqual(st.mode, MODE_CLOSED)
        # First cancelled GTC order 46
        self.assertEqual(ib.cancelled_orders[0].orderId, 46)
        # Last two orders must be PUT vertical (105P/110P) then CALL vertical (155C/160C)
        put_bag_cids = {l.conId for l in ib.placed_orders[-2][0].comboLegs}
        call_bag_cids = {l.conId for l in ib.placed_orders[-1][0].comboLegs}
        self.assertEqual(put_bag_cids, {862024347, 862024537})
        self.assertEqual(call_bag_cids, {862022247, 862022398})

    def test_execute_full_exit_aborts_if_gtc_cancel_fails(self) -> None:
        ib = FakeIB(positions=self.held_positions, open_trades=[self.gtc_trade], fail_cancel=True)
        st = ICGuardState(exit_reason="PRE_FOMC_TIME_STOP")
        res = execute_full_exit(ib, self.cfg, st, self.con_ids, self.tickers, "PUT", dry_run=False, log=lambda _m: None)
        self.assertEqual(res["status"], "CANCEL_FAILED")
        self.assertEqual(len(ib.placed_orders), 0)

    def test_single_side_sweep_filled_rehangs_2leg_gtc_and_timeout_restores_4leg_gtc(self) -> None:
        cfg = IronCondorConfig(sweep_order_timeout_secs=1.0)
        # Scenario 1: Call sweep fills at 0.07 -> new PUT GTC placed at 1.42 - 0.07 - 0.82 = 0.53
        tickers_sw = {
            "lp": _mk_ticker(2.10, 2.30, 2.20),
            "sp": _mk_ticker(3.15, 3.35, 3.25),
            "sc": _mk_ticker(0.10, 0.16, 0.12),
            "lc": _mk_ticker(0.05, 0.09, 0.06),
        }
        ib1 = FakeIB(
            positions=[
                _mk_pos("SOXX", "20261218", 105.0, "P", 1.0, 862024347),
                _mk_pos("SOXX", "20261218", 110.0, "P", -1.0, 862024537),
                _mk_pos("SOXX", "20261218", 155.0, "C", -1.0, 862022247),
                _mk_pos("SOXX", "20261218", 160.0, "C", 1.0, 862022398),
            ],
            open_trades=[self.gtc_trade],
            whatif_margin=-3450.0,
            fill_schedule=[("Filled", 0.07), ("Submitted", 0.0)],
        )
        st1 = ICGuardState()
        sm1 = IronCondorStateMachine(cfg, st1)
        res1 = execute_single_side_sweep(ib1, cfg, st1, sm1, self.con_ids, tickers_sw, "CALL", dry_run=False, log=lambda _m: None)
        self.assertEqual(res1["status"], "SWEPT")
        self.assertEqual(st1.mode, MODE_PUT_ONLY)
        self.assertAlmostEqual(res1["new_gtc_limit"], 0.53)
        self.assertAlmostEqual(st1.effective_credit, 1.35)
        self.assertEqual(len(ib1.placed_orders), 2)
        self.assertEqual(ib1.placed_orders[1][1].tif, "GTC")
        self.assertAlmostEqual(ib1.placed_orders[1][1].lmtPrice, 0.53)

        # Scenario 2: Sweep times out -> cancels sweep & restores 4-leg GTC @ $0.60
        ib2 = FakeIB(
            positions=[
                _mk_pos("SOXX", "20261218", 105.0, "P", 1.0, 862024347),
                _mk_pos("SOXX", "20261218", 110.0, "P", -1.0, 862024537),
                _mk_pos("SOXX", "20261218", 155.0, "C", -1.0, 862022247),
                _mk_pos("SOXX", "20261218", 160.0, "C", 1.0, 862022398),
            ],
            open_trades=[self.gtc_trade],
            whatif_margin=-3369.0,
            fill_schedule=[("Submitted", 0.0), ("Submitted", 0.0)],
        )
        st2 = ICGuardState()
        sm2 = IronCondorStateMachine(cfg, st2)
        res2 = execute_single_side_sweep(ib2, cfg, st2, sm2, self.con_ids, tickers_sw, "CALL", dry_run=False, log=lambda _m: None)
        self.assertEqual(res2["status"], "SWEEP_TIMEOUT_RESTORED")
        self.assertEqual(st2.mode, MODE_FULL_IC)
        self.assertEqual(ib2.placed_orders[-1][1].tif, "GTC")
        self.assertAlmostEqual(ib2.placed_orders[-1][1].lmtPrice, 0.60)
        self.assertEqual(len(ib2.placed_orders[-1][0].comboLegs), 4)

    def test_place_gtc_whatif_margin_gate_rejects_wrong_direction(self) -> None:
        ib_bad = FakeIB(whatif_margin=+3000.0)
        st = ICGuardState()
        ok = place_gtc_take_profit(ib_bad, self.cfg, st, self.con_ids, MODE_FULL_IC, 0.60, 1, lambda _m: None)
        self.assertFalse(ok)
        self.assertEqual(len(ib_bad.placed_orders), 0)

    def test_state_persistence_roundtrip_and_signature_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "ic_state.json"
            st = ICGuardState(
                mode=MODE_PUT_ONLY,
                entry_credit=1.42,
                sweep_cost=0.07,
                swept_side="CALL",
                profit_lock_armed=True,
                active_gtc_order_id=99,
                active_gtc_limit=0.53,
            )
            save_state(sf, self.cfg, st)

            loaded = load_state(sf, self.cfg)
            self.assertEqual(loaded.mode, MODE_PUT_ONLY)
            self.assertAlmostEqual(loaded.sweep_cost, 0.07)
            self.assertAlmostEqual(loaded.effective_credit, 1.35)
            self.assertTrue(loaded.profit_lock_armed)
            self.assertEqual(loaded.active_gtc_order_id, 99)

            other_cfg = IronCondorConfig(expiry="20270115")
            fresh = load_state(sf, other_cfg)
            self.assertEqual(fresh.mode, MODE_FULL_IC)
            self.assertAlmostEqual(fresh.sweep_cost, 0.0)
            self.assertFalse(fresh.profit_lock_armed)

    def test_socket_disconnect_during_sleep_triggers_reconnect_and_exits_flat(self) -> None:
        class DisconnectIB(FakeIB):
            def __init__(self, positions, open_trades, sleep_exc=None):
                super().__init__(positions=positions, open_trades=open_trades)
                self.sleep_exc = sleep_exc
                self.disconnected = False

            def managedAccounts(self):
                return ["U12786852"]

            def isConnected(self):
                return not self.disconnected

            def disconnect(self):
                self.disconnected = True

            def sleep(self, _secs: float):
                if self.sleep_exc is not None:
                    raise self.sleep_exc

        ib1 = DisconnectIB(self.held_positions, [self.gtc_trade], sleep_exc=ConnectionError("Socket disconnect"))
        ib2 = DisconnectIB([], [])  # GTC filled while offline

        contracts = {
            "stk": SimpleNamespace(conId=1),
            "lp": SimpleNamespace(conId=862024347),
            "sp": SimpleNamespace(conId=862024537),
            "sc": SimpleNamespace(conId=862022247),
            "lc": SimpleNamespace(conId=862022398),
        }
        tickers = {
            "stk": SimpleNamespace(marketPrice=lambda: 129.0),
            "lp": _mk_ticker(2.10, 2.30, 2.20),
            "sp": _mk_ticker(3.00, 3.20, 3.10),
            "sc": _mk_ticker(1.40, 1.60, 1.50),
            "lc": _mk_ticker(0.90, 1.10, 1.00),
        }
        conn_calls = [0]
        sleep_calls: list[float] = []
        logs: list[str] = []

        def fake_connect(*_a, **_kw):
            conn_calls[0] += 1
            return (ib1 if conn_calls[0] == 1 else ib2), contracts["stk"], contracts, tickers

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "ic_state.json"
            st = ICGuardState()
            args = ic_mod._parse_args(["--live", "--state-file", str(sf), "--log-file", str(Path(td) / "ic.log")])
            with (
                patch.object(ic_mod, "_connect_and_subscribe", side_effect=fake_connect),
                patch.object(ic_mod, "_sleep_interruptible", side_effect=lambda s, _fn: sleep_calls.append(s)),
                patch.object(ic_mod, "is_us_rth", return_value=True),
            ):
                rc = ic_mod.run_guard_loop(args, self.cfg, st, sf, logs.append, lambda: False)

            self.assertEqual(rc, 0)
            self.assertEqual(conn_calls[0], 2)
            self.assertTrue(ib1.disconnected)
            self.assertEqual(sleep_calls, [2.0])
            self.assertTrue(st.closed)
            self.assertEqual(st.exit_reason, "GTC_OR_MANUAL_CLOSE")
            self.assertTrue(any("TWS_DISCONNECTED" in m for m in logs))
            loaded = load_state(sf, self.cfg)
            self.assertTrue(loaded.closed)

    def test_wait_for_tws_retries_initial_connection_refused_and_connects(self) -> None:
        class CleanIB(FakeIB):
            def managedAccounts(self):
                return ["U12786852"]

            def isConnected(self):
                return True

            def disconnect(self):
                pass

        ib_ok = CleanIB(self.held_positions, [self.gtc_trade])
        contracts = {
            "stk": SimpleNamespace(conId=1),
            "lp": SimpleNamespace(conId=862024347),
            "sp": SimpleNamespace(conId=862024537),
            "sc": SimpleNamespace(conId=862022247),
            "lc": SimpleNamespace(conId=862022398),
        }
        tickers = {
            "stk": SimpleNamespace(marketPrice=lambda: 129.0),
            "lp": _mk_ticker(2.10, 2.30, 2.20),
            "sp": _mk_ticker(3.00, 3.20, 3.10),
            "sc": _mk_ticker(1.40, 1.60, 1.50),
            "lc": _mk_ticker(0.90, 1.10, 1.00),
        }
        attempts = [0]
        sleep_calls: list[float] = []

        def fake_connect(*_a, **_kw):
            attempts[0] += 1
            if attempts[0] < 3:
                raise ConnectionRefusedError("WinError 1225")
            return ib_ok, contracts["stk"], contracts, tickers

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "ic_state.json"
            lf = Path(td) / "ic.log"
            with (
                patch.object(ic_mod, "_connect_and_subscribe", side_effect=fake_connect),
                patch.object(ic_mod, "_sleep_interruptible", side_effect=lambda s, _fn: sleep_calls.append(s)),
                patch.object(ic_mod, "is_us_rth", return_value=True),
            ):
                rc = ic_mod.main(["--dry-run", "--once", "--wait-for-tws", "--state-file", str(sf), "--log-file", str(lf)])

            self.assertEqual(rc, 0)
            self.assertEqual(attempts[0], 3)
            self.assertEqual(sleep_calls, [2.0, 4.0])


if __name__ == "__main__":
    unittest.main()

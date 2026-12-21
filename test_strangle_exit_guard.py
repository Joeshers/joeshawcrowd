"""Unit tests for strangle_exit_guard.py state machine, safety checks, and persistence."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from strangle_exit_guard import (
    ET,
    ExitConfig,
    ExitGuardStateMachine,
    GuardState,
    execute_exit_position,
    is_us_rth,
    load_state,
    save_state,
)


def _split_mid_to_legs(combo_mid: float, spread: float = 0.20) -> tuple[float, float, float, float]:
    """Build valid symmetrical put/call bid/ask quotes around combo_mid with given total spread."""
    half_leg = round(combo_mid / 2.0, 4)
    q = round(spread / 4.0, 4)
    return half_leg - q, half_leg + q, half_leg - q, half_leg + q


class FakeIB:
    """Minimal mocked IB client for testing never-short and exit safety guards."""

    def __init__(self, positions: list | None = None, open_trades: list | None = None) -> None:
        self._positions = positions or []
        self._open_trades = open_trades or []
        self.placed_orders: list = []
        self.cancelled_orders: list = []

    def positions(self) -> list:
        return list(self._positions)

    def openTrades(self) -> list:
        return list(self._open_trades)

    def placeOrder(self, contract, order):
        self.placed_orders.append((contract, order))
        return SimpleNamespace(order=order, orderStatus=SimpleNamespace(status="Filled", avgFillPrice=0.0), fills=[])

    def cancelOrder(self, order) -> None:
        self.cancelled_orders.append(order)

    def sleep(self, _secs: float) -> None:
        pass


class TestStrangleExitGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ExitConfig()

    def test_hard_stop_requires_three_consecutive_ticks(self) -> None:
        sm = ExitGuardStateMachine(self.cfg)
        # 2 ticks <= 5.00, then bounce above 5.00 resets streak
        r1 = sm.on_tick(*_split_mid_to_legs(4.95))
        r2 = sm.on_tick(*_split_mid_to_legs(4.95))
        self.assertEqual(r1.status, "OK")
        self.assertEqual(r2.status, "OK")
        self.assertEqual(r2.exit_streak, 2)

        r3 = sm.on_tick(*_split_mid_to_legs(5.10))
        self.assertEqual(r3.status, "OK")
        self.assertEqual(r3.exit_streak, 0)

        # 3 consecutive ticks <= 5.00 triggers HARD_STOP_LOSS
        r4 = sm.on_tick(*_split_mid_to_legs(5.00))
        r5 = sm.on_tick(*_split_mid_to_legs(4.90))
        r6 = sm.on_tick(*_split_mid_to_legs(4.85))
        self.assertEqual(r4.exit_streak, 1)
        self.assertEqual(r5.exit_streak, 2)
        self.assertEqual(r6.status, "EXIT_TRIGGERED")
        self.assertEqual(r6.exit_reason, "HARD_STOP_LOSS")

    def test_tier1_arms_and_locks_floor_at_8(self) -> None:
        sm = ExitGuardStateMachine(self.cfg)
        # Single tick at 9.10 does not arm Tier 1 yet
        r1 = sm.on_tick(*_split_mid_to_legs(9.10))
        self.assertEqual(r1.tier, 0)
        self.assertAlmostEqual(r1.active_stop, 5.00)

        # Second consecutive tick >= 9.00 arms Tier 1 and raises stop to 8.00
        r2 = sm.on_tick(*_split_mid_to_legs(9.05))
        self.assertEqual(r2.tier, 1)
        self.assertAlmostEqual(r2.active_stop, 8.00)

        # Pullback to 8.40 holds safely above 8.00
        r_hold = sm.on_tick(*_split_mid_to_legs(8.40))
        self.assertEqual(r_hold.status, "OK")
        self.assertEqual(r_hold.tier, 1)
        self.assertAlmostEqual(r_hold.active_stop, 8.00)

        # 3 ticks <= 8.00 triggers TIER1_PROFIT_LOCK
        sm.on_tick(*_split_mid_to_legs(8.00))
        sm.on_tick(*_split_mid_to_legs(7.95))
        r_exit = sm.on_tick(*_split_mid_to_legs(7.90))
        self.assertEqual(r_exit.status, "EXIT_TRIGGERED")
        self.assertEqual(r_exit.exit_reason, "TIER1_PROFIT_LOCK")

    def test_tier2_trailing_stop_and_spike_resistance(self) -> None:
        sm = ExitGuardStateMachine(self.cfg)
        # Arm Tier 2 with 2 ticks >= 10.00 -> active_stop = 9.00
        r1 = sm.on_tick(*_split_mid_to_legs(10.00))
        self.assertEqual(r1.tier, 0)
        r2 = sm.on_tick(*_split_mid_to_legs(10.00))
        self.assertEqual(r2.tier, 2)
        self.assertAlmostEqual(r2.peak_price, 10.00)
        self.assertAlmostEqual(r2.active_stop, 9.00)

        # Rise to 12.50 confirmed over 2 ticks -> active_stop = 11.25
        sm.on_tick(*_split_mid_to_legs(12.50))
        r4 = sm.on_tick(*_split_mid_to_legs(12.50))
        self.assertAlmostEqual(r4.peak_price, 12.50)
        self.assertAlmostEqual(r4.active_stop, 11.25)

        # Single-tick bad spike to 15.00 followed by 12.40 must NOT move peak to 15.00 or trigger exit
        r_spike = sm.on_tick(*_split_mid_to_legs(15.00))
        self.assertAlmostEqual(r_spike.peak_price, 12.50)
        self.assertAlmostEqual(r_spike.active_stop, 11.25)

        r_after = sm.on_tick(*_split_mid_to_legs(12.40))
        self.assertEqual(r_after.status, "OK")
        self.assertAlmostEqual(r_after.peak_price, 12.50)
        self.assertAlmostEqual(r_after.active_stop, 11.25)
        self.assertEqual(r_after.exit_streak, 0)

        # Drop <= 11.25 for 3 consecutive ticks -> TIER2_TRAILING_STOP
        sm.on_tick(*_split_mid_to_legs(11.25))
        sm.on_tick(*_split_mid_to_legs(11.20))
        r_exit = sm.on_tick(*_split_mid_to_legs(11.15))
        self.assertEqual(r_exit.status, "EXIT_TRIGGERED")
        self.assertEqual(r_exit.exit_reason, "TIER2_TRAILING_STOP")

    def test_gap_jump_directly_past_tier2(self) -> None:
        sm = ExitGuardStateMachine(self.cfg)
        sm.on_tick(*_split_mid_to_legs(7.50))
        sm.on_tick(*_split_mid_to_legs(10.80))
        r = sm.on_tick(*_split_mid_to_legs(10.80))
        self.assertEqual(r.tier, 2)
        self.assertAlmostEqual(r.peak_price, 10.80)
        self.assertAlmostEqual(r.active_stop, 9.72)

    def test_bad_and_wide_quotes_ignored(self) -> None:
        sm = ExitGuardStateMachine(self.cfg)
        # Prime 2 ticks at 4.90 (exit_streak=2)
        sm.on_tick(*_split_mid_to_legs(4.90))
        sm.on_tick(*_split_mid_to_legs(4.90))
        self.assertEqual(sm.state.exit_streak, 2)

        # Wide spread (> 1.50), negative/zero bid, and NaN are rejected without altering state
        r_wide = sm.on_tick(1.00, 2.00, 1.00, 2.00)  # spread = 2.00
        self.assertEqual(r_wide.status, "BAD_QUOTE")
        self.assertEqual(sm.state.exit_streak, 2)

        r_neg = sm.on_tick(-1.0, 2.0, 2.0, 2.1)
        self.assertEqual(r_neg.status, "BAD_QUOTE")
        self.assertEqual(sm.state.exit_streak, 2)

        r_nan = sm.on_tick(math.nan, 2.0, 2.0, 2.1)
        self.assertEqual(r_nan.status, "BAD_QUOTE")
        self.assertEqual(sm.state.tier, 0)
        self.assertEqual(sm.state.exit_streak, 2)

    def test_state_persistence_roundtrip_and_signature_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "guard_state.json"
            st = GuardState(tier=2, peak_price=12.50, active_stop=11.25, entry_cost=7.0494)
            save_state(sf, self.cfg, st)

            loaded = load_state(sf, self.cfg)
            self.assertEqual(loaded.tier, 2)
            self.assertAlmostEqual(loaded.peak_price, 12.50)
            self.assertAlmostEqual(loaded.active_stop, 11.25)
            self.assertAlmostEqual(loaded.entry_cost, 7.0494)

            # Different expiry/strikes ignores stale state
            other_cfg = ExitConfig(expiry="20261125")
            fresh = load_state(sf, other_cfg)
            self.assertEqual(fresh.tier, 0)
            self.assertIsNone(fresh.peak_price)
            self.assertAlmostEqual(fresh.active_stop, 5.00)

    def test_never_short_guard_when_positions_flat(self) -> None:
        fake_ib = FakeIB(positions=[], open_trades=[])
        st = GuardState(active_stop=5.00, exit_reason="HARD_STOP_LOSS")
        put_c = SimpleNamespace(conId=1, strike=630.0, right="P")
        call_c = SimpleNamespace(conId=2, strike=660.0, right="C")

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "state.json"
            res = execute_exit_position(
                fake_ib,
                self.cfg,
                st,
                put_c,
                call_c,
                dry_run=False,
                log=lambda _m: None,
                state_file=sf,
            )
        self.assertEqual(res["status"], "ALREADY_FLAT")
        self.assertEqual(len(fake_ib.placed_orders), 0)
        self.assertTrue(st.closed)

    def test_is_us_rth_boundaries(self) -> None:
        self.assertFalse(is_us_rth(datetime(2026, 11, 23, 9, 29, 59, tzinfo=ET)))
        self.assertTrue(is_us_rth(datetime(2026, 11, 23, 9, 30, 0, tzinfo=ET)))
        self.assertTrue(is_us_rth(datetime(2026, 11, 23, 15, 59, 59, tzinfo=ET)))
        self.assertFalse(is_us_rth(datetime(2026, 11, 23, 16, 0, 0, tzinfo=ET)))
        self.assertFalse(is_us_rth(datetime(2026, 11, 21, 11, 0, 0, tzinfo=ET)))  # Saturday

    def test_time_stop_triggers_at_1545_et(self) -> None:
        cfg = ExitConfig(time_stop_et="15:45")
        sm = ExitGuardStateMachine(cfg)

        # Before 15:45 ET -> OK
        r_before = sm.on_tick(
            *_split_mid_to_legs(6.50),
            now_et=datetime(2026, 11, 23, 15, 44, 59, tzinfo=ET),
        )
        self.assertEqual(r_before.status, "OK")

        # Outside RTH (16:00 ET) -> does NOT trigger TIME_STOP
        r_after = sm.on_tick(
            *_split_mid_to_legs(6.50),
            now_et=datetime(2026, 11, 23, 16, 0, 0, tzinfo=ET),
        )
        self.assertEqual(r_after.status, "OK")

        # At 15:45:00 ET with wide spread quote -> still triggers TIME_STOP
        r_wide_ts = sm.on_tick(
            1.00,
            2.00,
            1.00,
            2.00,
            now_et=datetime(2026, 11, 23, 15, 45, 0, tzinfo=ET),
        )
        self.assertEqual(r_wide_ts.status, "EXIT_TRIGGERED")
        self.assertEqual(r_wide_ts.exit_reason, "TIME_STOP")

        # Fresh state machine at 15:45:00 ET with normal quote -> triggers TIME_STOP
        sm2 = ExitGuardStateMachine(cfg)
        r_ts = sm2.on_tick(
            *_split_mid_to_legs(6.50),
            now_et=datetime(2026, 11, 23, 15, 45, 0, tzinfo=ET),
        )
        self.assertEqual(r_ts.status, "EXIT_TRIGGERED")
        self.assertEqual(r_ts.exit_reason, "TIME_STOP")


if __name__ == "__main__":
    unittest.main()

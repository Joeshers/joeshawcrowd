"""Comprehensive unit and end-to-end integration tests for trading_sys."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from trading_sys.broker_hub import BrokerHub, build_ib_bag_order, plan_leg_fallback_order
from trading_sys.config import TradingPolicy, load_policy
from trading_sys.daemon import TradingDaemon
from trading_sys.execution import ExecutionEngine
from trading_sys.fat_finger import check_order_fat_finger
from trading_sys.guardian_manager import (
    GuardianManager,
    PositionGuardianStateMachine,
    classify_guardian_revision,
)
from trading_sys.journal_db import JournalDB
from trading_sys.models import (
    ContractLeg,
    GreeksSnapshot,
    GuardConfig,
    InstrumentSpec,
    LegGreeks,
    LegQuote,
    PackageQuote,
    build_package_quote,
    utc_now,
)
from trading_sys.quant_adapter import compute_pnl_attribution, snapshot_greeks

ET = ZoneInfo("America/New_York")


def _make_strangle_spec(symbol: str = "QQQ", expiry: str = "20261218", put_k: float = 630.0, call_k: float = 660.0) -> InstrumentSpec:
    return InstrumentSpec(
        kind="BAG",
        symbol=symbol,
        legs=(
            ContractLeg(sec_type="OPT", symbol=symbol, expiry=expiry, strike=put_k, right="P", side="BUY", con_id=101),
            ContractLeg(sec_type="OPT", symbol=symbol, expiry=expiry, strike=call_k, right="C", side="BUY", con_id=102),
        ),
    )


def _make_strangle_quote(
    spec: InstrumentSpec,
    combo_mid: float,
    *,
    spot: float = 645.0,
    spread_total: float = 0.20,
    age_seconds: float = 0.0,
    ts_utc: str | None = None,
) -> PackageQuote:
    half_mid = combo_mid / 2.0
    q = spread_total / 4.0
    lqs = {}
    for leg in spec.legs:
        b = round(half_mid - q, 4)
        a = round(half_mid + q, 4)
        lqs[leg.leg_key()] = LegQuote(leg_key=leg.leg_key(), bid=b, ask=a, mid=round(0.5 * (b + a), 4), spread=round(a - b, 4))
    return build_package_quote(
        spec,
        spot=spot,
        leg_quotes=lqs,
        quote_ts_utc=ts_utc or utc_now().isoformat(),
        age_seconds=age_seconds,
        source="DRY_RUN_STANDALONE",
    )


def _http_req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


async def _ahttp_req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
    return await asyncio.to_thread(_http_req, port, method, path, body)


class TestFatFingerAndBagBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_policy()
        self.acct = self.policy.account.allowed_account

    def test_fat_finger_blocks_and_passes(self) -> None:
        spec = _make_strangle_spec()
        pq = _make_strangle_quote(spec, 6.00)

        # 1. Account mismatch
        r_acct = check_order_fat_finger(
            policy=self.policy,
            account="DU999999",
            instrument=spec,
            quote=pq,
            order_intent="OPEN",
            quantity=1,
            limit_price=6.00,
            open_positions={},
        )
        self.assertFalse(r_acct.passed)
        self.assertTrue(any("ACCOUNT_MISMATCH" in b for b in r_acct.hard_blocks))

        # 2. Stale quote
        stale_ts = (utc_now() - timedelta(seconds=20)).isoformat()
        stale_pq = _make_strangle_quote(spec, 6.00, age_seconds=20.0, ts_utc=stale_ts)
        r_stale = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=spec,
            quote=stale_pq,
            order_intent="OPEN",
            quantity=1,
            limit_price=6.00,
            open_positions={},
        )
        self.assertFalse(r_stale.passed)
        self.assertTrue(any("STALE_QUOTE" in b for b in r_stale.hard_blocks))

        # 3. Crossed quote
        crossed_lqs = {
            spec.legs[0].leg_key(): LegQuote(leg_key=spec.legs[0].leg_key(), bid=3.5, ask=3.0, mid=3.25, spread=-0.5),
            spec.legs[1].leg_key(): LegQuote(leg_key=spec.legs[1].leg_key(), bid=3.0, ask=3.2, mid=3.1, spread=0.2),
        }
        crossed_pq = build_package_quote(spec, 645.0, crossed_lqs)
        r_cross = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=spec,
            quote=crossed_pq,
            order_intent="OPEN",
            quantity=1,
            limit_price=6.00,
            open_positions={},
        )
        self.assertFalse(r_cross.passed)
        self.assertTrue(any("INVALID_OR_CROSSED_QUOTE" in b for b in r_cross.hard_blocks))

        # 4. Order cap exceeded (50 x 6.00 x 100 = $30,000 > $25,000)
        r_cap = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=spec,
            quote=pq,
            order_intent="OPEN",
            quantity=50,
            limit_price=6.00,
            open_positions={},
        )
        self.assertFalse(r_cap.passed)
        self.assertTrue(any("ORDER_CAP_EXCEEDED" in b for b in r_cap.hard_blocks))

        # 5. Valid Long Strangle passes
        r_ok = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=spec,
            quote=pq,
            order_intent="OPEN",
            quantity=2,
            limit_price=6.00,
            open_positions={},
        )
        self.assertTrue(r_ok.passed, r_ok.hard_blocks)
        self.assertEqual(r_ok.cash_effect, "DEBIT")

    def test_naked_short_vs_defined_spread_and_covered_call(self) -> None:
        # Naked short put blocked
        short_put = InstrumentSpec(
            kind="OPT",
            symbol="QQQ",
            legs=(ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=620.0, right="P", side="SELL", con_id=201),),
        )
        pq_sp = build_package_quote(
            short_put,
            645.0,
            {short_put.legs[0].leg_key(): LegQuote(leg_key=short_put.legs[0].leg_key(), bid=2.0, ask=2.2, mid=2.1, spread=0.2)},
        )
        r_naked = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=short_put,
            quote=pq_sp,
            order_intent="OPEN",
            quantity=1,
            limit_price=2.10,
            open_positions={},
        )
        self.assertFalse(r_naked.passed)
        self.assertTrue(any("NAKED_SHORT_BLOCKED" in b for b in r_naked.hard_blocks))

        # Closing existing long put is allowed
        r_close_long = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=InstrumentSpec(
                kind="OPT",
                symbol="QQQ",
                legs=(ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=620.0, right="P", side="BUY", con_id=201),),
            ),
            quote=pq_sp,
            order_intent="CLOSE",
            quantity=1,
            limit_price=2.10,
            open_positions={short_put.legs[0].leg_key(): 2},
        )
        self.assertTrue(r_close_long.passed, r_close_long.hard_blocks)

        # Naked short call blocked without stock; allowed with >= 100 shares (Covered Call)
        short_call = InstrumentSpec(
            kind="OPT",
            symbol="QQQ",
            legs=(ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=660.0, right="C", side="SELL", con_id=202),),
        )
        pq_sc = build_package_quote(
            short_call,
            645.0,
            {short_call.legs[0].leg_key(): LegQuote(leg_key=short_call.legs[0].leg_key(), bid=2.4, ask=2.6, mid=2.5, spread=0.2)},
        )
        r_sc_naked = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=short_call,
            quote=pq_sc,
            order_intent="OPEN",
            quantity=1,
            limit_price=2.50,
            open_positions={"QQQ|STK": 50},
        )
        self.assertFalse(r_sc_naked.passed)

        r_sc_cov = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=short_call,
            quote=pq_sc,
            order_intent="OPEN",
            quantity=1,
            limit_price=2.50,
            open_positions={"QQQ|STK": 100},
        )
        self.assertTrue(r_sc_cov.passed, r_sc_cov.hard_blocks)

        # Bear Call Credit Spread (SELL 640C, BUY 650C) allowed as defined-risk spread
        bear_call = InstrumentSpec(
            kind="BAG",
            symbol="QQQ",
            legs=(
                ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=640.0, right="C", side="SELL", con_id=301),
                ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=650.0, right="C", side="BUY", con_id=302),
            ),
        )
        pq_bc = build_package_quote(
            bear_call,
            635.0,
            {
                bear_call.legs[0].leg_key(): LegQuote(leg_key=bear_call.legs[0].leg_key(), bid=4.9, ask=5.1, mid=5.0, spread=0.2),
                bear_call.legs[1].leg_key(): LegQuote(leg_key=bear_call.legs[1].leg_key(), bid=1.9, ask=2.1, mid=2.0, spread=0.2),
            },
        )
        self.assertEqual(pq_bc.cash_nature, "CREDIT")
        self.assertAlmostEqual(pq_bc.mid, 3.0)
        r_bc = check_order_fat_finger(
            policy=self.policy,
            account=self.acct,
            instrument=bear_call,
            quote=pq_bc,
            order_intent="OPEN",
            quantity=2,
            limit_price=3.00,
            open_positions={},
        )
        self.assertTrue(r_bc.passed, r_bc.hard_blocks)
        self.assertEqual(r_bc.cash_effect, "CREDIT")
        # Max risk on 2 contracts of $10-wide credit spread @ $3.00 credit = (10-3)*2*100 = $1400
        self.assertAlmostEqual(r_bc.estimated_risk_usd, 1400.0)

    def test_ib_bag_order_sign_convention_and_fallback_ordering(self) -> None:
        # 1. DEBIT open Long Strangle: Order=BUY, ComboLegs=[BUY, BUY]
        c_deb, o_deb = build_ib_bag_order(
            symbol="QQQ",
            leg_actions=[(101, "BUY", 1), (102, "BUY", 1)],
            cash_effect="DEBIT",
            quantity=2,
            limit_price=6.25,
            account="U12786852",
        )
        self.assertEqual(o_deb.action, "BUY")
        self.assertEqual(o_deb.lmtPrice, 6.25)
        self.assertEqual([l.action for l in c_deb.comboLegs], ["BUY", "BUY"])

        # 2. CREDIT close Long Strangle (effective trade actions SELL, SELL):
        # Order=SELL, ComboLegs flipped to [BUY, BUY] because IBKR SELL flips ComboLeg!
        c_cred_close, o_cred_close = build_ib_bag_order(
            symbol="QQQ",
            leg_actions=[(101, "SELL", 1), (102, "SELL", 1)],
            cash_effect="CREDIT",
            quantity=2,
            limit_price=8.40,
            account="U12786852",
        )
        self.assertEqual(o_cred_close.action, "SELL")
        self.assertEqual(o_cred_close.lmtPrice, 8.40)
        self.assertEqual([l.action for l in c_cred_close.comboLegs], ["BUY", "BUY"])

        # 3. CREDIT open Bear Call Credit Spread (effective SELL 640C, BUY 650C):
        # Order=SELL, ComboLegs flipped to [BUY 640C, SELL 650C]
        c_bc, o_bc = build_ib_bag_order(
            symbol="QQQ",
            leg_actions=[(301, "SELL", 1), (302, "BUY", 1)],
            cash_effect="CREDIT",
            quantity=1,
            limit_price=3.00,
            account="U12786852",
        )
        self.assertEqual(o_bc.action, "SELL")
        self.assertEqual([(l.conId, l.action) for l in c_bc.comboLegs], [(301, "BUY"), (302, "SELL")])

        # 4. Emergency leg fallback ordering: SHORT (BUY to close) FIRST without dust skip;
        # LONG (SELL to close) SECOND sorted descending by bid, skipping bid < $0.05
        leg_short = ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=640.0, right="C", side="SELL")
        leg_long_hi = ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=660.0, right="C", side="BUY")
        leg_long_dust = ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=620.0, right="P", side="BUY")
        ordered, skipped = plan_leg_fallback_order(
            [
                {"leg": leg_long_dust, "close_action": "SELL", "qty": 1, "bid": 0.02, "ask": 0.04},
                {"leg": leg_long_hi, "close_action": "SELL", "qty": 1, "bid": 4.50, "ask": 4.70},
                {"leg": leg_short, "close_action": "BUY", "qty": 1, "bid": 0.02, "ask": 0.04},
            ],
            dust_bid_threshold_usd=0.05,
        )
        self.assertEqual(len(ordered), 2)
        self.assertEqual(ordered[0]["close_action"], "BUY")
        self.assertEqual(ordered[0]["leg"].strike, 640.0)
        self.assertEqual(ordered[1]["close_action"], "SELL")
        self.assertEqual(ordered[1]["leg"].strike, 660.0)
        self.assertEqual(len(skipped), 1)
        self.assertIn("620|P", skipped[0])


class TestGuardianAndDisciplineAndAttribution(unittest.TestCase):
    def test_long_and_short_credit_guardians(self) -> None:
        # LONG Guardian: spike resistance, Tier 1, Tier 2, 3-tick exit, RTH time stop
        spec_l = _make_strangle_spec()
        cfg_l = GuardConfig(
            guard_id="GRD-L1",
            trade_id="TRD-L1",
            account="U12786852",
            instrument=spec_l,
            direction="LONG",
            quantity=1,
            stop_loss=5.00,
            tier1_trigger=9.00,
            tier1_floor=8.00,
            tier2_trigger=10.00,
            tier2_trail_pct=0.10,
            arm_confirm_ticks=2,
            exit_confirm_ticks=3,
            max_spread=1.50,
            time_stop_et="15:45",
        )
        sm_l = PositionGuardianStateMachine(cfg_l)
        r1 = sm_l.on_tick(_make_strangle_quote(spec_l, 10.00))
        self.assertEqual(r1.tier, 0)
        r2 = sm_l.on_tick(_make_strangle_quote(spec_l, 10.00))
        self.assertEqual(r2.tier, 2)
        self.assertAlmostEqual(r2.active_stop, 9.00)

        # Single-tick spike to 14.00 followed by 11.00 sets confirmed peak to 11.00 (stop = 9.90)
        sm_l.on_tick(_make_strangle_quote(spec_l, 14.00))
        r_after = sm_l.on_tick(_make_strangle_quote(spec_l, 11.00))
        self.assertAlmostEqual(r_after.peak_price, 11.00)
        self.assertAlmostEqual(r_after.active_stop, 9.90)

        # RTH Time Stop at 15:46 ET triggers TIME_STOP immediately
        r_ts = sm_l.on_tick(
            _make_strangle_quote(spec_l, 10.50),
            now_et=datetime(2026, 11, 25, 15, 46, tzinfo=ET),  # Wednesday RTH
        )
        self.assertEqual(r_ts.status, "EXIT_TRIGGERED")
        self.assertEqual(r_ts.exit_reason, "TIME_STOP")

        # SHORT_CREDIT Guardian: profit as mid falls, trough tracking, exit when >= stop
        bc_spec = InstrumentSpec(
            kind="BAG",
            symbol="QQQ",
            legs=(
                ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=640.0, right="C", side="SELL", con_id=301),
                ContractLeg(sec_type="OPT", symbol="QQQ", expiry="20261218", strike=650.0, right="C", side="BUY", con_id=302),
            ),
        )
        cfg_s = GuardConfig(
            guard_id="GRD-S1",
            trade_id="TRD-S1",
            account="U12786852",
            instrument=bc_spec,
            direction="SHORT_CREDIT",
            quantity=1,
            stop_loss=4.50,
            tier1_trigger=2.00,
            tier1_floor=2.50,
            tier2_trigger=1.50,
            tier2_trail_pct=0.20,
            arm_confirm_ticks=2,
            exit_confirm_ticks=3,
            max_spread=1.50,
        )
        sm_s = PositionGuardianStateMachine(cfg_s)

        def _bc_q(mid_val: float) -> PackageQuote:
            return build_package_quote(
                bc_spec,
                635.0,
                {
                    bc_spec.legs[0].leg_key(): LegQuote(leg_key=bc_spec.legs[0].leg_key(), bid=mid_val + 1.0 - 0.05, ask=mid_val + 1.0 + 0.05, mid=mid_val + 1.0, spread=0.1),
                    bc_spec.legs[1].leg_key(): LegQuote(leg_key=bc_spec.legs[1].leg_key(), bid=1.0 - 0.05, ask=1.0 + 0.05, mid=1.0, spread=0.1),
                },
            )

        sm_s.on_tick(_bc_q(1.20))
        r_arm = sm_s.on_tick(_bc_q(1.20))
        self.assertEqual(r_arm.tier, 2)
        self.assertAlmostEqual(r_arm.trough_price, 1.20)
        self.assertAlmostEqual(r_arm.active_stop, 1.44)  # 1.20 * 1.20

        # Bounce >= 1.44 for 3 consecutive ticks triggers TIER2_TRAILING_STOP
        sm_s.on_tick(_bc_q(1.45))
        sm_s.on_tick(_bc_q(1.50))
        r_ex = sm_s.on_tick(_bc_q(1.55))
        self.assertEqual(r_ex.status, "EXIT_TRIGGERED")
        self.assertEqual(r_ex.exit_reason, "TIER2_TRAILING_STOP")

    def test_discipline_classification_and_external_position_reconcile(self) -> None:
        spec = _make_strangle_spec()
        base_long = GuardConfig(
            guard_id="GRD-1",
            trade_id="TRD-1",
            account="U12786852",
            instrument=spec,
            direction="LONG",
            quantity=3,
            stop_loss=5.00,
            tier1_trigger=9.00,
            tier1_floor=8.00,
            tier2_trail_pct=0.10,
            time_stop_et="15:30",
        )
        loosen_long = GuardConfig(**{**base_long.to_dict(), "instrument": spec, "stop_loss": 4.00})
        tighten_long = GuardConfig(**{**base_long.to_dict(), "instrument": spec, "stop_loss": 5.50})
        remove_ts = GuardConfig(**{**base_long.to_dict(), "instrument": spec, "time_stop_et": None})

        self.assertEqual(classify_guardian_revision(base_long, loosen_long), "DISCIPLINE_LOOSEN")
        self.assertEqual(classify_guardian_revision(base_long, tighten_long), "DISCIPLINE_TIGHTEN")
        self.assertEqual(classify_guardian_revision(base_long, remove_ts), "DISCIPLINE_LOOSEN")
        self.assertEqual(classify_guardian_revision(base_long, base_long), "NEUTRAL_EDIT")

        # External position reduction & zeroing sync
        with tempfile.TemporaryDirectory() as tmp:
            db = JournalDB(Path(tmp) / "test.sqlite3")
            try:
                closed_calls: list[tuple[str, str]] = []

                async def _q(_inst):
                    return _make_strangle_quote(spec, 6.00)

                async def _ex(_cfg, _res):
                    pass

                async def _ext_close(tid, gid):
                    closed_calls.append((tid, gid))

                gm = GuardianManager(
                    mode="dry-run",
                    db=db,
                    quote_fetcher=_q,
                    on_exit_triggered=_ex,
                    on_external_close=_ext_close,
                )
                gm.register_or_update(base_long)

                async def _run() -> None:
                    # External reduce 3 -> 1
                    acts1 = await gm.reconcile_positions(
                        {spec.legs[0].leg_key(): 1, spec.legs[1].leg_key(): 1}
                    )
                    self.assertEqual(acts1[0]["action"], "REDUCED")
                    self.assertEqual(gm.get("GRD-1").config.quantity, 1)

                    # External zeroing 1 -> 0
                    acts2 = await gm.reconcile_positions({})
                    self.assertEqual(acts2[0]["action"], "CLOSED_EXTERNALLY")
                    self.assertTrue(gm.get("GRD-1").state.closed)

                asyncio.run(_run())
                self.assertEqual(closed_calls, [("TRD-1", "GRD-1")])
                alerts = db.get_pending_alerts()
                self.assertEqual([a["category"] for a in alerts], ["EXTERNAL_POSITION_REDUCED", "EXTERNAL_POSITION_CLOSED"])
            finally:
                db.close()

    def test_taylor_greeks_attribution_accounting_identity_and_vega_100x(self) -> None:
        spec = _make_strangle_spec()
        pq0 = _make_strangle_quote(spec, 6.00, spot=645.0)
        pq1 = _make_strangle_quote(spec, 9.20, spot=658.0)

        t0 = datetime(2026, 11, 25, 10, 0, tzinfo=ET)
        t1 = datetime(2026, 11, 25, 14, 0, tzinfo=ET)

        snap0 = snapshot_greeks(spec, pq0, valuation_time_et=t0)
        snap1 = snapshot_greeks(spec, pq1, valuation_time_et=t1)

        attr = compute_pnl_attribution(
            entry_snapshot=snap0,
            exit_snapshot=snap1,
            quantity=2,
            direction="LONG",
            entry_staged_mid=6.00,
            entry_fill_price=6.05,  # -$10 entry slippage
            exit_ref_mid=9.20,
            exit_fill_price=9.15,   # -$10 exit slippage
            commission_usd=5.20,
            multiplier=100.0,
        )
        reconstructed = (
            attr["delta_pnl_usd"]
            + attr["gamma_pnl_usd"]
            + attr["theta_pnl_usd"]
            + attr["vega_pnl_usd"]
            + attr["higher_order_residual_usd"]
            + attr["total_slippage_usd"]
            - attr["commission_usd"]
        )
        self.assertAlmostEqual(reconstructed, attr["net_realized_pnl_usd"], places=5)
        self.assertAlmostEqual(attr["total_slippage_usd"], -20.0, places=4)
        self.assertAlmostEqual(attr["net_realized_pnl_usd"], ((9.15 - 6.05) * 200.0) - 5.20, places=4)

        # Verify 100x Vega unit scaling explicitly with synthetic LegGreeks
        l_key = spec.legs[1].leg_key()
        s_in = GreeksSnapshot(
            instrument_key="K",
            spot=645.0,
            rate=0.045,
            dividend_yield=0.0,
            model="bsm",
            fair_value=3.0,
            delta=0.4,
            gamma=0.02,
            theta_per_hour=-0.01,
            theta_per_day=-0.24,
            vega=0.15,
            legs=[
                LegGreeks(
                    leg_key=l_key,
                    sec_type="OPT",
                    signed_weight=1,
                    multiplier=100.0,
                    iv=0.20,
                    fair_value=3.0,
                    delta=0.4,
                    gamma=0.02,
                    theta_per_hour=-0.01,
                    theta_per_day=-0.24,
                    vega=0.15,
                    hours_to_expiry=500.0,
                )
            ],
            captured_at_utc=t0.isoformat(),
        )
        s_out = GreeksSnapshot(
            instrument_key="K",
            spot=645.0,  # zero spot move
            rate=0.045,
            dividend_yield=0.0,
            model="bsm",
            fair_value=3.75,
            delta=0.4,
            gamma=0.02,
            theta_per_hour=-0.01,
            theta_per_day=-0.24,
            vega=0.15,
            legs=[
                LegGreeks(
                    leg_key=l_key,
                    sec_type="OPT",
                    signed_weight=1,
                    multiplier=100.0,
                    iv=0.25,  # +5 IV percentage points
                    fair_value=3.75,
                    delta=0.4,
                    gamma=0.02,
                    theta_per_hour=-0.01,
                    theta_per_day=-0.24,
                    vega=0.15,
                    hours_to_expiry=500.0,
                )
            ],
            captured_at_utc=t0.isoformat(),  # zero dt
        )
        v_attr = compute_pnl_attribution(
            entry_snapshot=s_in,
            exit_snapshot=s_out,
            quantity=2,
            direction="LONG",
            entry_staged_mid=3.00,
            entry_fill_price=3.00,
            exit_ref_mid=3.75,
            exit_fill_price=3.75,
            commission_usd=0.0,
            multiplier=100.0,
        )
        # 2 contracts * 100 * 0.15 * 5.0 vol pts = $150.00
        self.assertAlmostEqual(v_attr["vega_pnl_usd"], 150.0, places=6)


class TestTicketFSMAndEndToEndDaemonMCP(unittest.TestCase):
    def test_ticket_fsm_ttl_drift_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = load_policy()
            daemon = TradingDaemon(
                policy=policy,
                mode="dry-run",
                offline=True,
                http_port_override=0,
                db_path_override=Path(tmp) / "fsm.sqlite3",
            )

            async def _run() -> None:
                port = await daemon.start()
                try:
                    # Seed deterministic quotes for QQQ 20261218 630P & 660C
                    st, _ = await _ahttp_req(
                        port,
                        "POST",
                        "/api/sim/quote",
                        {
                            "symbol": "QQQ",
                            "spot": 645.0,
                            "quotes": [
                                {"expiry": "20261218", "strike": 630, "right": "P", "bid": 2.95, "ask": 3.05},
                                {"expiry": "20261218", "strike": 660, "right": "C", "bid": 2.95, "ask": 3.05},
                            ],
                        },
                    )
                    self.assertEqual(st, 200)

                    # Stage ticket
                    _, stage_raw = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/stage_order",
                        {
                            "symbol": "QQQ",
                            "kind": "BAG",
                            "order_intent": "OPEN",
                            "quantity": 1,
                            "legs": [
                                {"sec_type": "OPT", "expiry": "20261218", "strike": 630, "right": "P", "side": "BUY"},
                                {"sec_type": "OPT", "expiry": "20261218", "strike": 660, "right": "C", "side": "BUY"},
                            ],
                        },
                    )
                    stage_res = json.loads(stage_raw)["result"]
                    self.assertTrue(stage_res["ok"])
                    t_id = stage_res["ticket"]["ticket_id"]

                    # Wrong confirm code rejected
                    _, bad_conf = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/commit_order",
                        {"ticket_id": t_id, "confirm_code": "WRONG-999"},
                    )
                    self.assertEqual(json.loads(bad_conf)["result"]["error"], "CONFIRM_CODE_MISMATCH")

                    # Drift exceeded (> 8%) rejected and marks ticket EXPIRED
                    await _ahttp_req(
                        port,
                        "POST",
                        "/api/sim/quote",
                        {
                            "symbol": "QQQ",
                            "spot": 655.0,
                            "quotes": [
                                {"expiry": "20261218", "strike": 630, "right": "P", "bid": 2.00, "ask": 2.10},
                                {"expiry": "20261218", "strike": 660, "right": "C", "bid": 5.50, "ask": 5.60},
                            ],
                        },
                    )
                    _, drift_res = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/commit_order",
                        {"ticket_id": t_id, "confirm_code": t_id},
                    )
                    self.assertEqual(json.loads(drift_res)["result"]["error"], "QUOTE_DRIFT_EXCEEDED")

                    # Stage fresh ticket, commit once, then verify single-use idempotency rejects 2nd commit
                    _, stage2_raw = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/stage_order",
                        {
                            "symbol": "QQQ",
                            "kind": "BAG",
                            "order_intent": "OPEN",
                            "quantity": 1,
                            "legs": [
                                {"sec_type": "OPT", "expiry": "20261218", "strike": 630, "right": "P", "side": "BUY"},
                                {"sec_type": "OPT", "expiry": "20261218", "strike": 660, "right": "C", "side": "BUY"},
                            ],
                        },
                    )
                    t2_id = json.loads(stage2_raw)["result"]["ticket"]["ticket_id"]
                    _, c1_raw = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/commit_order",
                        {"ticket_id": t2_id, "confirm_code": t2_id},
                    )
                    self.assertTrue(json.loads(c1_raw)["result"]["ok"])

                    _, c2_raw = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/commit_order",
                        {"ticket_id": t2_id, "confirm_code": t2_id},
                    )
                    self.assertEqual(json.loads(c2_raw)["result"]["error"], "TICKET_ALREADY_CONSUMED")

                    # TTL expiration test
                    _, stage3_raw = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/stage_order",
                        {
                            "symbol": "QQQ",
                            "kind": "BAG",
                            "order_intent": "OPEN",
                            "quantity": 1,
                            "legs": [
                                {"sec_type": "OPT", "expiry": "20261218", "strike": 630, "right": "P", "side": "BUY"},
                                {"sec_type": "OPT", "expiry": "20261218", "strike": 660, "right": "C", "side": "BUY"},
                            ],
                        },
                    )
                    t3_id = json.loads(stage3_raw)["result"]["ticket"]["ticket_id"]
                    t3_obj = daemon.db.get_ticket(t3_id)
                    assert t3_obj is not None
                    t3_obj.expires_at_utc = (utc_now() - timedelta(seconds=5)).isoformat()
                    daemon.db.save_ticket(t3_obj)
                    _, exp_raw = await _ahttp_req(
                        port,
                        "POST",
                        "/api/tool/commit_order",
                        {"ticket_id": t3_id, "confirm_code": t3_id},
                    )
                    self.assertEqual(json.loads(exp_raw)["result"]["error"], "TICKET_EXPIRED")
                finally:
                    await daemon.stop()

            asyncio.run(_run())

    def test_e2e_daemon_mcp_subprocess_guardian_and_kill_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = load_policy()
            daemon = TradingDaemon(
                policy=policy,
                mode="dry-run",
                offline=True,
                http_port_override=0,
                db_path_override=Path(tmp) / "e2e.sqlite3",
            )

            async def _run_e2e() -> None:
                port = await daemon.start()
                proc = None
                try:
                    env = dict(os.environ)
                    env["TRADING_DAEMON_HOST"] = "127.0.0.1"
                    env["TRADING_DAEMON_PORT"] = str(port)

                    # Verify Web console and embedded Option Pricer HTTP endpoints
                    st_home, html_home = await _ahttp_req(port, "GET", "/")
                    self.assertEqual(st_home, 200)
                    self.assertIn("交易控制台", html_home)

                    st_pricer, html_pricer = await _ahttp_req(port, "GET", "/pricer")
                    self.assertEqual(st_pricer, 200)
                    self.assertIn("<html", html_pricer.lower())

                    # Seed initial strangle quote @ Mid = $6.00
                    await _ahttp_req(
                        port,
                        "POST",
                        "/api/sim/quote",
                        {
                            "symbol": "QQQ",
                            "spot": 645.0,
                            "quotes": [
                                {"expiry": "20261218", "strike": 630, "right": "P", "bid": 2.95, "ask": 3.05},
                                {"expiry": "20261218", "strike": 660, "right": "C", "bid": 2.95, "ask": 3.05},
                            ],
                        },
                    )

                    # Spawn real mcp_bridge.py subprocess over stdio
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "trading_sys.mcp_bridge",
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        env=env,
                    )
                    assert proc.stdin is not None and proc.stdout is not None
                    rpc_seq = 0

                    async def _mcp_call(method: str, params: dict) -> dict:
                        nonlocal rpc_seq
                        rpc_seq += 1
                        req = {"jsonrpc": "2.0", "id": rpc_seq, "method": method, "params": params}
                        proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
                        await proc.stdin.drain()
                        line = await asyncio.wait_for(proc.stdout.readline(), timeout=15.0)
                        return json.loads(line.decode("utf-8"))

                    # 1. initialize + tools/list
                    init_resp = await _mcp_call("initialize", {"protocolVersion": "2024-11-05"})
                    self.assertEqual(init_resp["result"]["serverInfo"]["name"], "trading-desk")
                    proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode("utf-8"))
                    await proc.stdin.drain()

                    tools_resp = await _mcp_call("tools/list", {})
                    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
                    self.assertEqual(len(tool_names), 10)
                    self.assertIn("commit_order", tool_names)

                    # 2. L0 inspect_contract_quote & run_scenario_matrix
                    strangle_args = {
                        "symbol": "QQQ",
                        "kind": "BAG",
                        "legs": [
                            {"sec_type": "OPT", "expiry": "20261218", "strike": 630, "right": "P", "side": "BUY"},
                            {"sec_type": "OPT", "expiry": "20261218", "strike": 660, "right": "C", "side": "BUY"},
                        ],
                    }
                    insp = await _mcp_call("tools/call", {"name": "inspect_contract_quote", "arguments": strangle_args})
                    insp_data = json.loads(insp["result"]["content"][0]["text"])
                    self.assertEqual(insp_data["meta"]["mode"], "dry-run")
                    self.assertAlmostEqual(insp_data["result"]["quote"]["mid"], 6.00)

                    mat = await _mcp_call("tools/call", {"name": "run_scenario_matrix", "arguments": {**strangle_args, "quantity": 2}})
                    mat_data = json.loads(mat["result"]["content"][0]["text"])
                    self.assertTrue(mat_data["result"]["ok"])
                    self.assertIsNotNone(mat_data["result"]["matrix"]["pnl_usd"])

                    # 3. L1 stage_order with Guardian (stop_loss = 5.00) -> L2 commit_order
                    st_res_raw = await _mcp_call(
                        "tools/call",
                        {
                            "name": "stage_order",
                            "arguments": {
                                **strangle_args,
                                "order_intent": "OPEN",
                                "quantity": 2,
                                "thesis_note": "Volatility breakout test",
                                "guard_spec": {
                                    "stop_loss": 5.00,
                                    "tier1_trigger": 9.00,
                                    "tier1_floor": 8.00,
                                    "tier2_trigger": 10.00,
                                    "tier2_trail_pct": 0.10,
                                },
                            },
                        },
                    )
                    st_data = json.loads(st_res_raw["result"]["content"][0]["text"])
                    self.assertTrue(st_data["result"]["ok"])
                    tkt_id = st_data["result"]["ticket"]["ticket_id"]

                    cm_raw = await _mcp_call(
                        "tools/call",
                        {"name": "commit_order", "arguments": {"ticket_id": tkt_id, "confirm_code": tkt_id}},
                    )
                    cm_data = json.loads(cm_raw["result"]["content"][0]["text"])
                    self.assertTrue(cm_data["result"]["ok"])
                    trade_id = cm_data["result"]["ticket"]["trade_id"]
                    guard_id = cm_data["result"]["armed_guardian"]["guard_id"]
                    self.assertTrue(trade_id.startswith("TRD-"))
                    self.assertTrue(guard_id.startswith("GRD-"))

                    # 4. Stage & commit Guardian loosening (5.00 -> 4.20)
                    sg_raw = await _mcp_call(
                        "tools/call",
                        {
                            "name": "stage_guardian",
                            "arguments": {
                                "guard_id": guard_id,
                                "stop_loss": 4.20,
                                "note": "Give position more room",
                            },
                        },
                    )
                    sg_data = json.loads(sg_raw["result"]["content"][0]["text"])
                    self.assertEqual(sg_data["result"]["staged_guardian"]["classification"], "DISCIPLINE_LOOSEN")
                    gtk_id = sg_data["result"]["staged_guardian"]["guard_ticket_id"]

                    cg_raw = await _mcp_call(
                        "tools/call",
                        {"name": "commit_guardian", "arguments": {"guard_ticket_id": gtk_id, "confirm_code": gtk_id}},
                    )
                    cg_data = json.loads(cg_raw["result"]["content"][0]["text"])
                    self.assertEqual(cg_data["result"]["classification"], "DISCIPLINE_LOOSEN")

                    # 5. Drop simulated quote to Mid = $4.00 -> run 3 Guardian ticks -> auto exit!
                    await _ahttp_req(
                        port,
                        "POST",
                        "/api/sim/quote",
                        {
                            "symbol": "QQQ",
                            "spot": 645.0,
                            "quotes": [
                                {"expiry": "20261218", "strike": 630, "right": "P", "bid": 1.95, "ask": 2.05},
                                {"expiry": "20261218", "strike": 660, "right": "C", "bid": 1.95, "ask": 2.05},
                            ],
                        },
                    )
                    for _ in range(3):
                        await daemon.guardians.step_all_once()

                    # 6. Next MCP call surfaces GUARDIAN_EXIT_EXECUTED in meta.pending_alerts
                    snap_raw = await _mcp_call("tools/call", {"name": "get_portfolio_snapshot", "arguments": {}})
                    snap_data = json.loads(snap_raw["result"]["content"][0]["text"])
                    cats = [a["category"] for a in snap_data["meta"]["pending_alerts"]]
                    self.assertIn("GUARDIAN_EXIT_EXECUTED", cats)
                    self.assertEqual(snap_data["result"]["positions"], {})

                    # Ack alerts
                    ack_raw = await _mcp_call("tools/call", {"name": "ack_alerts", "arguments": {}})
                    ack_data = json.loads(ack_raw["result"]["content"][0]["text"])
                    self.assertEqual(ack_data["meta"]["pending_alerts"], [])

                    # 7. Query trade journal & verify Greeks accounting identity + Discipline counterfactual
                    jr_raw = await _mcp_call("tools/call", {"name": "query_trade_journal", "arguments": {"include_audit": True}})
                    jr_data = json.loads(jr_raw["result"]["content"][0]["text"])["result"]
                    closed_trade = jr_data["trades"][0]
                    self.assertEqual(closed_trade["status"], "CLOSED")
                    attr = closed_trade["attribution"]
                    recon = (
                        attr["delta_pnl_usd"]
                        + attr["gamma_pnl_usd"]
                        + attr["theta_pnl_usd"]
                        + attr["vega_pnl_usd"]
                        + attr["higher_order_residual_usd"]
                        + attr["total_slippage_usd"]
                        - attr["commission_usd"]
                    )
                    self.assertAlmostEqual(recon, attr["net_realized_pnl_usd"], places=4)

                    disc = jr_data["discipline_report"]
                    self.assertEqual(disc["summary"]["loosen_count"], 1)
                    cf = disc["revisions"][0]["counterfactual"]
                    self.assertTrue(cf["would_original_stop_have_triggered"])
                    # Loosening from $5.00 to $4.20 exited at $4.00 -> extra loss of -$200
                    self.assertLess(cf["discipline_impact_usd"], 0.0)

                    # 8. Emergency endpoints + Kill Switch CLI
                    st_p, res_p = await _ahttp_req(port, "POST", "/api/emergency/pause_guardians", {})
                    self.assertEqual(st_p, 200)
                    self.assertTrue(json.loads(res_p)["guardians_paused"])

                    st_r, res_r = await _ahttp_req(port, "POST", "/api/emergency/resume_guardians", {})
                    self.assertEqual(st_r, 200)
                    self.assertFalse(json.loads(res_r)["guardians_paused"])

                    ks_proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "trading_sys.kill_switch",
                        "--port",
                        str(port),
                        "cancel-all",
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    ks_out, _ = await asyncio.wait_for(ks_proc.communicate(), timeout=10.0)
                    self.assertEqual(ks_proc.returncode, 0)
                    self.assertTrue(json.loads(ks_out.decode("utf-8"))["ok"])

                    # 9. Verify handle_sim_quote refuses live mode with 403
                    daemon._mode = "live"
                    st_403, body_403 = await _ahttp_req(port, "POST", "/api/sim/quote", {"symbol": "QQQ", "bid": 1, "ask": 2})
                    self.assertEqual(st_403, 403)
                    self.assertIn("SIM_QUOTE_FORBIDDEN_IN_LIVE_MODE", body_403)
                    daemon._mode = "dry-run"
                finally:
                    if proc is not None:
                        if proc.stdin and not proc.stdin.is_closing():
                            proc.stdin.close()
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    await daemon.stop()

            asyncio.run(_run_e2e())


class TestLiveModeGuardsAndAccountFX(unittest.TestCase):
    def test_live_offline_rejected_in_daemon_and_cli(self) -> None:
        policy = load_policy()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                TradingDaemon(
                    policy=policy,
                    mode="live",
                    offline=True,
                    db_path_override=Path(tmp) / "reject.sqlite3",
                )

        proc = subprocess.run(
            [sys.executable, "-m", "trading_sys.daemon", "--mode", "live", "--offline"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--offline", proc.stderr)

    def test_connect_live_retries_on_timeout_then_succeeds(self) -> None:
        policy = load_policy()
        with tempfile.TemporaryDirectory() as tmp:
            db = JournalDB(Path(tmp) / "retry.sqlite3")
            try:
                hub = BrokerHub(mode="live", policy=policy, db=db, offline=False)

                class FakeLiveIB:
                    def __init__(self) -> None:
                        self.attempts = 0
                        self._connected = False

                    def isConnected(self) -> bool:
                        return self._connected

                    def disconnect(self) -> None:
                        self._connected = False

                    async def connectAsync(self, **_kwargs) -> None:
                        self.attempts += 1
                        if self.attempts == 1:
                            raise TimeoutError("cold reqExecutionsAsync timeout")
                        self._connected = True

                    def managedAccounts(self) -> list[str]:
                        return ["U12786852"]

                fake_ib = FakeLiveIB()
                hub.ib = fake_ib  # type: ignore[assignment]
                asyncio.run(hub._connect_live_or_raise())
                self.assertEqual(fake_ib.attempts, 2)
                self.assertTrue(hub.tws_connected)
            finally:
                db.close()

    def test_live_account_summary_uses_account_values_and_converts_hkd_to_usd(self) -> None:
        policy = load_policy()
        with tempfile.TemporaryDirectory() as tmp:
            db = JournalDB(Path(tmp) / "fx.sqlite3")
            try:
                hub = BrokerHub(mode="live", policy=policy, db=db, offline=False)
                acct = "U12786852"
                sample_rows = [
                    SimpleNamespace(account=acct, tag="ExchangeRate", value="1.00", currency="BASE"),
                    SimpleNamespace(account=acct, tag="ExchangeRate", value="1.00", currency="HKD"),
                    SimpleNamespace(account=acct, tag="ExchangeRate", value="7.8372898", currency="USD"),
                    SimpleNamespace(account=acct, tag="NetLiquidation", value="25361.88", currency="HKD"),
                    SimpleNamespace(account=acct, tag="TotalCashValue", value="19132.68", currency="HKD"),
                    SimpleNamespace(account=acct, tag="BuyingPower", value="82353.96", currency="HKD"),
                    SimpleNamespace(account=acct, tag="AvailableFunds", value="20588.49", currency="HKD"),
                    SimpleNamespace(account=acct, tag="UnrealizedPnL", value="0.00", currency="HKD"),
                    SimpleNamespace(account=acct, tag="UnrealizedPnL", value="-1382.19", currency="BASE"),
                    SimpleNamespace(account=acct, tag="UnrealizedPnL", value="-176.36", currency="USD"),
                ]

                class FakeFXIB:
                    def isConnected(self) -> bool:
                        return True

                    def accountValues(self, _account: str = "") -> list:
                        return sample_rows

                    def accountSummary(self, _account: str = "") -> list:
                        raise AssertionError("Sync accountSummary() must NEVER be called inside asyncio")

                hub.ib = FakeFXIB()  # type: ignore[assignment]
                summary = asyncio.run(hub.get_account_summary())
                self.assertEqual(summary["AccountCurrency"], "HKD")
                self.assertAlmostEqual(summary["NetLiquidation"], 3236.05, places=2)
                self.assertAlmostEqual(summary["UnrealizedPnL"], -176.36, places=2)
                self.assertAlmostEqual(summary["USDExchangeRate"], 7.83729, places=5)
            finally:
                db.close()


class TestLiveSteppedExitFillReconciliation(unittest.TestCase):
    """Regression tests for live BAG/leg stepped exit fill capture & accounting."""

    def _make_nvda_put_spread(self) -> InstrumentSpec:
        return InstrumentSpec(
            kind="BAG",
            symbol="NVDA",
            legs=(
                ContractLeg(
                    sec_type="OPT",
                    symbol="NVDA",
                    expiry="20261231",
                    strike=125.0,
                    right="P",
                    side="BUY",
                    con_id=944555549,
                ),
                ContractLeg(
                    sec_type="OPT",
                    symbol="NVDA",
                    expiry="20261231",
                    strike=120.0,
                    right="P",
                    side="SELL",
                    con_id=944555485,
                ),
            ),
        )

    def _make_spread_quote(self, spec: InstrumentSpec, *, spot: float = 122.93) -> PackageQuote:
        # 125P bid=7.35 ask=7.55 mid=7.45; 120P bid=5.00 ask=5.15 mid=5.075 -> combo bid=2.20 ask=2.55 mid=2.375
        lqs = {
            spec.legs[0].leg_key(): LegQuote(
                leg_key=spec.legs[0].leg_key(), bid=7.35, ask=7.55, mid=7.45, spread=0.20
            ),
            spec.legs[1].leg_key(): LegQuote(
                leg_key=spec.legs[1].leg_key(), bid=5.00, ask=5.15, mid=5.075, spread=0.15
            ),
        }
        return build_package_quote(
            spec,
            spot=spot,
            leg_quotes=lqs,
            quote_ts_utc=utc_now().isoformat(),
            age_seconds=0.0,
            source="TWS_LIVE",
        )

    def _seed_open_trade_and_guardian(
        self, db: JournalDB, gm: GuardianManager, spec: InstrumentSpec
    ) -> tuple[str, str]:
        entry_pq = build_package_quote(
            spec,
            spot=128.425,
            leg_quotes={
                spec.legs[0].leg_key(): LegQuote(leg_key=spec.legs[0].leg_key(), bid=4.75, ask=4.90, mid=4.825, spread=0.15),
                spec.legs[1].leg_key(): LegQuote(leg_key=spec.legs[1].leg_key(), bid=3.05, ask=3.15, mid=3.10, spread=0.10),
            },
            quote_ts_utc=utc_now().isoformat(),
            source="TWS_LIVE",
        )
        entry_snap = snapshot_greeks(spec, entry_pq)
        trade_id = db.open_or_add_trade(
            mode="live",
            account="U12786852",
            instrument=spec,
            direction="LONG",
            quantity=1,
            fill_price=1.73,
            staged_mid=1.725,
            commission_usd=2.04,
            ticket_id="TKT-SEED01",
            entry_snapshot=entry_snap,
            thesis_note="12/31 125P/120P hedge",
        )
        cfg = GuardConfig(
            guard_id="GRD-SEED01",
            trade_id=trade_id,
            account="U12786852",
            instrument=spec,
            direction="LONG",
            quantity=1,
            stop_loss=2.10,
            tier1_trigger=2.80,
            tier1_floor=2.40,
            tier2_trigger=3.30,
            tier2_trail_pct=0.15,
            arm_confirm_ticks=2,
            exit_confirm_ticks=3,
            max_spread=0.80,
        )
        gm.register_or_update(cfg)
        return trade_id, cfg.guard_id

    @staticmethod
    def _make_fake_trade(
        order_id: int,
        contract: object,
        order: object,
        *,
        status: str = "Submitted",
        filled: float = 0.0,
        remaining: float = 1.0,
        avg_fill: float = 0.0,
        fills: list | None = None,
    ) -> SimpleNamespace:
        order.orderId = order_id  # type: ignore[attr-defined]
        return SimpleNamespace(
            contract=contract,
            order=order,
            orderStatus=SimpleNamespace(
                status=status,
                filled=filled,
                remaining=remaining,
                avgFillPrice=avg_fill,
            ),
            fills=list(fills or []),
        )

    @staticmethod
    def _make_leg_commission_fills(comm_per_leg: float = 0.53) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                contract=SimpleNamespace(secType="OPT"),
                execution=SimpleNamespace(execId="E1", side="SLD", shares=1.0, price=7.40),
                commissionReport=SimpleNamespace(execId="E1", commission=comm_per_leg),
            ),
            SimpleNamespace(
                contract=SimpleNamespace(secType="OPT"),
                execution=SimpleNamespace(execId="E2", side="BOT", shares=1.0, price=5.07),
                commissionReport=SimpleNamespace(execId="E2", commission=comm_per_leg),
            ),
        ]

    @staticmethod
    def _make_gm(db: JournalDB, hub: BrokerHub) -> GuardianManager:
        async def _noop_exit(_cfg: object, _res: object) -> None:
            return None

        return GuardianManager(
            db=db,
            mode="live",
            quote_fetcher=hub.fetch_package_quote,
            on_exit_triggered=_noop_exit,
        )

    def _fast_policy(self, *, bag_wait: float = 0.05, leg_wait: float = 0.05) -> TradingPolicy:
        base = load_policy()
        return replace(
            base,
            execution=replace(base.execution, bag_step_wait_sec=bag_wait, leg_step_wait_sec=leg_wait),
        )

    def test_live_bag_stepped_exit_fills_on_modify_and_captures_exact_fill_and_commission(self) -> None:
        policy = self._fast_policy(bag_wait=0.05, leg_wait=0.05)
        spec = self._make_nvda_put_spread()
        exit_pq = self._make_spread_quote(spec)

        with tempfile.TemporaryDirectory() as tmp:
            db = JournalDB(Path(tmp) / "bag_mod.sqlite3")
            try:
                hub = BrokerHub(mode="live", policy=policy, db=db, offline=False)
                hub._order_poll_interval_sec = 0.01
                gm = self._make_gm(db, hub)
                engine = ExecutionEngine(policy=policy, broker=hub, db=db, guardian_manager=gm)
                trade_id, guard_id = self._seed_open_trade_and_guardian(db, gm, spec)

                live_positions: dict[str, int] = {
                    spec.legs[0].leg_key(): 1,
                    spec.legs[1].leg_key(): -1,
                }
                all_trades: list[SimpleNamespace] = []
                place_calls = {"count": 0}

                class FakeStepModifyIB:
                    def isConnected(self) -> bool:
                        return True

                    def openTrades(self) -> list:
                        return [t for t in all_trades if t.orderStatus.status not in ("Filled", "Cancelled")]

                    def trades(self) -> list:
                        return list(all_trades)

                    def placeOrder(self, contract: object, order: object) -> SimpleNamespace:
                        place_calls["count"] += 1
                        if place_calls["count"] == 1:
                            tr = TestLiveSteppedExitFillReconciliation._make_fake_trade(
                                501, contract, order, status="Submitted", filled=0.0, remaining=1.0, avg_fill=0.0
                            )
                            all_trades.append(tr)
                            return tr
                        # Step 1 modify fills at $2.33 with $1.06 commission across both legs
                        tr = all_trades[0]
                        tr.orderStatus.status = "Filled"
                        tr.orderStatus.filled = 1.0
                        tr.orderStatus.remaining = 0.0
                        tr.orderStatus.avgFillPrice = 2.33
                        tr.fills = TestLiveSteppedExitFillReconciliation._make_leg_commission_fills(0.53)
                        live_positions.clear()
                        return tr

                    def cancelOrder(self, _order: object) -> None:
                        raise AssertionError("cancelOrder should not be called after BAG filled on step 1")

                hub.ib = FakeStepModifyIB()  # type: ignore[assignment]

                async def _qualify(inst: InstrumentSpec) -> InstrumentSpec:
                    return inst

                async def _pos_map() -> dict[str, int]:
                    return dict(live_positions)

                async def _fetch_q(_inst: InstrumentSpec) -> PackageQuote:
                    return exit_pq

                hub.qualify_instrument = _qualify  # type: ignore[method-assign]
                hub.get_positions_map = _pos_map  # type: ignore[method-assign]
                hub.fetch_package_quote = _fetch_q  # type: ignore[method-assign]

                res = asyncio.run(engine.execute_emergency_exit(trade_id, reason="TIER1_PROFIT_LOCK"))
                self.assertTrue(res["ok"], res)
                summary = res["summary"]
                self.assertEqual(summary["bag_filled_qty"], 1)
                self.assertEqual(summary["leg_fills"], [])
                self.assertFalse(summary["fill_price_estimated"])
                self.assertAlmostEqual(summary["effective_exit_fill"], 2.33, places=4)
                self.assertAlmostEqual(summary["total_commission_usd"], 1.06, places=4)
                # Gross = (2.33 - 1.73) * 100 = +60.00; Total comm = 2.04 + 1.06 = 3.10; Net = +56.90
                self.assertAlmostEqual(summary["realized_net_pnl_usd"], 56.90, places=2)
                self.assertEqual(res["trade"]["status"], "CLOSED")
                self.assertAlmostEqual(res["trade"]["avg_exit_fill"], 2.33, places=4)
                self.assertAlmostEqual(res["trade"]["realized_gross_pnl_usd"], 60.00, places=2)
                self.assertTrue(gm.get(guard_id).state.closed)  # type: ignore[union-attr]
            finally:
                db.close()

    def test_live_bag_fills_during_wait_and_cancel_race_and_already_filled_modify(self) -> None:
        policy_wait = self._fast_policy(bag_wait=0.45, leg_wait=0.05)
        policy_race = self._fast_policy(bag_wait=0.02, leg_wait=0.02)
        spec = self._make_nvda_put_spread()
        exit_pq = self._make_spread_quote(spec)

        async def _run_subcases() -> None:
            # Subcase A: Order fills asynchronously DURING wait_for_order_fill after Step 0 (never reaches Step 1)
            with tempfile.TemporaryDirectory() as tmp:
                db = JournalDB(Path(tmp) / "wait_fill.sqlite3")
                try:
                    hub = BrokerHub(mode="live", policy=policy_wait, db=db, offline=False)
                    hub._order_poll_interval_sec = 0.01
                    gm = self._make_gm(db, hub)
                    engine = ExecutionEngine(policy=policy_wait, broker=hub, db=db, guardian_manager=gm)
                    trade_id, _ = self._seed_open_trade_and_guardian(db, gm, spec)
                    live_positions = {spec.legs[0].leg_key(): 1, spec.legs[1].leg_key(): -1}
                    all_trades: list[SimpleNamespace] = []

                    async def _fill_later(tr: SimpleNamespace) -> None:
                        await asyncio.sleep(0.15)
                        tr.orderStatus.status = "Filled"
                        tr.orderStatus.filled = 1.0
                        tr.orderStatus.remaining = 0.0
                        tr.orderStatus.avgFillPrice = 2.35
                        tr.fills = self._make_leg_commission_fills(0.53)
                        live_positions.clear()

                    class FakeAsyncFillIB:
                        def isConnected(self) -> bool:
                            return True

                        def openTrades(self) -> list:
                            return [t for t in all_trades if t.orderStatus.status not in ("Filled", "Cancelled")]

                        def trades(self) -> list:
                            return list(all_trades)

                        def placeOrder(self, contract: object, order: object) -> SimpleNamespace:
                            tr = TestLiveSteppedExitFillReconciliation._make_fake_trade(
                                601, contract, order, status="Submitted", filled=0.0, remaining=1.0, avg_fill=0.0
                            )
                            all_trades.append(tr)
                            asyncio.create_task(_fill_later(tr))
                            return tr

                        def cancelOrder(self, _order: object) -> None:
                            raise AssertionError("Should not cancel an order that filled during wait")

                    hub.ib = FakeAsyncFillIB()  # type: ignore[assignment]
                    hub.qualify_instrument = lambda inst: asyncio.sleep(0, result=inst)  # type: ignore[method-assign]
                    hub.get_positions_map = lambda: asyncio.sleep(0, result=dict(live_positions))  # type: ignore[method-assign]
                    hub.fetch_package_quote = lambda _inst: asyncio.sleep(0, result=exit_pq)  # type: ignore[method-assign]

                    res = await engine.execute_emergency_exit(trade_id, reason="TIER1_PROFIT_LOCK")
                    self.assertTrue(res["ok"], res)
                    self.assertEqual(res["summary"]["bag_filled_qty"], 1)
                    self.assertAlmostEqual(res["summary"]["effective_exit_fill"], 2.35, places=4)
                    self.assertAlmostEqual(res["summary"]["realized_net_pnl_usd"], 58.90, places=2)

                    # Also verify calling modify_limit_order on that already-filled order returns FILLED, not NOT_FOUND
                    mod_after = await hub.modify_limit_order(601, 2.25)
                    self.assertTrue(mod_after["ok"])
                    self.assertEqual(mod_after["status"], "FILLED")
                    self.assertAlmostEqual(mod_after["fill_price"], 2.35, places=4)
                finally:
                    db.close()

            # Subcase B: Cancel-fill race — stays WORKING through all 4 steps, fills right as cancelOrder runs
            with tempfile.TemporaryDirectory() as tmp:
                db = JournalDB(Path(tmp) / "cancel_race.sqlite3")
                try:
                    hub = BrokerHub(mode="live", policy=policy_race, db=db, offline=False)
                    hub._order_poll_interval_sec = 0.01
                    gm = self._make_gm(db, hub)
                    engine = ExecutionEngine(policy=policy_race, broker=hub, db=db, guardian_manager=gm)
                    trade_id, _ = self._seed_open_trade_and_guardian(db, gm, spec)
                    live_positions = {spec.legs[0].leg_key(): 1, spec.legs[1].leg_key(): -1}
                    all_trades: list[SimpleNamespace] = []

                    class FakeCancelRaceIB:
                        def isConnected(self) -> bool:
                            return True

                        def openTrades(self) -> list:
                            return [t for t in all_trades if t.orderStatus.status not in ("Filled", "Cancelled")]

                        def trades(self) -> list:
                            return list(all_trades)

                        def placeOrder(self, contract: object, order: object) -> SimpleNamespace:
                            if not all_trades:
                                tr = TestLiveSteppedExitFillReconciliation._make_fake_trade(
                                    701, contract, order, status="Submitted", filled=0.0, remaining=1.0, avg_fill=0.0
                                )
                                all_trades.append(tr)
                            return all_trades[0]

                        def cancelOrder(self, _order: object) -> None:
                            # Race: order filled at broker before cancel took effect
                            tr = all_trades[0]
                            tr.orderStatus.status = "Filled"
                            tr.orderStatus.filled = 1.0
                            tr.orderStatus.remaining = 0.0
                            tr.orderStatus.avgFillPrice = 2.25
                            tr.fills = TestLiveSteppedExitFillReconciliation._make_leg_commission_fills(0.53)
                            live_positions.clear()

                    hub.ib = FakeCancelRaceIB()  # type: ignore[assignment]
                    hub.qualify_instrument = lambda inst: asyncio.sleep(0, result=inst)  # type: ignore[method-assign]
                    hub.get_positions_map = lambda: asyncio.sleep(0, result=dict(live_positions))  # type: ignore[method-assign]
                    hub.fetch_package_quote = lambda _inst: asyncio.sleep(0, result=exit_pq)  # type: ignore[method-assign]

                    res = await engine.execute_emergency_exit(trade_id, reason="TIER1_PROFIT_LOCK")
                    self.assertTrue(res["ok"], res)
                    self.assertEqual(res["summary"]["bag_filled_qty"], 1)
                    self.assertAlmostEqual(res["summary"]["effective_exit_fill"], 2.25, places=4)
                    self.assertAlmostEqual(res["summary"]["realized_net_pnl_usd"], 48.90, places=2)
                finally:
                    db.close()

        asyncio.run(_run_subcases())

    def test_emergency_exit_unfilled_keeps_open_and_external_close_uses_ref_mid_not_zero(self) -> None:
        policy = self._fast_policy(bag_wait=0.01, leg_wait=0.01)
        spec = self._make_nvda_put_spread()
        exit_pq = self._make_spread_quote(spec)

        async def _run_guards() -> None:
            # Subcase A: Orders never fill and position remains open -> must NOT mark trade/guardian CLOSED
            with tempfile.TemporaryDirectory() as tmp:
                db = JournalDB(Path(tmp) / "unfilled.sqlite3")
                try:
                    hub = BrokerHub(mode="live", policy=policy, db=db, offline=False)
                    hub._order_poll_interval_sec = 0.01
                    gm = self._make_gm(db, hub)
                    engine = ExecutionEngine(policy=policy, broker=hub, db=db, guardian_manager=gm)
                    trade_id, guard_id = self._seed_open_trade_and_guardian(db, gm, spec)
                    live_positions = {spec.legs[0].leg_key(): 1, spec.legs[1].leg_key(): -1}
                    all_trades: list[SimpleNamespace] = []
                    next_oid = {"v": 800}

                    class FakeUnfilledIB:
                        def isConnected(self) -> bool:
                            return True

                        def openTrades(self) -> list:
                            return [t for t in all_trades if t.orderStatus.status not in ("Filled", "Cancelled")]

                        def trades(self) -> list:
                            return list(all_trades)

                        def placeOrder(self, contract: object, order: object) -> SimpleNamespace:
                            oid = int(getattr(order, "orderId", 0) or 0)
                            for tr in all_trades:
                                if int(tr.order.orderId) == oid:
                                    return tr
                            next_oid["v"] += 1
                            tr = TestLiveSteppedExitFillReconciliation._make_fake_trade(
                                next_oid["v"], contract, order, status="Submitted", filled=0.0, remaining=1.0, avg_fill=0.0
                            )
                            all_trades.append(tr)
                            return tr

                        def cancelOrder(self, order: object) -> None:
                            for tr in all_trades:
                                if int(tr.order.orderId) == int(order.orderId):  # type: ignore[attr-defined]
                                    tr.orderStatus.status = "Cancelled"

                    hub.ib = FakeUnfilledIB()  # type: ignore[assignment]
                    hub.qualify_instrument = lambda inst: asyncio.sleep(0, result=inst)  # type: ignore[method-assign]
                    hub.get_positions_map = lambda: asyncio.sleep(0, result=dict(live_positions))  # type: ignore[method-assign]
                    hub.fetch_package_quote = lambda _inst: asyncio.sleep(0, result=exit_pq)  # type: ignore[method-assign]

                    res = await engine.execute_emergency_exit(trade_id, reason="TIER1_PROFIT_LOCK")
                    self.assertFalse(res["ok"])
                    self.assertEqual(res["error"], "EXIT_UNFILLED_POSITION_STILL_OPEN")
                    self.assertEqual(db.get_trade(trade_id)["status"], "OPEN")  # type: ignore[index]
                    self.assertFalse(gm.get(guard_id).state.closed)  # type: ignore[union-attr]
                    alert_cats = [a["category"] for a in db.get_pending_alerts()]
                    self.assertIn("GUARDIAN_EXIT_UNFILLED", alert_cats)
                finally:
                    db.close()

            # Subcase B: Orders cancel without fill, but position vanishes externally -> fallback to ref_mid, NOT $0.00
            with tempfile.TemporaryDirectory() as tmp:
                db = JournalDB(Path(tmp) / "ext_vanish.sqlite3")
                try:
                    hub = BrokerHub(mode="live", policy=policy, db=db, offline=False)
                    hub._order_poll_interval_sec = 0.01
                    gm = self._make_gm(db, hub)
                    engine = ExecutionEngine(policy=policy, broker=hub, db=db, guardian_manager=gm)
                    trade_id, guard_id = self._seed_open_trade_and_guardian(db, gm, spec)
                    live_positions = {spec.legs[0].leg_key(): 1, spec.legs[1].leg_key(): -1}
                    all_trades: list[SimpleNamespace] = []

                    class FakeExternalCloseIB:
                        def isConnected(self) -> bool:
                            return True

                        def openTrades(self) -> list:
                            return [t for t in all_trades if t.orderStatus.status not in ("Filled", "Cancelled")]

                        def trades(self) -> list:
                            return list(all_trades)

                        def placeOrder(self, contract: object, order: object) -> SimpleNamespace:
                            if not all_trades:
                                tr = TestLiveSteppedExitFillReconciliation._make_fake_trade(
                                    901, contract, order, status="Submitted", filled=0.0, remaining=1.0, avg_fill=0.0
                                )
                                all_trades.append(tr)
                            return all_trades[0]

                        def cancelOrder(self, _order: object) -> None:
                            all_trades[0].orderStatus.status = "Cancelled"
                            # Simulate external/manual close clearing position before Path B runs
                            live_positions.clear()

                    hub.ib = FakeExternalCloseIB()  # type: ignore[assignment]
                    hub.qualify_instrument = lambda inst: asyncio.sleep(0, result=inst)  # type: ignore[method-assign]
                    hub.get_positions_map = lambda: asyncio.sleep(0, result=dict(live_positions))  # type: ignore[method-assign]
                    hub.fetch_package_quote = lambda _inst: asyncio.sleep(0, result=exit_pq)  # type: ignore[method-assign]

                    res = await engine.execute_emergency_exit(trade_id, reason="TIER1_PROFIT_LOCK")
                    self.assertTrue(res["ok"], res)
                    self.assertTrue(res["summary"]["fill_price_estimated"])
                    self.assertAlmostEqual(res["summary"]["effective_exit_fill"], exit_pq.mid, places=4)
                    self.assertGreater(res["summary"]["effective_exit_fill"], 0.0)
                    self.assertTrue(gm.get(guard_id).state.closed)  # type: ignore[union-attr]
                    alerts = db.get_pending_alerts()
                    self.assertTrue(any("ESTIMATED" in a["message"] for a in alerts))
                finally:
                    db.close()

        asyncio.run(_run_guards())


if __name__ == "__main__":
    unittest.main()

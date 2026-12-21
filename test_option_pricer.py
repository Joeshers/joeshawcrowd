"""Comprehensive unit, CLI, and Python<->JS parity tests for option_pricer."""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import market_data as md
import option_pricer as op

BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "option_pricer.html"


class TestOptionPricer(unittest.TestCase):
    def test_textbook_bsm_benchmark(self) -> None:
        # Hull benchmark: S=100, K=100, T=1, r=5%, q=0%, sigma=20%
        c = op.bsm_price_and_greeks(100.0, 100.0, 1.0, 0.20, "call", rate=0.05, dividend_yield=0.0)
        p = op.bsm_price_and_greeks(100.0, 100.0, 1.0, 0.20, "put", rate=0.05, dividend_yield=0.0)
        self.assertAlmostEqual(c["price"], 10.45058357, places=7)
        self.assertAlmostEqual(p["price"], 5.57352602, places=7)
        self.assertAlmostEqual(c["delta"] - p["delta"], 1.0, places=10)

    def test_put_call_parity_grid(self) -> None:
        spot = 600.0
        rate = 0.045
        iv = 0.24
        for q in (0.0, 0.02):
            for strike in (520.0, 600.0, 680.0):
                for t_years in (1.0 / op.HOURS_PER_YEAR, 7.0 / 365.0, 1.0):
                    c = op.bsm_price_and_greeks(spot, strike, t_years, iv, "call", rate=rate, dividend_yield=q)
                    p = op.bsm_price_and_greeks(spot, strike, t_years, iv, "put", rate=rate, dividend_yield=q)
                    rhs = spot * math.exp(-q * t_years) - strike * math.exp(-rate * t_years)
                    self.assertAlmostEqual(c["price"] - p["price"], rhs, places=9)

    def test_datetime_parsing_hour_precision_and_dst(self) -> None:
        # Default bare date -> 16:00 in timezone
        dt_bare = op.parse_datetime("2026-11-27", tz="America/New_York")
        self.assertEqual((dt_bare.hour, dt_bare.minute), (16, 0))

        # Hour-precise string
        dt_hr = op.parse_datetime("2026-11-27 11", tz="America/New_York")
        self.assertEqual((dt_hr.hour, dt_hr.minute), (11, 0))

        # Fall-back DST day (2026-11-01): 00:00 EDT -> 2026-11-02 00:00 EST is 25 elapsed hours
        _, _, hrs_fallback, _ = op.compute_time_to_expiry(
            "2026-11-02 00:00", "2026-11-01 00:00", tz="America/New_York"
        )
        self.assertAlmostEqual(hrs_fallback, 25.0, places=9)

        _, _, hrs_fallback_16, _ = op.compute_time_to_expiry(
            "2026-11-01 16:00", "2026-11-01 00:00", tz="America/New_York"
        )
        self.assertAlmostEqual(hrs_fallback_16, 17.0, places=9)

        # Spring-forward DST day (2026-03-08): 00:00 EST -> 2026-03-09 00:00 EDT is 23 elapsed hours
        _, _, hrs_spring, _ = op.compute_time_to_expiry(
            "2026-03-09 00:00", "2026-03-08 00:00", tz="America/New_York"
        )
        self.assertAlmostEqual(hrs_spring, 23.0, places=9)

        # Cross-timezone equivalence: 2026-11-23 10:00 EST == 2026-11-23 23:00 Asia/Shanghai
        # 2026-11-27 16:00 EST == 2026-11-28 05:00 Asia/Shanghai
        q_ny = op.price_option(
            600, 600, "22%", expiry="2026-11-27 16:00", valuation_time="2026-11-23 10:00", tz="America/New_York"
        )
        q_sh = op.price_option(
            600, 600, "22%", expiry="2026-11-28 05:00", valuation_time="2026-11-23 23:00", tz="Asia/Shanghai"
        )
        self.assertAlmostEqual(q_ny.hours_to_expiry, 102.0, places=9)
        self.assertAlmostEqual(q_ny.hours_to_expiry, q_sh.hours_to_expiry, places=9)
        self.assertAlmostEqual(q_ny.fair_value, q_sh.fair_value, places=10)

    def test_edge_cases_and_iv_parsing(self) -> None:
        # Expired option -> intrinsic only, time value = 0
        q_exp = op.price_option(
            605, 600, "22%", expiry="2026-11-23 10:00", valuation_time="2026-11-23 12:00", option_type="call"
        )
        self.assertTrue(q_exp.is_expired)
        self.assertEqual(q_exp.hours_to_expiry, 0.0)
        self.assertAlmostEqual(q_exp.fair_value, 5.0, places=10)
        self.assertAlmostEqual(q_exp.time_value, 0.0, places=10)
        self.assertEqual(q_exp.delta, 1.0)
        self.assertEqual(q_exp.theta_per_hour, 0.0)

        # Zero IV deterministic valuation
        q_zero_iv = op.price_option(105, 100, 0.0, hours_to_expiry=8760.0, option_type="call", rate=0.05, dividend_yield=0.0)
        expected = 105.0 - 100.0 * math.exp(-0.05)
        self.assertAlmostEqual(q_zero_iv.fair_value, expected, places=9)

        # 1-hour expiry sanity
        q_1h = op.price_option(600, 600, "22%", hours_to_expiry=1.0, option_type="call")
        self.assertAlmostEqual(q_1h.t_years, 1.0 / 8760.0, places=12)
        self.assertGreater(q_1h.fair_value, 0.4)
        self.assertLess(q_1h.fair_value, 1.0)

        # IV parsing rules
        self.assertAlmostEqual(op.parse_iv("25%"), 0.25, places=12)
        self.assertAlmostEqual(op.parse_iv(0.25), 0.25, places=12)
        self.assertAlmostEqual(op.parse_iv("6.5", allow_high_iv=True), 6.5, places=12)
        with self.assertRaises(ValueError):
            op.parse_iv("25")
        with self.assertRaises(ValueError):
            op.parse_iv("-5%")

    def test_bsm_greeks_finite_differences(self) -> None:
        s, k, t, iv, r, q = 605.0, 600.0, 30.0 / 365.0, 0.24, 0.045, 0.015
        for opt in ("call", "put"):
            g = op.bsm_price_and_greeks(s, k, t, iv, opt, rate=r, dividend_yield=q)
            ds = 1e-3
            p_up = op.bsm_price_and_greeks(s + ds, k, t, iv, opt, rate=r, dividend_yield=q)["price"]
            p_dn = op.bsm_price_and_greeks(s - ds, k, t, iv, opt, rate=r, dividend_yield=q)["price"]
            fd_delta = (p_up - p_dn) / (2.0 * ds)
            fd_gamma = (p_up - 2.0 * g["price"] + p_dn) / (ds * ds)
            self.assertAlmostEqual(g["delta"], fd_delta, places=6)
            self.assertAlmostEqual(g["gamma"], fd_gamma, places=5)

            div_step = 1e-5
            v_up = op.bsm_price_and_greeks(s, k, t, iv + div_step, opt, rate=r, dividend_yield=q)["price"]
            v_dn = op.bsm_price_and_greeks(s, k, t, iv - div_step, opt, rate=r, dividend_yield=q)["price"]
            fd_vega = ((v_up - v_dn) / (2.0 * div_step)) * 0.01
            self.assertAlmostEqual(g["vega"], fd_vega, places=6)

            dr = 1e-5
            r_up = op.bsm_price_and_greeks(s, k, t, iv, opt, rate=r + dr, dividend_yield=q)["price"]
            r_dn = op.bsm_price_and_greeks(s, k, t, iv, opt, rate=r - dr, dividend_yield=q)["price"]
            fd_rho = ((r_up - r_dn) / (2.0 * dr)) * 0.01
            self.assertAlmostEqual(g["rho"], fd_rho, places=6)

            dt = 1e-5
            t_up = op.bsm_price_and_greeks(s, k, t + dt, iv, opt, rate=r, dividend_yield=q)["price"]
            t_dn = op.bsm_price_and_greeks(s, k, t - dt, iv, opt, rate=r, dividend_yield=q)["price"]
            fd_theta_ann = -(t_up - t_dn) / (2.0 * dt)
            self.assertAlmostEqual(g["theta_per_day"], fd_theta_ann / 365.0, places=6)
            self.assertAlmostEqual(g["theta_per_hour"], fd_theta_ann / op.HOURS_PER_YEAR, places=7)

    def test_american_crr_bounds_and_greeks(self) -> None:
        # Non-dividend American Call == European Call (within tiny discretization tolerance)
        euro_call = op.bsm_price_and_greeks(105.0, 100.0, 0.5, 0.25, "call", rate=0.05, dividend_yield=0.0)
        amer_call = op.crr_american_price_and_greeks(105.0, 100.0, 0.5, 0.25, "call", rate=0.05, dividend_yield=0.0, steps=400)
        self.assertAlmostEqual(amer_call["price"], euro_call["price"], delta=0.01)

        # Deep ITM American Put must have strictly positive early exercise premium
        euro_put = op.bsm_price_and_greeks(80.0, 100.0, 1.0, 0.20, "put", rate=0.05, dividend_yield=0.0)
        amer_put = op.crr_american_price_and_greeks(80.0, 100.0, 1.0, 0.20, "put", rate=0.05, dividend_yield=0.0, steps=400)
        self.assertGreater(amer_put["price"], euro_put["price"] + 0.5)
        self.assertGreaterEqual(amer_put["price"], 20.0 - 1e-12)

        # CRR Greeks vs smooth finite differences on ATM option
        s, k, t, iv, r = 100.0, 100.0, 0.5, 0.25, 0.05
        g = op.crr_american_price_and_greeks(s, k, t, iv, "put", rate=r, dividend_yield=0.0, steps=400)
        ds = 1.0
        p_up = op.crr_american_price_and_greeks(s + ds, k, t, iv, "put", rate=r, dividend_yield=0.0, steps=400)["price"]
        p_dn = op.crr_american_price_and_greeks(s - ds, k, t, iv, "put", rate=r, dividend_yield=0.0, steps=400)["price"]
        fd_delta = (p_up - p_dn) / (2.0 * ds)
        self.assertAlmostEqual(g["delta"], fd_delta, delta=0.02)
        self.assertGreater(g["gamma"], 0.0)
        self.assertLess(g["theta_per_hour"], 0.0)
        self.assertGreater(g["vega"], 0.0)
        self.assertLess(g["rho"], 0.0)

    def test_implied_volatility_round_trip_and_bounds(self) -> None:
        for mdl in ("bsm", "american"):
            for opt in ("call", "put"):
                for target_iv in (0.12, 0.28, 0.75):
                    px = (
                        op.bsm_price_and_greeks(600.0, 590.0, 10.0 / 365.0, target_iv, opt, rate=0.045)["price"]
                        if mdl == "bsm"
                        else op.crr_american_price_and_greeks(600.0, 590.0, 10.0 / 365.0, target_iv, opt, rate=0.045, steps=200)["price"]
                    )
                    solved = op.implied_volatility(px, 600.0, 590.0, 10.0 / 365.0, opt, rate=0.045, model=mdl, crr_steps=200)
                    self.assertAlmostEqual(solved, target_iv, places=6)

        # Arbitrage bound errors
        with self.assertRaises(ValueError):
            op.implied_volatility(4.0, 105.0, 100.0, 0.5, "call", rate=0.05)  # below intrinsic/lower bound
        with self.assertRaises(ValueError):
            op.implied_volatility(110.0, 105.0, 100.0, 0.5, "call", rate=0.05)  # above spot
        with self.assertRaises(ValueError):
            op.implied_volatility(5.0, 105.0, 100.0, 0.0, "call", rate=0.05)  # expired

    def test_cli_execution_and_html_js_syntax(self) -> None:
        cmd1 = [
            sys.executable,
            str(BASE_DIR / "option_pricer.py"),
            "--spot", "600",
            "--strike", "600",
            "--iv", "22%",
            "--expiry", "2026-11-27 16",
            "--now", "2026-11-23 10",
            "--json",
        ]
        res1 = subprocess.run(cmd1, capture_output=True, text=True, check=True, encoding="utf-8")
        data = json.loads(res1.stdout)
        self.assertAlmostEqual(data["quotes"]["call"]["hours_to_expiry"], 102.0, places=6)
        self.assertAlmostEqual(data["quotes"]["call"]["fair_value"] + data["quotes"]["put"]["fair_value"], data["straddle"]["fair_value"], places=9)

        cmd2 = [
            sys.executable,
            str(BASE_DIR / "option_pricer.py"),
            "--spot", "600",
            "--strike", "600",
            "--iv", "22%",
            "--hours", "6",
            "--type", "call",
            "--market-price", "2.0",
            "--decay",
        ]
        res2 = subprocess.run(cmd2, capture_output=True, text=True, check=True, encoding="utf-8")
        self.assertIn("6.00", res2.stdout)
        self.assertIn("反推 IV", res2.stdout)

        # Validate syntax of the full <script> block in option_pricer.html via node --check
        html_text = HTML_PATH.read_text(encoding="utf-8")
        m = re.search(r"<script>(.*)</script>", html_text, re.S)
        self.assertIsNotNone(m)
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(m.group(1))
            tmp_js = Path(tf.name)
        try:
            chk = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, msg=chk.stderr)
        finally:
            tmp_js.unlink(missing_ok=True)

    def test_python_js_numerical_parity(self) -> None:
        html_text = HTML_PATH.read_text(encoding="utf-8")
        m = re.search(
            r"// === PRICER_ENGINE_START ===(.*?)// === PRICER_ENGINE_END ===",
            html_text,
            re.S,
        )
        self.assertIsNotNone(m, "PRICER_ENGINE markers not found in option_pricer.html")
        engine_js = m.group(1)

        bsm_cases = [
            {"spot": 100.0, "strike": 100.0, "tYears": 1.0, "iv": 0.20, "optionType": "call", "rate": 0.05, "dividendYield": 0.0},
            {"spot": 100.0, "strike": 100.0, "tYears": 1.0, "iv": 0.20, "optionType": "put", "rate": 0.05, "dividendYield": 0.0},
            {"spot": 600.0, "strike": 620.0, "tYears": 1.0 / 8760.0, "iv": 0.35, "optionType": "call", "rate": 0.045, "dividendYield": 0.015},
            {"spot": 600.0, "strike": 580.0, "tYears": 102.0 / 8760.0, "iv": 0.22, "optionType": "put", "rate": 0.045, "dividendYield": 0.0},
            {"spot": 105.0, "strike": 100.0, "tYears": 0.5, "iv": 0.0, "optionType": "call", "rate": 0.05, "dividendYield": 0.0},
            {"spot": 105.0, "strike": 100.0, "tYears": 0.0, "iv": 0.22, "optionType": "call", "rate": 0.05, "dividendYield": 0.0},
        ]
        crr_cases = [
            {"spot": 80.0, "strike": 100.0, "tYears": 1.0, "iv": 0.20, "optionType": "put", "rate": 0.05, "dividendYield": 0.0, "steps": 200},
            {"spot": 600.0, "strike": 600.0, "tYears": 102.0 / 8760.0, "iv": 0.22, "optionType": "call", "rate": 0.045, "dividendYield": 0.0, "steps": 200},
            {"spot": 600.0, "strike": 610.0, "tYears": 30.0 / 365.0, "iv": 0.28, "optionType": "put", "rate": 0.045, "dividendYield": 0.02, "steps": 200},
        ]
        iv_cases = [
            {"spot": 600.0, "strike": 600.0, "tYears": 102.0 / 8760.0, "iv": 0.22, "optionType": "call", "rate": 0.045, "dividendYield": 0.0, "model": "bsm"},
            {"spot": 600.0, "strike": 615.0, "tYears": 14.0 / 365.0, "iv": 0.31, "optionType": "put", "rate": 0.045, "dividendYield": 0.01, "model": "bsm"},
            {"spot": 80.0, "strike": 100.0, "tYears": 1.0, "iv": 0.24, "optionType": "put", "rate": 0.05, "dividendYield": 0.0, "model": "american"},
        ]
        for ic in iv_cases:
            if ic["model"] == "bsm":
                ic["marketPrice"] = op.bsm_price_and_greeks(
                    ic["spot"], ic["strike"], ic["tYears"], ic["iv"], ic["optionType"], ic["rate"], ic["dividendYield"]
                )["price"]
            else:
                ic["marketPrice"] = op.crr_american_price_and_greeks(
                    ic["spot"], ic["strike"], ic["tYears"], ic["iv"], ic["optionType"], ic["rate"], ic["dividendYield"], steps=200
                )["price"]

        tz_cases = [
            {"year": 2026, "month": 3, "day": 8, "hour": 0, "minute": 0, "tz": "America/New_York"},
            {"year": 2026, "month": 3, "day": 9, "hour": 0, "minute": 0, "tz": "America/New_York"},
            {"year": 2026, "month": 11, "day": 1, "hour": 0, "minute": 0, "tz": "America/New_York"},
            {"year": 2026, "month": 11, "day": 1, "hour": 16, "minute": 0, "tz": "America/New_York"},
            {"year": 2026, "month": 11, "day": 23, "hour": 23, "minute": 0, "tz": "Asia/Shanghai"},
            {"year": 2026, "month": 11, "day": 27, "hour": 16, "minute": 0, "tz": "UTC"},
        ]

        payload_in = json.dumps({
            "bsm": bsm_cases,
            "crr": crr_cases,
            "iv": iv_cases,
            "tz": tz_cases,
        })

        runner = (
            engine_js
            + "\nconst input = JSON.parse(" + json.dumps(payload_in) + ");\n"
            + "const out = {\n"
            + "  bsm: input.bsm.map(c => bsmPriceAndGreeks(c.spot, c.strike, c.tYears, c.iv, c.optionType, c.rate, c.dividendYield)),\n"
            + "  crr: input.crr.map(c => crrAmericanPriceAndGreeks(c.spot, c.strike, c.tYears, c.iv, c.optionType, c.rate, c.dividendYield, c.steps)),\n"
            + "  iv: input.iv.map(c => impliedVolatility(c.marketPrice, c.spot, c.strike, c.tYears, c.optionType, c.rate, c.dividendYield, c.model, 200)),\n"
            + "  tz: input.tz.map(c => zonedDateTimeToUtcMs(c.year, c.month, c.day, c.hour, c.minute, c.tz))\n"
            + "};\n"
            + "console.log(JSON.stringify(out));\n"
        )
        res = subprocess.run(["node", "-e", runner], capture_output=True, text=True, check=True, encoding="utf-8")
        js_out = json.loads(res.stdout)

        greek_keys = ("price", "delta", "gamma", "vega", "theta_annual", "theta_per_day", "theta_per_hour", "rho", "prob_itm")

        for case, js_res in zip(bsm_cases, js_out["bsm"]):
            py_res = op.bsm_price_and_greeks(
                case["spot"], case["strike"], case["tYears"], case["iv"], case["optionType"], case["rate"], case["dividendYield"]
            )
            for key in greek_keys:
                self.assertAlmostEqual(js_res[key], py_res[key], delta=1e-9, msg=f"BSM {key} mismatch on {case}")

        for case, js_res in zip(crr_cases, js_out["crr"]):
            py_res = op.crr_american_price_and_greeks(
                case["spot"], case["strike"], case["tYears"], case["iv"], case["optionType"], case["rate"], case["dividendYield"], steps=case["steps"]
            )
            for key in greek_keys:
                self.assertAlmostEqual(js_res[key], py_res[key], delta=1e-6, msg=f"CRR {key} mismatch on {case}")

        for case, js_iv in zip(iv_cases, js_out["iv"]):
            py_iv = op.implied_volatility(
                case["marketPrice"], case["spot"], case["strike"], case["tYears"], case["optionType"], case["rate"], case["dividendYield"], model=case["model"], crr_steps=200
            )
            self.assertAlmostEqual(js_iv, py_iv, delta=1e-7, msg=f"IV mismatch on {case}")

        for case, js_ms in zip(tz_cases, js_out["tz"]):
            py_dt = datetime(
                case["year"], case["month"], case["day"], case["hour"], case["minute"], tzinfo=ZoneInfo(case["tz"])
            )
            py_ms = int(round(py_dt.astimezone(timezone.utc).timestamp() * 1000))
            self.assertEqual(js_ms, py_ms, msg=f"Timezone ms mismatch on {case}")

    def test_rate_compounding_conversions(self) -> None:
        self.assertAlmostEqual(md.sofr_to_continuous(0.0391), 365.0 * math.log(1.0 + 0.0391 / 360.0), places=12)
        self.assertAlmostEqual(md.bey_to_continuous(0.0434), 2.0 * math.log(1.0 + 0.0434 / 2.0), places=12)
        self.assertAlmostEqual(
            md.tbill_discount_to_continuous(0.04122, 91),
            -(365.0 / 91.0) * math.log(1.0 - 0.04122 * (91.0 / 360.0)),
            places=12,
        )
        with self.assertRaises(ValueError):
            md.tbill_discount_to_continuous(4.0, 91)

    def test_yield_curve_interpolation_and_js_parity(self) -> None:
        pts = md._STATIC_CURVE_FALLBACK["points"]
        test_t = [0.0, 0.5 / 365.0, 1.0 / 365.0, 15.0 / 365.0, 30.0 / 365.0, 60.0 / 365.0, 91.0 / 365.0, 270.0 / 365.0, 1.0, 2.0]

        # Check clamping & monotonicity
        r0 = md.interpolate_risk_free_rate(pts, 0.0)
        r_1d = md.interpolate_risk_free_rate(pts, 1.0 / 365.0)
        self.assertAlmostEqual(r0["continuous_rate"], r_1d["continuous_rate"], places=12)

        r_mid = md.interpolate_risk_free_rate(pts, 15.5 / 365.0)
        self.assertGreater(r_mid["continuous_rate"], r_1d["continuous_rate"])
        self.assertLess(r_mid["continuous_rate"], md.interpolate_risk_free_rate(pts, 30.0 / 365.0)["continuous_rate"])

        r_1y = md.interpolate_risk_free_rate(pts, 1.0)
        r_2y = md.interpolate_risk_free_rate(pts, 2.0)
        self.assertAlmostEqual(r_2y["continuous_rate"], r_1y["continuous_rate"], places=12)

        # Verify Python <-> JS interpolateYieldCurve parity
        html_text = HTML_PATH.read_text(encoding="utf-8")
        m = re.search(r"// === PRICER_ENGINE_START ===(.*?)// === PRICER_ENGINE_END ===", html_text, re.S)
        self.assertIsNotNone(m)
        runner = (
            m.group(1)
            + "\nconst pts = " + json.dumps(pts) + ";\n"
            + "const ts = " + json.dumps(test_t) + ";\n"
            + "console.log(JSON.stringify(ts.map(t => interpolateYieldCurve(pts, t))));\n"
        )
        res = subprocess.run(["node", "-e", runner], capture_output=True, text=True, check=True, encoding="utf-8")
        js_rows = json.loads(res.stdout)
        for t_val, js_row in zip(test_t, js_rows):
            py_row = md.interpolate_risk_free_rate(pts, t_val)
            self.assertAlmostEqual(js_row["continuous_rate"], py_row["continuous_rate"], delta=1e-12)
            self.assertAlmostEqual(js_row["nominal_yield"], py_row["nominal_yield"], delta=1e-12)
            self.assertEqual(js_row["matched_tenor_desc"], py_row["matched_tenor_desc"])

    def test_ttm_dividend_and_quarterly_drift_guard(self) -> None:
        # Normal 4 quarterly QQQ dividends
        divs_4 = [
            (date(2025, 12, 22), 0.794),
            (date(2026, 3, 23), 0.733),
            (date(2026, 6, 22), 0.813),
            (date(2026, 9, 21), 0.751),
        ]
        res4 = md.compute_ttm_dividends(divs_4, date(2026, 11, 20))
        self.assertEqual(res4["payment_count"], 4)
        self.assertEqual(res4["frequency"], "quarterly")
        self.assertAlmostEqual(res4["ttm_cash"], 3.091, places=6)

        # 5 quarterly dividends inside 365 days due to calendar drift -> guard keeps last 4
        divs_5 = [(date(2025, 11, 25), 0.700)] + divs_4
        res5 = md.compute_ttm_dividends(divs_5, date(2026, 11, 20))
        self.assertEqual(res5["payment_count"], 4)
        self.assertAlmostEqual(res5["ttm_cash"], 3.091, places=6)

        # Zero dividends
        res0 = md.compute_ttm_dividends([], date(2026, 11, 20))
        self.assertEqual(res0["payment_count"], 0)
        self.assertEqual(res0["ttm_cash"], 0.0)
        self.assertEqual(res0["frequency"], "none")

        # QQQ ex-div date schedule across Q1-Q4
        self.assertEqual(md.estimate_qqq_next_ex_div(date(2026, 11, 22)), date(2026, 12, 21))
        self.assertEqual(md.estimate_qqq_next_ex_div(date(2026, 12, 21)), date(2027, 3, 22))
        self.assertEqual(md.estimate_qqq_next_ex_div(date(2026, 3, 20)), date(2026, 3, 23))

    def test_market_data_cache_and_fallback(self) -> None:
        sample_curve = {
            "source": "FRED (Mock)",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "as_of": "2026-11-19",
            "points": md._STATIC_CURVE_FALLBACK["points"],
        }
        sample_eq = {
            "symbol": "QQQ",
            "source": "Yahoo (Mock)",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "spot": 608.45,
            "spot_date": "2026-11-20",
            "ttm_cash_dividend": 3.091,
            "ttm_dividend_yield": 3.091 / 608.45,
            "continuous_dividend_yield": math.log(1.0 + 3.091 / 608.45),
            "dividend_frequency": "quarterly",
            "payment_count": 4,
            "recent_payments": [],
            "next_ex_div_date": "2026-12-21",
            "next_ex_div_estimated": True,
            "reported_yield": 0.0045,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "rates.json"

            # 1. Live fetch populates cache
            with (
                mock.patch.object(md, "fetch_us_risk_free_curve", return_value=sample_curve) as m_curve,
                mock.patch.object(md, "fetch_equity_dividend_data", return_value=sample_eq) as m_eq,
            ):
                d1 = md.sync_market_data("QQQ", cache_path=cache_file)
                self.assertFalse(d1["from_cache"])
                self.assertFalse(d1["stale"])
                self.assertEqual(m_curve.call_count, 1)
                self.assertEqual(m_eq.call_count, 1)

            # 2. Second call hits fresh cache without network calls
            with (
                mock.patch.object(md, "fetch_us_risk_free_curve", side_effect=RuntimeError("offline")),
                mock.patch.object(md, "fetch_equity_dividend_data", side_effect=RuntimeError("offline")),
            ):
                d2 = md.sync_market_data("QQQ", cache_path=cache_file)
                self.assertTrue(d2["from_cache"])
                self.assertFalse(d2["stale"])
                self.assertAlmostEqual(d2["equity"]["spot"], 608.45, places=4)

                # 3. Force refresh while offline falls back cleanly to stale cache with warnings
                d3 = md.sync_market_data("QQQ", force_refresh=True, cache_path=cache_file)
                self.assertTrue(d3["stale"])
                self.assertEqual(len(d3["warnings"]), 2)
                self.assertAlmostEqual(d3["equity"]["ttm_cash_dividend"], 3.091, places=4)

            # 4. FRED failure falls back to ^IRX inside fetch_us_risk_free_curve
            irx_curve = {
                "source": "Yahoo Finance (^IRX)",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "as_of": "2026-11-20",
                "points": [
                    {
                        "series_id": "^IRX",
                        "label": "3M T-Bill (^IRX)",
                        "tenor_days": 91,
                        "tenor_years": 91.0 / 365.0,
                        "nominal_yield": 0.04122,
                        "continuous_rate": md.tbill_discount_to_continuous(0.04122, 91),
                        "as_of": "2026-11-20",
                    }
                ],
            }
            with (
                mock.patch.object(md, "fetch_fred_series", side_effect=RuntimeError("fred down")),
                mock.patch.object(md, "_fetch_irx_fallback", return_value=irx_curve),
            ):
                fb_curve = md.fetch_us_risk_free_curve()
                self.assertEqual(fb_curve["source"], "Yahoo Finance (^IRX)")
                self.assertEqual(len(fb_curve["points"]), 1)

    def test_http_server_market_data_api(self) -> None:
        mock_payload = {
            "symbol": "QQQ",
            "synced_at": datetime.now(timezone.utc).isoformat(),
            "from_cache": False,
            "stale": False,
            "warnings": [],
            "risk_free_curve": md._STATIC_CURVE_FALLBACK,
            "equity": md._static_equity_fallback("QQQ"),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "rates.json"
            with mock.patch.object(op, "sync_market_data", return_value=mock_payload):
                srv = op.create_pricer_http_server("127.0.0.1", 0, cache_path=cache_file)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r_html:
                        self.assertEqual(r_html.status, 200)
                        body = r_html.read().decode("utf-8")
                        self.assertIn("期权本身价值定价器", body)

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/market-data?symbol=QQQ&force=1", timeout=5) as r_api:
                        self.assertEqual(r_api.status, 200)
                        data = json.loads(r_api.read().decode("utf-8"))
                        self.assertEqual(data["symbol"], "QQQ")
                        self.assertAlmostEqual(data["equity"]["spot"], 608.45, places=4)
                        self.assertEqual(len(data["risk_free_curve"]["points"]), 5)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    t.join(timeout=2)

    def test_cli_sync_and_sync_only_with_temp_cache(self) -> None:
        mock_payload = {
            "symbol": "QQQ",
            "synced_at": datetime.now(timezone.utc).isoformat(),
            "from_cache": True,
            "stale": False,
            "warnings": [],
            "risk_free_curve": md._STATIC_CURVE_FALLBACK,
            "equity": md._static_equity_fallback("QQQ"),
        }
        with mock.patch.object(op, "sync_market_data", return_value=mock_payload):
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc1 = op.main(["--sync-only", "--symbol", "QQQ", "--json"])
            self.assertEqual(rc1, 0)
            sync_json = json.loads(buf1.getvalue())
            self.assertEqual(sync_json["symbol"], "QQQ")
            self.assertEqual(len(sync_json["risk_free_curve"]["points"]), 5)

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = op.main([
                    "--sync",
                    "--symbol", "QQQ",
                    "--iv", "22%",
                    "--expiry", "2026-11-27 16",
                    "--now", "2026-11-23 10",
                    "--json",
                ])
            self.assertEqual(rc2, 0)
            priced = json.loads(buf2.getvalue())
            self.assertAlmostEqual(priced["quotes"]["call"]["spot"], 608.45, places=4)
            self.assertIsNotNone(priced["market_sync"]["ex_div_notice"])
            expected_r = md.interpolate_risk_free_rate(
                md._STATIC_CURVE_FALLBACK["points"],
                102.0 / op.HOURS_PER_YEAR,
            )["continuous_rate"]
            self.assertAlmostEqual(priced["quotes"]["call"]["rate"], expected_r, places=8)


if __name__ == "__main__":
    unittest.main()

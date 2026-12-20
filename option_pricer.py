"""Option Pricer supporting IV, hour-precise expiration, and spot price.

Matches the workspace pricing conventions (r=4.5%, q=0%, US/Eastern market close 16:00,
calendar time t_years = hours / 8760) and provides both Black-Scholes-Merton (European)
and Cox-Ross-Rubinstein binomial tree (American) valuation, Greeks, IV inversion,
hourly time-decay schedules, and an interactive CLI / Web UI launcher.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import webbrowser
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from market_data import (
    DEFAULT_CACHE_PATH,
    get_benchmark_rate,
    interpolate_risk_free_rate,
    sync_market_data,
)

DEFAULT_RISK_FREE_RATE = 0.045
DEFAULT_DIVIDEND_YIELD = 0.0
DEFAULT_MULTIPLIER = 100.0
DEFAULT_TZ = "America/New_York"
HOURS_PER_YEAR = 365.0 * 24.0
ATM_THRESHOLD_RATIO = 0.0025

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False


@dataclass(frozen=True)
class OptionQuote:
    """Complete valuation breakdown, Greeks, and metadata for a single option contract."""

    option_type: str
    model: str
    spot: float
    strike: float
    iv: float
    rate: float
    dividend_yield: float
    multiplier: float
    valuation_time: datetime
    expiry_time: datetime
    timezone: str
    hours_to_expiry: float
    days_to_expiry: float
    t_years: float
    is_expired: bool
    fair_value: float
    intrinsic_value: float
    time_value: float
    contract_value: float
    moneyness: str
    breakeven: float
    expected_move_1sd: float
    prob_itm: float
    delta: float
    gamma: float
    theta_per_day: float
    theta_per_hour: float
    vega: float
    rho: float
    european_value: float
    american_value: float
    early_exercise_premium: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize quote to a JSON-friendly dictionary."""
        data = asdict(self)
        data["valuation_time"] = self.valuation_time.isoformat()
        data["expiry_time"] = self.expiry_time.isoformat()
        return data


def _get_zoneinfo(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone: '{tz}'") from exc


def parse_datetime(dt_value: str | datetime, tz: str = DEFAULT_TZ) -> datetime:
    """Parse a date/datetime string or datetime object into an aware datetime in `tz`.

    Supported string formats:
    - 'YYYY-MM-DD' (defaults to 16:00 market close)
    - 'YYYY-MM-DD HH', 'YYYY-MM-DDTHH'
    - 'YYYY-MM-DD HH:MM', 'YYYY-MM-DDTHH:MM'
    - 'YYYY-MM-DD HH:MM:SS', 'YYYY-MM-DDTHH:MM:SS'
    - Full ISO-8601 strings with offset or 'Z'
    """
    tz_info = _get_zoneinfo(tz)
    if isinstance(dt_value, datetime):
        if dt_value.tzinfo is None:
            return dt_value.replace(tzinfo=tz_info)
        return dt_value.astimezone(tz_info)

    if not isinstance(dt_value, str):
        raise ValueError(f"Expected datetime or string, got {type(dt_value).__name__}")

    raw = dt_value.strip()
    if not raw:
        raise ValueError("Datetime string cannot be empty.")

    # Handle bare date explicitly before fromisoformat so it defaults to 16:00 rather than 00:00.
    if len(raw) == 10:
        try:
            d = datetime.strptime(raw, "%Y-%m-%d")
            return d.replace(hour=16, minute=0, second=0, tzinfo=tz_info)
        except ValueError:
            pass

    for fmt in (
        "%Y-%m-%d %H",
        "%Y-%m-%dT%H",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            parsed = datetime.strptime(raw, fmt)
            return parsed.replace(tzinfo=tz_info)
        except ValueError:
            continue

    try:
        iso_dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid datetime format '{dt_value}'. Expected 'YYYY-MM-DD HH', "
            "'YYYY-MM-DD HH:MM', 'YYYY-MM-DD', or ISO-8601."
        ) from exc

    if iso_dt.tzinfo is None:
        return iso_dt.replace(tzinfo=tz_info)
    return iso_dt.astimezone(tz_info)


def parse_iv(raw: str | float | int, *, allow_high_iv: bool = False) -> float:
    """Parse implied volatility from percentage string ('22%') or decimal (0.22)."""
    if isinstance(raw, bool):
        raise ValueError("IV cannot be a boolean.")

    has_percent = False
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError("IV string cannot be empty.")
        if s.endswith("%"):
            has_percent = True
            s = s[:-1].strip()
        try:
            val = float(s)
        except ValueError as exc:
            raise ValueError(f"Invalid IV value: '{raw}'") from exc
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise ValueError(f"Unsupported IV type: {type(raw).__name__}")

    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"IV must be a finite non-negative number, got '{raw}'.")

    if has_percent:
        return val / 100.0

    if val > 5.0 and not allow_high_iv:
        raise ValueError(
            f"IV value '{raw}' has no '%' suffix and exceeds 5.0 (500%). "
            f"Use '{raw}%' for percentage or '{val / 100.0:.4g}' for decimal, "
            "or pass allow_high_iv=True."
        )
    return val


def parse_rate_input(raw: str | float | int) -> float:
    """Parse interest rate or dividend yield from decimal ('0.045') or percent ('4.5%')."""
    if isinstance(raw, bool):
        raise ValueError("Rate cannot be a boolean.")
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError("Rate string cannot be empty.")
        if s.endswith("%"):
            val = float(s[:-1].strip()) / 100.0
        else:
            val = float(s)
    else:
        val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Rate must be finite, got '{raw}'.")
    return val


def compute_time_to_expiry(
    expiry: str | datetime | None,
    valuation_time: str | datetime | None = None,
    *,
    hours_to_expiry: float | None = None,
    tz: str = DEFAULT_TZ,
) -> tuple[datetime, datetime, float, float]:
    """Compute valuation datetime, expiry datetime, remaining hours, and calendar t_years.

    Always converts to UTC before subtracting or adding hours so DST transitions yield exact
    elapsed physical hours.
    """
    tz_info = _get_zoneinfo(tz)
    val_dt = datetime.now(tz_info) if valuation_time is None else parse_datetime(valuation_time, tz=tz)

    if hours_to_expiry is not None:
        if not math.isfinite(hours_to_expiry) or hours_to_expiry < 0.0:
            raise ValueError(f"hours_to_expiry must be finite and >= 0, got {hours_to_expiry}.")
        exp_utc = val_dt.astimezone(timezone.utc) + timedelta(hours=float(hours_to_expiry))
        exp_dt = exp_utc.astimezone(tz_info)
    else:
        if expiry is None:
            raise ValueError("Either 'expiry' or 'hours_to_expiry' must be provided.")
        exp_dt = parse_datetime(expiry, tz=tz)

    diff_secs = max(
        (exp_dt.astimezone(timezone.utc) - val_dt.astimezone(timezone.utc)).total_seconds(),
        0.0,
    )
    hours_remaining = diff_secs / 3600.0
    t_years = hours_remaining / HOURS_PER_YEAR
    return val_dt, exp_dt, hours_remaining, t_years


def _validate_pricing_inputs(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str,
    rate: float,
    dividend_yield: float,
) -> str:
    opt = option_type.strip().lower()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")
    for name, val in (
        ("spot", spot),
        ("strike", strike),
        ("t_years", t_years),
        ("iv", iv),
        ("rate", rate),
        ("dividend_yield", dividend_yield),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}.")
    if spot <= 0.0:
        raise ValueError(f"spot must be > 0, got {spot}.")
    if strike <= 0.0:
        raise ValueError(f"strike must be > 0, got {strike}.")
    if t_years < 0.0:
        raise ValueError(f"t_years must be >= 0, got {t_years}.")
    if iv < 0.0:
        raise ValueError(f"iv must be >= 0, got {iv}.")
    return opt


def _expired_greeks(spot: float, strike: float, opt: str) -> dict[str, float]:
    if opt == "call":
        price = max(spot - strike, 0.0)
        if spot > strike:
            delta, prob_itm = 1.0, 1.0
        elif spot == strike:
            delta, prob_itm = 0.5, 0.5
        else:
            delta, prob_itm = 0.0, 0.0
    else:
        price = max(strike - spot, 0.0)
        if spot < strike:
            delta, prob_itm = -1.0, 1.0
        elif spot == strike:
            delta, prob_itm = -0.5, 0.5
        else:
            delta, prob_itm = 0.0, 0.0

    return {
        "price": price,
        "delta": delta,
        "gamma": 0.0,
        "vega": 0.0,
        "theta_annual": 0.0,
        "theta_per_day": 0.0,
        "theta_per_hour": 0.0,
        "rho": 0.0,
        "prob_itm": prob_itm,
    }


def bsm_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str,
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
) -> dict[str, float]:
    """Black-Scholes-Merton European option price and analytical Greeks."""
    opt = _validate_pricing_inputs(spot, strike, t_years, iv, option_type, rate, dividend_yield)

    if t_years <= 0.0:
        return _expired_greeks(spot, strike, opt)

    df_q = math.exp(-dividend_yield * t_years)
    df_r = math.exp(-rate * t_years)

    if iv <= 0.0:
        fwd_diff = spot * df_q - strike * df_r
        if opt == "call":
            price = max(fwd_diff, 0.0)
            if fwd_diff > 0.0:
                delta = df_q
                prob_itm = 1.0
                theta_annual = dividend_yield * spot * df_q - rate * strike * df_r
                rho = t_years * strike * df_r * 0.01
            elif fwd_diff == 0.0:
                delta = 0.5 * df_q
                prob_itm = 0.5
                theta_annual = 0.0
                rho = 0.0
            else:
                delta = 0.0
                prob_itm = 0.0
                theta_annual = 0.0
                rho = 0.0
        else:
            price = max(-fwd_diff, 0.0)
            if fwd_diff < 0.0:
                delta = -df_q
                prob_itm = 1.0
                theta_annual = rate * strike * df_r - dividend_yield * spot * df_q
                rho = -t_years * strike * df_r * 0.01
            elif fwd_diff == 0.0:
                delta = -0.5 * df_q
                prob_itm = 0.5
                theta_annual = 0.0
                rho = 0.0
            else:
                delta = 0.0
                prob_itm = 0.0
                theta_annual = 0.0
                rho = 0.0

        return {
            "price": price,
            "delta": delta,
            "gamma": 0.0,
            "vega": 0.0,
            "theta_annual": theta_annual,
            "theta_per_day": theta_annual / 365.0,
            "theta_per_hour": theta_annual / HOURS_PER_YEAR,
            "rho": rho,
            "prob_itm": prob_itm,
        }

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = iv * sqrt_t
    d1 = (math.log(spot / strike) + (rate - dividend_yield + 0.5 * iv * iv) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    pdf_d1 = float(norm.pdf(d1))
    cdf_d1 = float(norm.cdf(d1))
    cdf_d2 = float(norm.cdf(d2))
    cdf_neg_d1 = float(norm.cdf(-d1))
    cdf_neg_d2 = float(norm.cdf(-d2))

    gamma = (df_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = (spot * df_q * pdf_d1 * sqrt_t) * 0.01

    if opt == "call":
        price = spot * df_q * cdf_d1 - strike * df_r * cdf_d2
        delta = df_q * cdf_d1
        theta_annual = (
            -(spot * df_q * pdf_d1 * iv) / (2.0 * sqrt_t)
            - rate * strike * df_r * cdf_d2
            + dividend_yield * spot * df_q * cdf_d1
        )
        rho = (strike * t_years * df_r * cdf_d2) * 0.01
        prob_itm = cdf_d2
    else:
        price = strike * df_r * cdf_neg_d2 - spot * df_q * cdf_neg_d1
        delta = df_q * (cdf_d1 - 1.0)
        theta_annual = (
            -(spot * df_q * pdf_d1 * iv) / (2.0 * sqrt_t)
            + rate * strike * df_r * cdf_neg_d2
            - dividend_yield * spot * df_q * cdf_neg_d1
        )
        rho = (-strike * t_years * df_r * cdf_neg_d2) * 0.01
        prob_itm = cdf_neg_d2

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta_annual": theta_annual,
        "theta_per_day": theta_annual / 365.0,
        "theta_per_hour": theta_annual / HOURS_PER_YEAR,
        "rho": rho,
        "prob_itm": prob_itm,
    }


def _crr_effective_steps(
    t_years: float, iv: float, rate: float, dividend_yield: float, requested_steps: int
) -> int:
    n = max(int(requested_steps), 2)
    if n % 2 != 0:
        n += 1
    if iv <= 0.0 or t_years <= 0.0:
        return n
    carry = abs(rate - dividend_yield)
    if carry > 0.0:
        min_steps = math.ceil(((carry / iv) ** 2) * t_years * 1.5) + 4
        if min_steps > n:
            n = min(min_steps, 2000)
            if n % 2 != 0:
                n += 1
    return n


def _crr_tree_price(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    opt: str,
    rate: float,
    dividend_yield: float,
    n: int,
    *,
    return_nodes: bool = False,
) -> float | tuple[float, float, float, float, float, float, float, float]:
    """Run vectorized CRR binomial tree for American option valuation."""
    dt = t_years / n
    disc = math.exp(-rate * dt)

    if iv <= 0.0:
        # Zero-volatility deterministic backward induction over n time steps.
        step_growth = math.exp((rate - dividend_yield) * dt)
        s_end = spot * (step_growth**n)
        val = max(s_end - strike, 0.0) if opt == "call" else max(strike - s_end, 0.0)
        v1 = val
        v2 = val
        for i in range(n - 1, -1, -1):
            s_i = spot * (step_growth**i)
            intrinsic = max(s_i - strike, 0.0) if opt == "call" else max(strike - s_i, 0.0)
            val = max(disc * val, intrinsic)
            if i == 2:
                v2 = val
            elif i == 1:
                v1 = val
        if return_nodes:
            return val, v1, v1, v2, v2, v2, 1.0, 1.0
        return val

    sqrt_dt = math.sqrt(dt)
    u = math.exp(iv * sqrt_dt)
    d = 1.0 / u
    a = math.exp((rate - dividend_yield) * dt)
    p = (a - d) / (u - d)
    p = min(max(p, 0.0), 1.0)
    one_minus_p = 1.0 - p

    j_term = np.arange(n + 1, dtype=np.float64)
    s_term = spot * np.exp(iv * sqrt_dt * (2.0 * j_term - n))
    if opt == "call":
        v = np.maximum(s_term - strike, 0.0)
    else:
        v = np.maximum(strike - s_term, 0.0)

    v1_d = v1_u = 0.0
    v2_dd = v2_ud = v2_uu = 0.0

    for i in range(n - 1, -1, -1):
        v_cont = disc * (p * v[1 : i + 2] + one_minus_p * v[0 : i + 1])
        j = np.arange(i + 1, dtype=np.float64)
        s_i = spot * np.exp(iv * sqrt_dt * (2.0 * j - i))
        if opt == "call":
            ex = np.maximum(s_i - strike, 0.0)
        else:
            ex = np.maximum(strike - s_i, 0.0)
        v = np.maximum(v_cont, ex)

        if return_nodes:
            if i == 2:
                v2_dd, v2_ud, v2_uu = float(v[0]), float(v[1]), float(v[2])
            elif i == 1:
                v1_d, v1_u = float(v[0]), float(v[1])

    price = float(v[0])
    if return_nodes:
        return price, v1_d, v1_u, v2_dd, v2_ud, v2_uu, u, d
    return price


def crr_american_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str,
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
    steps: int = 200,
) -> dict[str, float]:
    """Cox-Ross-Rubinstein binomial tree American option price and Greeks."""
    opt = _validate_pricing_inputs(spot, strike, t_years, iv, option_type, rate, dividend_yield)

    if t_years <= 0.0:
        return _expired_greeks(spot, strike, opt)

    n = _crr_effective_steps(t_years, iv, rate, dividend_yield, steps)

    if iv <= 0.0:
        price = float(_crr_tree_price(spot, strike, t_years, 0.0, opt, rate, dividend_yield, n))
        d_s = max(spot * 1e-4, 1e-6)
        p_up = float(_crr_tree_price(spot + d_s, strike, t_years, 0.0, opt, rate, dividend_yield, n))
        p_dn = float(_crr_tree_price(spot - d_s, strike, t_years, 0.0, opt, rate, dividend_yield, n))
        delta = (p_up - p_dn) / (2.0 * d_s)

        h_t = min(t_years * 0.01, 1.0 / HOURS_PER_YEAR)
        if t_years > h_t:
            p_tm = float(_crr_tree_price(spot, strike, t_years - h_t, 0.0, opt, rate, dividend_yield, n))
            theta_annual = (p_tm - price) / h_t
        else:
            theta_annual = 0.0

        d_r = 1e-4
        p_rp = float(_crr_tree_price(spot, strike, t_years, 0.0, opt, rate + d_r, dividend_yield, n))
        p_rm = float(_crr_tree_price(spot, strike, t_years, 0.0, opt, rate - d_r, dividend_yield, n))
        rho = ((p_rp - p_rm) / (2.0 * d_r)) * 0.01
        euro_0 = bsm_price_and_greeks(spot, strike, t_years, 0.0, opt, rate, dividend_yield)
        return {
            "price": price,
            "delta": delta,
            "gamma": 0.0,
            "vega": 0.0,
            "theta_annual": theta_annual,
            "theta_per_day": theta_annual / 365.0,
            "theta_per_hour": theta_annual / HOURS_PER_YEAR,
            "rho": rho,
            "prob_itm": euro_0["prob_itm"],
        }

    price, v1_d, v1_u, v2_dd, v2_ud, v2_uu, u, d = _crr_tree_price(  # type: ignore[misc]
        spot, strike, t_years, iv, opt, rate, dividend_yield, n, return_nodes=True
    )

    s_d = spot * d
    s_u = spot * u
    s_dd = spot * d * d
    s_ud = spot
    s_uu = spot * u * u

    delta = (v1_u - v1_d) / (s_u - s_d)
    delta_up = (v2_uu - v2_ud) / (s_uu - s_ud)
    delta_dn = (v2_ud - v2_dd) / (s_ud - s_dd)
    gamma = (delta_up - delta_dn) / (0.5 * (s_uu - s_dd))

    dt = t_years / n
    intrinsic = max(spot - strike, 0.0) if opt == "call" else max(strike - spot, 0.0)
    if price <= intrinsic + 1e-12:
        # Root is exercised immediately; check forward finite difference in T to confirm zero time sensitivity.
        h_t = max(dt, 1e-6)
        p_fwd = float(_crr_tree_price(spot, strike, t_years + h_t, iv, opt, rate, dividend_yield, n))
        theta_annual = -(p_fwd - price) / h_t
    else:
        theta_annual = (v2_ud - price) / (2.0 * dt)

    d_iv = min(1e-4, 0.1 * iv)
    p_vp = float(_crr_tree_price(spot, strike, t_years, iv + d_iv, opt, rate, dividend_yield, n))
    p_vm = float(_crr_tree_price(spot, strike, t_years, iv - d_iv, opt, rate, dividend_yield, n))
    vega = ((p_vp - p_vm) / (2.0 * d_iv)) * 0.01

    d_r = 1e-4
    p_rp = float(_crr_tree_price(spot, strike, t_years, iv, opt, rate + d_r, dividend_yield, n))
    p_rm = float(_crr_tree_price(spot, strike, t_years, iv, opt, rate - d_r, dividend_yield, n))
    rho = ((p_rp - p_rm) / (2.0 * d_r)) * 0.01

    sqrt_t = math.sqrt(t_years)
    d2 = (math.log(spot / strike) + (rate - dividend_yield - 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    prob_itm = float(norm.cdf(d2)) if opt == "call" else float(norm.cdf(-d2))

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta_annual": theta_annual,
        "theta_per_day": theta_annual / 365.0,
        "theta_per_hour": theta_annual / HOURS_PER_YEAR,
        "rho": rho,
        "prob_itm": prob_itm,
    }


def _option_value_for_iv(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    opt: str,
    rate: float,
    dividend_yield: float,
    model: str,
    crr_steps: int,
) -> float:
    if model == "bsm":
        return bsm_price_and_greeks(spot, strike, t_years, iv, opt, rate, dividend_yield)["price"]
    n = _crr_effective_steps(t_years, iv, rate, dividend_yield, crr_steps)
    return float(_crr_tree_price(spot, strike, t_years, iv, opt, rate, dividend_yield, n))


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    option_type: str,
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
    model: str = "bsm",
    crr_steps: int = 200,
) -> float:
    """Invert option market price to implied volatility via Brent's method."""
    opt = _validate_pricing_inputs(spot, strike, t_years, 0.2, option_type, rate, dividend_yield)
    mdl = model.strip().lower()
    if mdl not in ("bsm", "american"):
        raise ValueError(f"model must be 'bsm' or 'american', got '{model}'.")
    if t_years <= 0.0:
        raise ValueError("Cannot solve implied volatility when t_years <= 0 (expired option).")
    if not math.isfinite(market_price) or market_price <= 0.0:
        raise ValueError(f"market_price must be finite and > 0, got {market_price}.")

    low_bound = _option_value_for_iv(spot, strike, t_years, 0.0, opt, rate, dividend_yield, mdl, crr_steps)
    if market_price <= low_bound + 1e-9:
        raise ValueError(
            f"Market price ({market_price:.6f}) is at or below zero-volatility lower bound "
            f"({low_bound:.6f}); implied volatility cannot be uniquely determined."
        )

    if mdl == "bsm":
        upper_bound = (
            spot * math.exp(-dividend_yield * t_years)
            if opt == "call"
            else strike * math.exp(-rate * t_years)
        )
    else:
        upper_bound = spot if opt == "call" else strike

    if market_price >= upper_bound - 1e-9:
        raise ValueError(
            f"Market price ({market_price:.6f}) meets or exceeds no-arbitrage upper bound "
            f"({upper_bound:.6f})."
        )

    def obj(sig: float) -> float:
        return (
            _option_value_for_iv(spot, strike, t_years, sig, opt, rate, dividend_yield, mdl, crr_steps)
            - market_price
        )

    lo = 1e-6
    hi = 10.0
    f_lo = obj(lo)
    if f_lo >= 0.0:
        return lo

    while obj(hi) < 0.0 and hi < 50.0:
        hi = min(hi * 2.0, 50.0)

    if obj(hi) < 0.0:
        raise ValueError(
            f"Market price ({market_price:.6f}) requires IV above {hi * 100:.0f}%."
        )

    return float(brentq(obj, lo, hi, xtol=1e-8, rtol=1e-8, maxiter=120))


def _classify_moneyness(spot: float, strike: float, opt: str) -> str:
    if abs(spot - strike) / strike <= ATM_THRESHOLD_RATIO:
        return "ATM"
    if opt == "call":
        return "ITM" if spot > strike else "OTM"
    return "ITM" if spot < strike else "OTM"


def price_option(
    spot: float,
    strike: float,
    iv: str | float | int,
    expiry: str | datetime | None = None,
    valuation_time: str | datetime | None = None,
    *,
    hours_to_expiry: float | None = None,
    option_type: str = "call",
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
    model: str = "bsm",
    multiplier: float = DEFAULT_MULTIPLIER,
    tz: str = DEFAULT_TZ,
    crr_steps: int = 200,
    allow_high_iv: bool = False,
) -> OptionQuote:
    """Price a single call or put option with full decomposition and Greeks."""
    mdl = model.strip().lower()
    if mdl not in ("bsm", "american"):
        raise ValueError(f"model must be 'bsm' or 'american', got '{model}'.")
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(f"multiplier must be finite and > 0, got {multiplier}.")

    iv_dec = parse_iv(iv, allow_high_iv=allow_high_iv)
    val_dt, exp_dt, hours_rem, t_years = compute_time_to_expiry(
        expiry, valuation_time, hours_to_expiry=hours_to_expiry, tz=tz
    )

    euro = bsm_price_and_greeks(spot, strike, t_years, iv_dec, option_type, rate, dividend_yield)
    amer = crr_american_price_and_greeks(
        spot, strike, t_years, iv_dec, option_type, rate, dividend_yield, steps=crr_steps
    )
    chosen = euro if mdl == "bsm" else amer

    opt = option_type.strip().lower()
    intrinsic = max(spot - strike, 0.0) if opt == "call" else max(strike - spot, 0.0)
    fair_value = chosen["price"]
    time_value = max(fair_value - intrinsic, 0.0) if fair_value >= intrinsic else fair_value - intrinsic
    european_value = euro["price"]
    american_value = max(amer["price"], european_value)
    early_exercise_premium = max(american_value - european_value, 0.0)

    breakeven = strike + fair_value if opt == "call" else max(strike - fair_value, 0.0)
    expected_move_1sd = spot * iv_dec * math.sqrt(t_years) if t_years > 0.0 else 0.0

    return OptionQuote(
        option_type=opt,
        model=mdl,
        spot=float(spot),
        strike=float(strike),
        iv=iv_dec,
        rate=float(rate),
        dividend_yield=float(dividend_yield),
        multiplier=float(multiplier),
        valuation_time=val_dt,
        expiry_time=exp_dt,
        timezone=tz,
        hours_to_expiry=hours_rem,
        days_to_expiry=hours_rem / 24.0,
        t_years=t_years,
        is_expired=hours_rem <= 0.0,
        fair_value=fair_value,
        intrinsic_value=intrinsic,
        time_value=time_value,
        contract_value=fair_value * multiplier,
        moneyness=_classify_moneyness(spot, strike, opt),
        breakeven=breakeven,
        expected_move_1sd=expected_move_1sd,
        prob_itm=chosen["prob_itm"],
        delta=chosen["delta"],
        gamma=chosen["gamma"],
        theta_per_day=chosen["theta_per_day"],
        theta_per_hour=chosen["theta_per_hour"],
        vega=chosen["vega"],
        rho=chosen["rho"],
        european_value=european_value,
        american_value=american_value,
        early_exercise_premium=early_exercise_premium,
    )


def price_pair(
    spot: float,
    strike: float,
    iv: str | float | int,
    expiry: str | datetime | None = None,
    valuation_time: str | datetime | None = None,
    *,
    hours_to_expiry: float | None = None,
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
    model: str = "bsm",
    multiplier: float = DEFAULT_MULTIPLIER,
    tz: str = DEFAULT_TZ,
    crr_steps: int = 200,
    allow_high_iv: bool = False,
) -> dict[str, Any]:
    """Price Call, Put, and combined ATM/same-strike Straddle (Call + Put)."""
    call_q = price_option(
        spot,
        strike,
        iv,
        expiry,
        valuation_time,
        hours_to_expiry=hours_to_expiry,
        option_type="call",
        rate=rate,
        dividend_yield=dividend_yield,
        model=model,
        multiplier=multiplier,
        tz=tz,
        crr_steps=crr_steps,
        allow_high_iv=allow_high_iv,
    )
    put_q = price_option(
        spot,
        strike,
        iv,
        expiry,
        valuation_time,
        hours_to_expiry=hours_to_expiry,
        option_type="put",
        rate=rate,
        dividend_yield=dividend_yield,
        model=model,
        multiplier=multiplier,
        tz=tz,
        crr_steps=crr_steps,
        allow_high_iv=allow_high_iv,
    )
    straddle_fair = call_q.fair_value + put_q.fair_value
    straddle_intrinsic = call_q.intrinsic_value + put_q.intrinsic_value
    straddle_time_val = call_q.time_value + put_q.time_value
    straddle = {
        "fair_value": straddle_fair,
        "intrinsic_value": straddle_intrinsic,
        "time_value": straddle_time_val,
        "contract_value": straddle_fair * multiplier,
        "delta": call_q.delta + put_q.delta,
        "gamma": call_q.gamma + put_q.gamma,
        "theta_per_day": call_q.theta_per_day + put_q.theta_per_day,
        "theta_per_hour": call_q.theta_per_hour + put_q.theta_per_hour,
        "vega": call_q.vega + put_q.vega,
        "rho": call_q.rho + put_q.rho,
        "upper_breakeven": strike + straddle_fair,
        "lower_breakeven": max(strike - straddle_fair, 0.0),
        "expected_move_1sd": call_q.expected_move_1sd,
    }
    return {"call": call_q, "put": put_q, "straddle": straddle}


def hourly_decay_schedule(
    spot: float,
    strike: float,
    iv: str | float | int,
    hours_to_expiry: float,
    option_type: str = "both",
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
    model: str = "bsm",
    step_hours: float = 1.0,
    max_points: int = 48,
    valuation_time: str | datetime | None = None,
    tz: str = DEFAULT_TZ,
    crr_steps: int = 200,
) -> list[dict[str, Any]]:
    """Build an hour-by-hour time decay schedule holding Spot and IV constant."""
    opt_sel = option_type.strip().lower()
    if opt_sel not in ("both", "call", "put"):
        raise ValueError(f"option_type must be 'both', 'call', or 'put', got '{option_type}'.")
    mdl = model.strip().lower()
    if mdl not in ("bsm", "american"):
        raise ValueError(f"model must be 'bsm' or 'american', got '{model}'.")
    if hours_to_expiry < 0.0 or not math.isfinite(hours_to_expiry):
        raise ValueError(f"hours_to_expiry must be finite and >= 0, got {hours_to_expiry}.")
    if step_hours <= 0.0 or not math.isfinite(step_hours):
        raise ValueError(f"step_hours must be > 0, got {step_hours}.")
    if max_points < 2:
        raise ValueError(f"max_points must be >= 2, got {max_points}.")

    iv_dec = parse_iv(iv)
    tz_info = _get_zoneinfo(tz)
    base_val_dt = (
        datetime.now(tz_info)
        if valuation_time is None
        else parse_datetime(valuation_time, tz=tz)
    )
    base_utc = base_val_dt.astimezone(timezone.utc)
    exp_utc = base_utc + timedelta(hours=hours_to_expiry)

    if hours_to_expiry <= 0.0:
        hrs_grid = [0.0]
    else:
        raw_count = int(math.floor(hours_to_expiry / step_hours)) + 1
        if raw_count <= max_points:
            hrs_grid = [max(hours_to_expiry - k * step_hours, 0.0) for k in range(raw_count)]
            if hrs_grid[-1] > 1e-9:
                hrs_grid.append(0.0)
        else:
            hrs_grid = list(np.linspace(hours_to_expiry, 0.0, max_points, dtype=float))

    call_intrinsic = max(spot - strike, 0.0)
    put_intrinsic = max(strike - spot, 0.0)
    pricer = bsm_price_and_greeks if mdl == "bsm" else (
        lambda s, k, t, v, o, r, q: crr_american_price_and_greeks(s, k, t, v, o, r, q, steps=crr_steps)
    )

    rows: list[dict[str, Any]] = []
    for hrs in hrs_grid:
        t_years = max(hrs, 0.0) / HOURS_PER_YEAR
        ts = (exp_utc - timedelta(hours=float(hrs))).astimezone(tz_info)
        row: dict[str, Any] = {
            "timestamp": ts.isoformat(),
            "hours_remaining": float(hrs),
            "t_years": t_years,
        }
        if opt_sel in ("both", "call"):
            c = pricer(spot, strike, t_years, iv_dec, "call", rate, dividend_yield)
            row["call_fair"] = c["price"]
            row["call_intrinsic"] = call_intrinsic
            row["call_time_value"] = c["price"] - call_intrinsic
            row["call_delta"] = c["delta"]
            row["call_theta_hour"] = c["theta_per_hour"]
        if opt_sel in ("both", "put"):
            p = pricer(spot, strike, t_years, iv_dec, "put", rate, dividend_yield)
            row["put_fair"] = p["price"]
            row["put_intrinsic"] = put_intrinsic
            row["put_time_value"] = p["price"] - put_intrinsic
            row["put_delta"] = p["delta"]
            row["put_theta_hour"] = p["theta_per_hour"]
        if opt_sel == "both":
            row["straddle_fair"] = row["call_fair"] + row["put_fair"]
            row["straddle_time_value"] = row["call_time_value"] + row["put_time_value"]
        rows.append(row)
    return rows


def sensitivity_matrix(
    spot: float,
    strike: float,
    iv: str | float | int,
    t_years: float,
    option_type: str = "call",
    rate: float = DEFAULT_RISK_FREE_RATE,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD,
    model: str = "bsm",
    spot_pcts: tuple[float, ...] = (-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05),
    iv_shifts: tuple[float, ...] = (-0.10, -0.05, 0.0, 0.05, 0.10),
    crr_steps: int = 200,
) -> dict[str, Any]:
    """Generate a Spot x IV option price sensitivity grid."""
    opt = option_type.strip().lower()
    if opt not in ("call", "put", "straddle"):
        raise ValueError(f"option_type must be 'call', 'put', or 'straddle', got '{option_type}'.")
    mdl = model.strip().lower()
    if mdl not in ("bsm", "american"):
        raise ValueError(f"model must be 'bsm' or 'american', got '{model}'.")

    iv_dec = parse_iv(iv)
    spots = [round(spot * (1.0 + pct), 4) for pct in spot_pcts]
    ivs = sorted({round(max(iv_dec + shift, 0.005), 6) for shift in iv_shifts})

    def _val(s: float, v: float) -> float:
        if opt == "straddle":
            if mdl == "bsm":
                c = bsm_price_and_greeks(s, strike, t_years, v, "call", rate, dividend_yield)["price"]
                p = bsm_price_and_greeks(s, strike, t_years, v, "put", rate, dividend_yield)["price"]
            else:
                c = crr_american_price_and_greeks(s, strike, t_years, v, "call", rate, dividend_yield, crr_steps)["price"]
                p = crr_american_price_and_greeks(s, strike, t_years, v, "put", rate, dividend_yield, crr_steps)["price"]
            return c + p
        if mdl == "bsm":
            return bsm_price_and_greeks(s, strike, t_years, v, opt, rate, dividend_yield)["price"]
        return crr_american_price_and_greeks(s, strike, t_years, v, opt, rate, dividend_yield, crr_steps)["price"]

    values = [[_val(s, v) for v in ivs] for s in spots]
    return {
        "option_type": opt,
        "model": mdl,
        "strike": float(strike),
        "t_years": float(t_years),
        "spots": spots,
        "ivs": ivs,
        "values": values,
    }


def _format_duration_cn(hours: float) -> str:
    if hours <= 0.0:
        return "已到期 (0h)"
    total_mins = int(round(hours * 60.0))
    days = total_mins // (24 * 60)
    rem_mins = total_mins % (24 * 60)
    hrs = rem_mins // 60
    mins = rem_mins % 60
    parts: list[str] = []
    if days:
        parts.append(f"{days}天")
    if hrs or days:
        parts.append(f"{hrs}小时")
    if mins:
        parts.append(f"{mins}分")
    return "".join(parts) if parts else "0分"


def _market_comparison(
    quote: OptionQuote, market_price: float, crr_steps: int = 200
) -> dict[str, Any]:
    diff = market_price - quote.fair_value
    pct = (diff / quote.fair_value * 100.0) if quote.fair_value > 1e-9 else float("nan")
    status = "公平 (Fair)"
    if diff > 1e-4:
        status = f"市场高估 +${diff:.4f} (理论偏便宜)"
    elif diff < -1e-4:
        status = f"市场低估 ${diff:.4f} (理论偏贵)"

    solved_iv: float | None = None
    iv_error: str | None = None
    if quote.is_expired:
        iv_error = "期权已到期，无法反推 IV"
    else:
        try:
            solved_iv = implied_volatility(
                market_price,
                quote.spot,
                quote.strike,
                quote.t_years,
                quote.option_type,
                rate=quote.rate,
                dividend_yield=quote.dividend_yield,
                model=quote.model,
                crr_steps=crr_steps,
            )
        except ValueError as exc:
            iv_error = str(exc)

    return {
        "market_price": market_price,
        "fair_value": quote.fair_value,
        "diff": diff,
        "diff_pct": pct,
        "status": status,
        "implied_iv": solved_iv,
        "iv_error": iv_error,
    }


def _render_sync_summary(market_data: dict[str, Any]) -> None:
    curve = market_data["risk_free_curve"]
    eq = market_data["equity"]
    warnings = market_data.get("warnings") or []

    if _HAS_RICH:
        base_console = Console()
        console = Console(width=max(base_console.width, 116)) if base_console.width < 116 else base_console
        status_note = "本地缓存" if market_data.get("from_cache") else "实时同步"
        if market_data.get("stale"):
            status_note = "降级/缓存模式"

        curve_tbl = Table(
            title=f"美国无风险利率曲线 ({curve['source']} | 观测日: {curve.get('as_of')} | {status_note})",
            show_header=True,
            header_style="bold cyan",
        )
        curve_tbl.add_column("代码", no_wrap=True)
        curve_tbl.add_column("期限", no_wrap=True)
        curve_tbl.add_column("天数", justify="right", no_wrap=True)
        curve_tbl.add_column("名义收益率", justify="right", no_wrap=True)
        curve_tbl.add_column("连续复利 r", justify="right", no_wrap=True)
        curve_tbl.add_column("观测日", justify="right", no_wrap=True)
        for pt in curve.get("points", []):
            curve_tbl.add_row(
                str(pt["series_id"]),
                str(pt["label"]),
                str(pt["tenor_days"]),
                f"{pt['nominal_yield'] * 100:.3f}%",
                f"{pt['continuous_rate'] * 100:.4f}%",
                str(pt.get("as_of", "")),
            )
        console.print(curve_tbl)

        ex_date = eq.get("next_ex_div_date") or "-"
        ex_tag = " (按季度规律推算)" if eq.get("next_ex_div_estimated") and eq.get("next_ex_div_date") else ""
        payments_str = ", ".join(
            f"{p['date']}: ${p['amount']:.3f}" for p in eq.get("recent_payments", [])
        ) or "无近12月现金分红记录"

        eq_text = (
            f"标的: {eq['symbol']}   |   最新收盘/现价: ${eq['spot']:.4f} (截至 {eq.get('spot_date', '-')})\n"
            f"近12个月累计现金分红 (TTM): ${eq['ttm_cash_dividend']:.4f}/股 ({eq['payment_count']} 次, 频率: {eq['dividend_frequency']})\n"
            f"TTM 简单股息率: {eq['ttm_dividend_yield'] * 100:.4f}%   |   BSM 连续复利股息率 q: {eq['continuous_dividend_yield'] * 100:.4f}%\n"
            f"预计下次除息日: {ex_date}{ex_tag}\n"
            f"最近分红明细: {payments_str}"
        )
        console.print(Panel(eq_text, title=f"{eq['symbol']} 股息率与现价同步 ({eq['source']})", border_style="green"))
        for w in warnings:
            console.print(f"[yellow][警告] {w}[/yellow]")
        return

    print("=" * 76)
    print(f"美国无风险利率曲线 ({curve['source']} | as_of={curve.get('as_of')})")
    for pt in curve.get("points", []):
        print(
            f"  {pt['series_id']:6s} | {pt['label']:12s} | {pt['tenor_days']:3d}d | "
            f"nom={pt['nominal_yield'] * 100:.3f}% | cont={pt['continuous_rate'] * 100:.4f}% | {pt.get('as_of', '')}"
        )
    print("-" * 76)
    print(
        f"{eq['symbol']}: Spot=${eq['spot']:.4f} ({eq.get('spot_date', '-')}) | "
        f"TTM=${eq['ttm_cash_dividend']:.4f} ({eq['ttm_dividend_yield'] * 100:.4f}%) | "
        f"cont_q={eq['continuous_dividend_yield'] * 100:.4f}% | next_ex={eq.get('next_ex_div_date')}"
    )
    for w in warnings:
        print(f"[警告] {w}")
    print("=" * 76)


def _render_rich(
    quotes: list[OptionQuote],
    straddle: dict[str, Any] | None,
    comparisons: dict[str, dict[str, Any]],
    decay_rows: list[dict[str, Any]] | None,
    matrix_data: dict[str, Any] | None,
    sync_info: dict[str, Any] | None = None,
) -> None:
    base_console = Console()
    console = Console(width=max(base_console.width, 132)) if base_console.width < 132 else base_console
    ref = quotes[0]
    mdl_label = "Black-Scholes (欧式)" if ref.model == "bsm" else "CRR 二叉树 (美式)"
    sym_prefix = f"标的: {sync_info['symbol']}   |   " if sync_info else ""
    header_lines = [
        f"{sym_prefix}标的现价 S = ${ref.spot:.4f}   |   行权价 K = ${ref.strike:.4f}   |   "
        f"IV = {ref.iv * 100:.2f}%   |   r = {ref.rate * 100:.2f}%   |   q = {ref.dividend_yield * 100:.2f}%",
        f"模型: {mdl_label}   |   乘数: {ref.multiplier:g}   |   时区: {ref.timezone}",
        f"估值时间: {ref.valuation_time.strftime('%Y-%m-%d %H:%M %Z')}   ->   "
        f"到期时间: {ref.expiry_time.strftime('%Y-%m-%d %H:%M %Z')}",
        f"剩余时间: {ref.hours_to_expiry:.2f} 小时 ({_format_duration_cn(ref.hours_to_expiry)})   |   "
        f"T = {ref.t_years:.6f} 年   |   1σ 预期波动 = ±${ref.expected_move_1sd:.4f}",
    ]
    if sync_info:
        rate_desc = sync_info.get("matched_tenor_desc") or "手动指定"
        header_lines.append(
            f"市场同步 ({sync_info['curve_source']} {sync_info['curve_as_of']}): "
            f"利率匹配 {rate_desc} | TTM 分红 ${sync_info['ttm_cash_dividend']:.3f}/股 "
            f"(q={sync_info['continuous_dividend_yield'] * 100:.2f}%)"
        )
        if sync_info.get("ex_div_notice"):
            header_lines.append(f"除息提示: {sync_info['ex_div_notice']}")
    console.print(Panel("\n".join(header_lines), title="期权理论定价器 (Option Pricer)", border_style="cyan"))

    tbl = Table(title="期权本身价值拆解与希腊字母", show_header=True, header_style="bold magenta")
    tbl.add_column("指标", style="bold", no_wrap=True)
    for q in quotes:
        title = f"{'Call 看涨' if q.option_type == 'call' else 'Put 看跌'} ({q.moneyness})"
        tbl.add_column(title, justify="right", no_wrap=True)
    if straddle is not None:
        tbl.add_column("Straddle 双买 (C+P)", justify="right", no_wrap=True)

    def _row(label: str, getter: Any, straddle_val: str = "-") -> None:
        cells = [getter(q) for q in quotes]
        if straddle is not None:
            cells.append(straddle_val)
        tbl.add_row(label, *cells)

    _row("理论价值 (每股)", lambda q: f"${q.fair_value:.4f}", f"${straddle['fair_value']:.4f}" if straddle else "-")
    _row("内在价值 (Intrinsic)", lambda q: f"${q.intrinsic_value:.4f}", f"${straddle['intrinsic_value']:.4f}" if straddle else "-")
    _row("时间价值 (Time Value)", lambda q: f"${q.time_value:.4f}", f"${straddle['time_value']:.4f}" if straddle else "-")
    _row("单张合约价值", lambda q: f"${q.contract_value:,.2f}", f"${straddle['contract_value']:,.2f}" if straddle else "-")
    _row("盈亏平衡点", lambda q: f"${q.breakeven:.4f}", f"${straddle['lower_breakeven']:.2f} / ${straddle['upper_breakeven']:.2f}" if straddle else "-")
    _row("实值概率 (Prob ITM)", lambda q: f"{q.prob_itm * 100:.2f}%", "-")
    _row("Delta (Δ)", lambda q: f"{q.delta:+.4f}", f"{straddle['delta']:+.4f}" if straddle else "-")
    _row("Gamma (Γ)", lambda q: f"{q.gamma:.6f}", f"{straddle['gamma']:.6f}" if straddle else "-")
    _row("Theta / 天", lambda q: f"{q.theta_per_day:+.4f}", f"{straddle['theta_per_day']:+.4f}" if straddle else "-")
    _row("Theta / 小时", lambda q: f"{q.theta_per_hour:+.5f}", f"{straddle['theta_per_hour']:+.5f}" if straddle else "-")
    _row("Vega (每 1% IV)", lambda q: f"{q.vega:+.4f}", f"{straddle['vega']:+.4f}" if straddle else "-")
    _row("Rho (每 1% r)", lambda q: f"{q.rho:+.4f}", f"{straddle['rho']:+.4f}" if straddle else "-")
    _row("美式提前行权溢价", lambda q: f"${q.early_exercise_premium:.4f}", "-")
    console.print(tbl)

    if comparisons:
        comp_tbl = Table(title="市场价格对比与隐含波动率反推", show_header=True, header_style="bold yellow")
        comp_tbl.add_column("合约", no_wrap=True)
        comp_tbl.add_column("市场价", justify="right", no_wrap=True)
        comp_tbl.add_column("理论价", justify="right", no_wrap=True)
        comp_tbl.add_column("价差 (市-理)", justify="right", no_wrap=True)
        comp_tbl.add_column("反推 IV", justify="right", no_wrap=True)
        comp_tbl.add_column("评估", justify="left")
        for key, comp in comparisons.items():
            iv_str = f"{comp['implied_iv'] * 100:.2f}%" if comp["implied_iv"] is not None else (comp["iv_error"] or "-")
            comp_tbl.add_row(
                key,
                f"${comp['market_price']:.4f}",
                f"${comp['fair_value']:.4f}",
                f"{comp['diff']:+.4f}",
                iv_str,
                comp["status"],
            )
        console.print(comp_tbl)

    if decay_rows:
        dtbl = Table(title="按小时时间价值衰减表 (保持现价与 IV 不变)", show_header=True, header_style="bold green")
        dtbl.add_column("时间点", no_wrap=True)
        dtbl.add_column("剩余小时", justify="right", no_wrap=True)
        has_c = "call_fair" in decay_rows[0]
        has_p = "put_fair" in decay_rows[0]
        if has_c:
            dtbl.add_column("Call 价值", justify="right", no_wrap=True)
            dtbl.add_column("Call 时间值", justify="right", no_wrap=True)
            dtbl.add_column("Call Theta/h", justify="right", no_wrap=True)
        if has_p:
            dtbl.add_column("Put 价值", justify="right", no_wrap=True)
            dtbl.add_column("Put 时间值", justify="right", no_wrap=True)
            dtbl.add_column("Put Theta/h", justify="right", no_wrap=True)
        if has_c and has_p:
            dtbl.add_column("Straddle", justify="right", no_wrap=True)
        for r in decay_rows:
            ts_short = r["timestamp"][:16].replace("T", " ")
            cells = [ts_short, f"{r['hours_remaining']:.1f}h"]
            if has_c:
                cells.extend([f"${r['call_fair']:.4f}", f"${r['call_time_value']:.4f}", f"{r['call_theta_hour']:+.5f}"])
            if has_p:
                cells.extend([f"${r['put_fair']:.4f}", f"${r['put_time_value']:.4f}", f"{r['put_theta_hour']:+.5f}"])
            if has_c and has_p:
                cells.append(f"${r['straddle_fair']:.4f}")
            dtbl.add_row(*cells)
        console.print(dtbl)

    if matrix_data:
        mtbl = Table(
            title=f"情景定价矩阵 ({matrix_data['option_type'].upper()} | Spot x IV)",
            show_header=True,
            header_style="bold blue",
        )
        mtbl.add_column("Spot \\ IV", justify="right", no_wrap=True)
        for v in matrix_data["ivs"]:
            mtbl.add_column(f"{v * 100:.1f}%", justify="right", no_wrap=True)
        for s_val, row_vals in zip(matrix_data["spots"], matrix_data["values"]):
            mtbl.add_row(f"${s_val:.2f}", *(f"${val:.4f}" for val in row_vals))
        console.print(mtbl)


def _render_plain(
    quotes: list[OptionQuote],
    straddle: dict[str, Any] | None,
    comparisons: dict[str, dict[str, Any]],
    decay_rows: list[dict[str, Any]] | None,
    matrix_data: dict[str, Any] | None,
    sync_info: dict[str, Any] | None = None,
) -> None:
    ref = quotes[0]
    print("=" * 76)
    print("期权理论定价器 (Option Pricer)")
    sym_prefix = f"Symbol={sync_info['symbol']} | " if sync_info else ""
    print(
        f"{sym_prefix}S=${ref.spot:.4f} | K=${ref.strike:.4f} | IV={ref.iv * 100:.2f}% | "
        f"r={ref.rate * 100:.2f}% | q={ref.dividend_yield * 100:.2f}% | model={ref.model}"
    )
    print(
        f"Now: {ref.valuation_time.strftime('%Y-%m-%d %H:%M %Z')} -> "
        f"Expiry: {ref.expiry_time.strftime('%Y-%m-%d %H:%M %Z')} | "
        f"Remaining: {ref.hours_to_expiry:.2f}h ({_format_duration_cn(ref.hours_to_expiry)}) | "
        f"T={ref.t_years:.6f}y"
    )
    if sync_info:
        print(
            f"Sync: {sync_info['curve_source']} ({sync_info['curve_as_of']}) | "
            f"Tenor={sync_info.get('matched_tenor_desc') or 'manual'} | "
            f"TTM Div=${sync_info['ttm_cash_dividend']:.3f}"
        )
        if sync_info.get("ex_div_notice"):
            print(f"Notice: {sync_info['ex_div_notice']}")
    print("-" * 76)
    for q in quotes:
        print(
            f"[{q.option_type.upper()} | {q.moneyness}] 理论价值=${q.fair_value:.4f} "
            f"(内在=${q.intrinsic_value:.4f} + 时间=${q.time_value:.4f}) | "
            f"合约=${q.contract_value:,.2f} | BE=${q.breakeven:.4f} | P(ITM)={q.prob_itm * 100:.2f}%"
        )
        print(
            f"  Delta={q.delta:+.4f}, Gamma={q.gamma:.6f}, Theta/d={q.theta_per_day:+.4f}, "
            f"Theta/h={q.theta_per_hour:+.5f}, Vega={q.vega:+.4f}, Rho={q.rho:+.4f}, "
            f"EarlyEx=${q.early_exercise_premium:.4f}"
        )
    if straddle is not None:
        print(
            f"[STRADDLE C+P] 理论价值=${straddle['fair_value']:.4f} "
            f"(内在=${straddle['intrinsic_value']:.4f} + 时间=${straddle['time_value']:.4f}) | "
            f"合约=${straddle['contract_value']:,.2f} | BE=[${straddle['lower_breakeven']:.2f}, ${straddle['upper_breakeven']:.2f}]"
        )
    if comparisons:
        print("-" * 76)
        for key, comp in comparisons.items():
            iv_s = f"{comp['implied_iv'] * 100:.2f}%" if comp["implied_iv"] is not None else (comp["iv_error"] or "-")
            print(
                f"[对比 {key}] 市场=${comp['market_price']:.4f} vs 理论=${comp['fair_value']:.4f} "
                f"({comp['diff']:+.4f}) | 反推IV={iv_s} | {comp['status']}"
            )
    if decay_rows:
        print("-" * 76)
        print("按小时衰减表:")
        for r in decay_rows:
            parts = [f"{r['timestamp'][:16].replace('T', ' ')} ({r['hours_remaining']:.1f}h)"]
            if "call_fair" in r:
                parts.append(f"C=${r['call_fair']:.4f} (TV=${r['call_time_value']:.4f})")
            if "put_fair" in r:
                parts.append(f"P=${r['put_fair']:.4f} (TV=${r['put_time_value']:.4f})")
            if "straddle_fair" in r:
                parts.append(f"Straddle=${r['straddle_fair']:.4f}")
            print("  " + " | ".join(parts))
    if matrix_data:
        print("-" * 76)
        print(f"情景定价矩阵 ({matrix_data['option_type'].upper()} | Spot x IV):")
        header = "Spot \\ IV | " + " | ".join(f"{v * 100:6.1f}%" for v in matrix_data["ivs"])
        print(header)
        for s_val, row_vals in zip(matrix_data["spots"], matrix_data["values"]):
            print(f"{s_val:9.2f} | " + " | ".join(f"${val:6.3f}" for val in row_vals))
    print("=" * 76)


def create_pricer_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> ThreadingHTTPServer:
    """Create a local HTTP server serving option_pricer.html and /api/market-data."""
    html_path = Path(__file__).resolve().with_name("option_pricer.html")

    class _PricerHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/option_pricer.html"):
                if not html_path.exists():
                    self._send_bytes(404, "text/plain; charset=utf-8", b"option_pricer.html not found")
                    return
                self._send_bytes(200, "text/html; charset=utf-8", html_path.read_bytes())
                return

            if parsed.path == "/api/market-data":
                qs = parse_qs(parsed.query)
                symbol = (qs.get("symbol") or ["QQQ"])[0]
                force_raw = (qs.get("force") or ["0"])[0].strip().lower()
                force = force_raw in ("1", "true", "yes")
                try:
                    data = sync_market_data(symbol=symbol, force_refresh=force, cache_path=cache_path)
                    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", payload)
                except Exception as exc:
                    err_payload = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(500, "application/json; charset=utf-8", err_payload)
                return

            self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _PricerHandler)


def _interactive_loop() -> int:
    print("进入交互式期权定价模式 (直接回车使用默认值，输入 q 退出)")
    while True:
        try:
            spot_raw = input("\n股票现价 Spot (例如 600，或 q 退出): ").strip()
            if spot_raw.lower() in ("q", "quit", "exit"):
                return 0
            spot = float(spot_raw)
            strike_raw = input(f"行权价 Strike [默认 ATM={spot}]: ").strip()
            strike = float(strike_raw) if strike_raw else spot
            iv_raw = input("隐含波动率 IV (例如 22% 或 0.22): ").strip()
            expiry_raw = input("到期时间 (例如 2026-11-27 16 或直接输入小时数如 6h): ").strip()
            now_raw = input("估值时间 [默认当前实时时间]: ").strip() or None
            tz_raw = input(f"时区 [默认 {DEFAULT_TZ}]: ").strip() or DEFAULT_TZ
            model_raw = input("模型 bsm/american [默认 bsm]: ").strip().lower() or "bsm"

            hours_arg: float | None = None
            expiry_arg: str | None = expiry_raw
            if expiry_raw.lower().endswith("h"):
                hours_arg = float(expiry_raw[:-1].strip())
                expiry_arg = None

            pair = price_pair(
                spot=spot,
                strike=strike,
                iv=iv_raw,
                expiry=expiry_arg,
                valuation_time=now_raw,
                hours_to_expiry=hours_arg,
                model=model_raw,
                tz=tz_raw,
            )
            quotes = [pair["call"], pair["put"]]
            if _HAS_RICH:
                _render_rich(quotes, pair["straddle"], {}, None, None)
            else:
                _render_plain(quotes, pair["straddle"], {}, None, None)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except Exception as exc:
            print(f"输入有误: {exc}")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="期权本身价值定价器 (支持 IV、精确到小时的到期时间、股票现价、美式/欧式模型及 QQQ/美股实时同步)"
    )
    parser.add_argument("-S", "--spot", type=float, default=None, help="股票现价 (Spot，启用 --sync 时可省略)")
    parser.add_argument("-K", "--strike", type=float, default=None, help="行权价 (Strike，默认等于 Spot 即 ATM)")
    parser.add_argument("--iv", type=str, default=None, help="隐含波动率 (例如 '22%%' 或 '0.22')")
    parser.add_argument(
        "-E",
        "--expiry",
        type=str,
        default=None,
        help="到期时间，精确到小时 (例如 '2026-11-27 16' 或 '2026-11-27 16:00')",
    )
    parser.add_argument("--now", type=str, default=None, help="估值基准时间 (默认当前实时时间)")
    parser.add_argument("--hours", type=float, default=None, help="直接指定剩余小时数 (替代 --expiry)")
    parser.add_argument("--tz", type=str, default=DEFAULT_TZ, help=f"时区 (默认 {DEFAULT_TZ})")
    parser.add_argument("-r", "--rate", type=str, default=None, help="无风险利率 (未启用 --sync 时默认 0.045)")
    parser.add_argument("-q", "--div", type=str, default=None, help="股息率 (未启用 --sync 时默认 0.0)")
    parser.add_argument("--symbol", type=str, default=None, help="美股代码 (如 QQQ, SPY, AAPL；--sync 默认 QQQ)")
    parser.add_argument("--sync", action="store_true", help="同步美国国债无风险利率曲线与标的现价/股息率")
    parser.add_argument("--sync-only", action="store_true", help="仅同步并显示美国无风险利率与标的股息率信息")
    parser.add_argument(
        "--rate-mode",
        choices=("term", "3m"),
        default="term",
        help="无风险利率匹配模式: term=按到期期限线性插值 (默认), 3m=3个月美债基准",
    )
    parser.add_argument("--force-refresh", action="store_true", help="强制跳过本地缓存并重新拉取实时数据")
    parser.add_argument("--type", choices=("both", "call", "put"), default="both", help="合约方向 (默认 both)")
    parser.add_argument("--model", choices=("bsm", "american"), default="bsm", help="定价模型 (默认 bsm)")
    parser.add_argument("--multiplier", type=float, default=DEFAULT_MULTIPLIER, help="合约乘数 (默认 100)")
    parser.add_argument("--crr-steps", type=int, default=200, help="CRR 美式二叉树步数 (默认 200)")
    parser.add_argument("--market-price", type=float, default=None, help="市场价格 (用于价差对比与反推 IV)")
    parser.add_argument("--call-price", type=float, default=None, help="Call 市场价格 (可选)")
    parser.add_argument("--put-price", type=float, default=None, help="Put 市场价格 (可选)")
    parser.add_argument("--decay", action="store_true", help="输出按小时时间价值衰减表")
    parser.add_argument("--matrix", action="store_true", help="输出 Spot x IV 情景定价矩阵")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    parser.add_argument("--ui", action="store_true", help="在默认浏览器中打开 option_pricer.html")
    parser.add_argument("--serve", action="store_true", help="启动本地 Web 服务以支持网页端实时同步 r 与 q")
    parser.add_argument("--port", type=int, default=8765, help="本地 Web 服务端口 (默认 8765)")
    parser.add_argument("--no-open", action="store_true", help="使用 --serve 时不自动打开浏览器")
    parser.add_argument("--interactive", action="store_true", help="进入交互式命令行定价模式")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = _build_arg_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    if len(raw_argv) == 0:
        if sys.stdin.isatty():
            return _interactive_loop()
        parser.print_help()
        return 0

    args = parser.parse_args(raw_argv)

    if args.serve:
        server = create_pricer_http_server("127.0.0.1", args.port)
        actual_port = server.server_address[1]
        url = f"http://127.0.0.1:{actual_port}/"
        print(f"期权定价器本地服务已启动: {url}")
        print("支持网页端一键同步美债无风险利率与 QQQ/美股股息率 (按 Ctrl+C 停止服务)")
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止本地服务。")
        finally:
            server.server_close()
        return 0

    if args.sync_only:
        sym = (args.symbol or "QQQ").strip().upper()
        market_data = sync_market_data(symbol=sym, force_refresh=args.force_refresh)
        if args.json:
            print(json.dumps(market_data, ensure_ascii=False, indent=2))
            return 0
        _render_sync_summary(market_data)
        return 0

    if args.ui:
        ui_path = Path(__file__).resolve().with_name("option_pricer.html")
        if not ui_path.exists():
            print(f"找不到 Web UI 文件: {ui_path}", file=sys.stderr)
            return 1
        webbrowser.open(ui_path.as_uri())
        print(f"已在浏览器中打开: {ui_path}")
        if args.spot is None and not args.sync:
            return 0

    if args.interactive:
        return _interactive_loop()

    if args.iv is None or (args.expiry is None and args.hours is None):
        parser.error("必须提供 --iv 以及 --expiry 或 --hours（或使用 --sync-only / --serve / --ui / --interactive）。")
    if args.spot is None and not args.sync:
        parser.error("必须提供 --spot（或配合 --sync 自动获取标的实时现价）。")

    sync_info: dict[str, Any] | None = None
    if args.sync:
        sym = (args.symbol or "QQQ").strip().upper()
        market_data = sync_market_data(symbol=sym, force_refresh=args.force_refresh)
        eq = market_data["equity"]
        curve = market_data["risk_free_curve"]
        spot = float(args.spot) if args.spot is not None else float(eq["spot"])

        _, exp_dt, _, t_years = compute_time_to_expiry(
            args.expiry, args.now, hours_to_expiry=args.hours, tz=args.tz
        )
        if args.rate is None:
            rate_match = (
                interpolate_risk_free_rate(curve["points"], t_years)
                if args.rate_mode == "term"
                else get_benchmark_rate(curve, 91)
            )
            rate = float(rate_match["continuous_rate"])
            matched_desc = str(rate_match["matched_tenor_desc"])
        else:
            rate = parse_rate_input(args.rate)
            matched_desc = "手动覆盖"

        div = float(eq["continuous_dividend_yield"]) if args.div is None else parse_rate_input(args.div)

        ex_div_notice: str | None = None
        next_ex_str = eq.get("next_ex_div_date")
        if isinstance(next_ex_str, str) and next_ex_str:
            try:
                next_ex_dt = date.fromisoformat(next_ex_str)
                if exp_dt.date() < next_ex_dt:
                    ex_div_notice = (
                        f"到期日 ({exp_dt.date().isoformat()}) 早于 {sym} 预计下次除息日 ({next_ex_str})，"
                        f"到期前无现金分红；当前按 q={div * 100:.2f}% 计算（如需对比无除息可传 -q 0）"
                    )
            except ValueError:
                pass

        sync_info = {
            "symbol": sym,
            "spot_synced": eq["spot"],
            "spot_date": eq.get("spot_date"),
            "curve_source": curve["source"],
            "curve_as_of": curve.get("as_of"),
            "rate_mode": args.rate_mode,
            "matched_tenor_desc": matched_desc,
            "resolved_rate": rate,
            "ttm_cash_dividend": eq["ttm_cash_dividend"],
            "ttm_dividend_yield": eq["ttm_dividend_yield"],
            "continuous_dividend_yield": eq["continuous_dividend_yield"],
            "resolved_div": div,
            "next_ex_div_date": next_ex_str,
            "next_ex_div_estimated": eq.get("next_ex_div_estimated"),
            "ex_div_notice": ex_div_notice,
            "from_cache": market_data.get("from_cache", False),
            "stale": market_data.get("stale", False),
            "warnings": market_data.get("warnings", []),
        }
    else:
        assert args.spot is not None
        spot = float(args.spot)
        rate = DEFAULT_RISK_FREE_RATE if args.rate is None else parse_rate_input(args.rate)
        div = DEFAULT_DIVIDEND_YIELD if args.div is None else parse_rate_input(args.div)

    strike = spot if args.strike is None else float(args.strike)

    if args.type == "both":
        pair = price_pair(
            spot=spot,
            strike=strike,
            iv=args.iv,
            expiry=args.expiry,
            valuation_time=args.now,
            hours_to_expiry=args.hours,
            rate=rate,
            dividend_yield=div,
            model=args.model,
            multiplier=args.multiplier,
            tz=args.tz,
            crr_steps=args.crr_steps,
        )
        quotes = [pair["call"], pair["put"]]
        straddle: dict[str, Any] | None = pair["straddle"]
    else:
        q_single = price_option(
            spot=spot,
            strike=strike,
            iv=args.iv,
            expiry=args.expiry,
            valuation_time=args.now,
            hours_to_expiry=args.hours,
            option_type=args.type,
            rate=rate,
            dividend_yield=div,
            model=args.model,
            multiplier=args.multiplier,
            tz=args.tz,
            crr_steps=args.crr_steps,
        )
        quotes = [q_single]
        straddle = None

    comparisons: dict[str, dict[str, Any]] = {}
    if args.market_price is not None:
        if args.type in ("call", "put"):
            comparisons[args.type.upper()] = _market_comparison(quotes[0], args.market_price, args.crr_steps)
        else:
            assert straddle is not None
            diff = args.market_price - straddle["fair_value"]
            comparisons["STRADDLE"] = {
                "market_price": args.market_price,
                "fair_value": straddle["fair_value"],
                "diff": diff,
                "diff_pct": (diff / straddle["fair_value"] * 100.0) if straddle["fair_value"] > 1e-9 else None,
                "status": (
                    f"市场高估 +${diff:.4f}" if diff > 1e-4 else (f"市场低估 ${diff:.4f}" if diff < -1e-4 else "公平")
                ),
                "implied_iv": None,
                "iv_error": "单腿反推 IV 请指定 --type call/put 或 --call-price/--put-price",
            }
    if args.call_price is not None:
        call_q = quotes[0] if quotes[0].option_type == "call" else price_option(
            spot, strike, args.iv, args.expiry, args.now, hours_to_expiry=args.hours,
            option_type="call", rate=rate, dividend_yield=div, model=args.model,
            multiplier=args.multiplier, tz=args.tz, crr_steps=args.crr_steps
        )
        comparisons["CALL"] = _market_comparison(call_q, args.call_price, args.crr_steps)
    if args.put_price is not None:
        put_q = next((q for q in quotes if q.option_type == "put"), None)
        if put_q is None:
            put_q = price_option(
                spot, strike, args.iv, args.expiry, args.now, hours_to_expiry=args.hours,
                option_type="put", rate=rate, dividend_yield=div, model=args.model,
                multiplier=args.multiplier, tz=args.tz, crr_steps=args.crr_steps
            )
        comparisons["PUT"] = _market_comparison(put_q, args.put_price, args.crr_steps)

    ref = quotes[0]
    decay_rows: list[dict[str, Any]] | None = None
    if args.decay:
        decay_rows = hourly_decay_schedule(
            spot=ref.spot,
            strike=ref.strike,
            iv=ref.iv,
            hours_to_expiry=ref.hours_to_expiry,
            option_type=args.type,
            rate=ref.rate,
            dividend_yield=ref.dividend_yield,
            model=ref.model,
            valuation_time=ref.valuation_time,
            tz=ref.timezone,
            crr_steps=args.crr_steps,
        )

    matrix_data: dict[str, Any] | None = None
    if args.matrix:
        mat_type = "straddle" if args.type == "both" else args.type
        matrix_data = sensitivity_matrix(
            spot=ref.spot,
            strike=ref.strike,
            iv=ref.iv,
            t_years=ref.t_years,
            option_type=mat_type,
            rate=ref.rate,
            dividend_yield=ref.dividend_yield,
            model=ref.model,
            crr_steps=args.crr_steps,
        )

    if args.json:
        payload: dict[str, Any] = {
            "quotes": {q.option_type: q.to_dict() for q in quotes},
            "straddle": straddle,
            "market_comparisons": comparisons or None,
            "market_sync": sync_info,
            "decay_schedule": decay_rows,
            "sensitivity_matrix": matrix_data,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if _HAS_RICH:
        _render_rich(quotes, straddle, comparisons, decay_rows, matrix_data, sync_info=sync_info)
    else:
        _render_plain(quotes, straddle, comparisons, decay_rows, matrix_data, sync_info=sync_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

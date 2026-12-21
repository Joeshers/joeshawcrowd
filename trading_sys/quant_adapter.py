"""Quantitative pricing, Greeks snapshot, scenario matrix, and Taylor PnL attribution adapter."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from market_data import (
    DEFAULT_CACHE_PATH,
    _STATIC_CURVE_FALLBACK,
    interpolate_risk_free_rate,
    sync_market_data,
)
from option_pricer import (
    HOURS_PER_YEAR,
    bsm_price_and_greeks,
    compute_time_to_expiry,
    crr_american_price_and_greeks,
    implied_volatility,
    price_option,
)
from trading_sys.models import (
    ET,
    GreeksSnapshot,
    InstrumentSpec,
    LegGreeks,
    PackageQuote,
    expiry_to_iso_date,
    utc_now,
)


def load_cached_curve_and_dividend(symbol: str, *, sync_live: bool = False) -> tuple[dict[str, Any], float, float | None]:
    """Load risk-free curve and optional cached dividend yield without blocking by default."""
    if sync_live:
        try:
            synced = sync_market_data(symbol=symbol, cache_path=DEFAULT_CACHE_PATH, force_refresh=False)
            curve = synced["risk_free_curve"]
            eq = synced["equity"]
            return curve, float(eq.get("continuous_dividend_yield", 0.0)), float(eq.get("spot", 0.0) or 0.0) or None
        except Exception:
            pass

    curve = _STATIC_CURVE_FALLBACK
    div_yield = 0.0
    spot_hint: float | None = None
    if DEFAULT_CACHE_PATH.exists():
        try:
            cached = json.loads(DEFAULT_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(cached.get("risk_free_curve"), dict) and cached["risk_free_curve"].get("points"):
                curve = cached["risk_free_curve"]
            equities = cached.get("equities") or {}
            eq = equities.get(symbol.upper())
            if isinstance(eq, dict):
                div_yield = float(eq.get("continuous_dividend_yield", 0.0))
                if eq.get("spot"):
                    spot_hint = float(eq["spot"])
        except Exception:
            pass
    return curve, div_yield, spot_hint


def _option_type_str(right: str | None) -> str:
    return "call" if str(right).upper() == "C" else "put"


def snapshot_greeks(
    instrument: InstrumentSpec,
    package_quote: PackageQuote,
    *,
    valuation_time_et: datetime | None = None,
    model: str = "bsm",
    sync_live: bool = False,
    dividend_yield_override: float | None = None,
) -> GreeksSnapshot:
    """Compute per-leg implied volatility & Greeks plus net package Greeks."""
    val_dt = valuation_time_et.astimezone(ET) if valuation_time_et else datetime.now(ET)
    curve, div_yield, _ = load_cached_curve_and_dividend(instrument.symbol, sync_live=sync_live)
    q = float(dividend_yield_override) if dividend_yield_override is not None else div_yield
    spot = float(package_quote.spot)

    leg_greeks: list[LegGreeks] = []
    net_fair = 0.0
    net_delta = 0.0
    net_gamma = 0.0
    net_theta_hr = 0.0
    net_theta_day = 0.0
    net_vega = 0.0
    ref_rate = 0.045

    for leg in instrument.legs:
        w = leg.signed_weight()
        if leg.sec_type == "STK":
            lg = LegGreeks(
                leg_key=leg.leg_key(),
                sec_type="STK",
                signed_weight=w,
                multiplier=1.0,
                iv=0.0,
                fair_value=spot,
                delta=1.0,
                gamma=0.0,
                theta_per_hour=0.0,
                theta_per_day=0.0,
                vega=0.0,
                hours_to_expiry=0.0,
                iv_fallback=False,
            )
            leg_greeks.append(lg)
            net_fair += w * spot
            net_delta += w * 1.0
            continue

        assert leg.expiry is not None and leg.strike is not None
        exp_str = f"{expiry_to_iso_date(leg.expiry)} 16:00"
        _, _, hours_rem, t_years = compute_time_to_expiry(exp_str, val_dt, tz="America/New_York")
        rate_info = interpolate_risk_free_rate(curve["points"], max(t_years, 1.0 / 365.0))
        ref_rate = float(rate_info["continuous_rate"])

        lq = package_quote.leg_quotes[leg.leg_key()]
        opt_type = _option_type_str(leg.right)
        iv_fallback = False
        solved_iv = lq.iv_hint if (lq.iv_hint and lq.iv_hint > 0) else 0.22

        if t_years > 0.0 and lq.mid > 0.0:
            try:
                solved_iv = implied_volatility(
                    market_price=lq.mid,
                    spot=spot,
                    strike=leg.strike,
                    t_years=t_years,
                    option_type=opt_type,
                    rate=ref_rate,
                    dividend_yield=q,
                    model=model,
                )
            except ValueError:
                iv_fallback = True
        else:
            iv_fallback = True

        oq = price_option(
            spot=spot,
            strike=leg.strike,
            iv=solved_iv,
            expiry=exp_str,
            valuation_time=val_dt,
            option_type=opt_type,
            rate=ref_rate,
            dividend_yield=q,
            model=model,
            allow_high_iv=True,
        )
        lg = LegGreeks(
            leg_key=leg.leg_key(),
            sec_type="OPT",
            signed_weight=w,
            multiplier=leg.multiplier,
            iv=float(oq.iv),
            fair_value=float(oq.fair_value),
            delta=float(oq.delta),
            gamma=float(oq.gamma),
            theta_per_hour=float(oq.theta_per_hour),
            theta_per_day=float(oq.theta_per_day),
            vega=float(oq.vega),
            hours_to_expiry=float(oq.hours_to_expiry),
            iv_fallback=iv_fallback,
        )
        leg_greeks.append(lg)
        net_fair += w * oq.fair_value
        net_delta += w * oq.delta
        net_gamma += w * oq.gamma
        net_theta_hr += w * oq.theta_per_hour
        net_theta_day += w * oq.theta_per_day
        net_vega += w * oq.vega

    return GreeksSnapshot(
        instrument_key=instrument.canonical_key(),
        spot=spot,
        rate=ref_rate,
        dividend_yield=q,
        model=model,
        fair_value=round(net_fair, 6),
        delta=round(net_delta, 6),
        gamma=round(net_gamma, 6),
        theta_per_hour=round(net_theta_hr, 6),
        theta_per_day=round(net_theta_day, 6),
        vega=round(net_vega, 6),
        legs=leg_greeks,
        captured_at_utc=utc_now().isoformat(),
    )


def build_scenario_matrix(
    instrument: InstrumentSpec,
    spot: float,
    leg_ivs: dict[str, float],
    *,
    valuation_time_et: datetime | None = None,
    spot_pcts: tuple[float, ...] = (-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05),
    iv_shifts: tuple[float, ...] = (-0.10, -0.05, 0.0, 0.05, 0.10),
    hours_ahead: float = 0.0,
    quantity: int = 1,
    entry_cost_per_pkg: float | None = None,
    direction: str = "LONG",
    model: str = "bsm",
) -> dict[str, Any]:
    """Generate Spot x IV theoretical value and PnL grid for STK, OPT, or 2-leg BAG."""
    val_dt = (valuation_time_et.astimezone(ET) if valuation_time_et else datetime.now(ET)) + timedelta(
        hours=float(hours_ahead)
    )
    curve, div_yield, _ = load_cached_curve_and_dividend(instrument.symbol, sync_live=False)
    spots = [round(spot * (1.0 + pct), 4) for pct in spot_pcts]
    mult = instrument.package_multiplier()
    pricer = bsm_price_and_greeks if model == "bsm" else crr_american_price_and_greeks

    leg_params: list[tuple[Any, float, float, float, float]] = []
    for leg in instrument.legs:
        if leg.sec_type == "STK":
            leg_params.append((leg, 0.0, 0.0, 0.0, 0.0))
            continue
        assert leg.expiry is not None
        exp_str = f"{expiry_to_iso_date(leg.expiry)} 16:00"
        _, _, hours_rem, t_years = compute_time_to_expiry(exp_str, val_dt, tz="America/New_York")
        rate_info = interpolate_risk_free_rate(curve["points"], max(t_years, 1.0 / 365.0))
        base_iv = float(leg_ivs.get(leg.leg_key(), 0.22))
        leg_params.append((leg, t_years, float(rate_info["continuous_rate"]), div_yield, base_iv))

    price_grid: list[list[float]] = []
    pnl_grid: list[list[float]] | None = [] if entry_cost_per_pkg is not None else None

    for s in spots:
        p_row: list[float] = []
        pnl_row: list[float] = []
        for dv in iv_shifts:
            signed_val = 0.0
            for leg, t_years, r, q, base_iv in leg_params:
                w = leg.signed_weight()
                if leg.sec_type == "STK":
                    signed_val += w * s
                else:
                    assert leg.strike is not None
                    iv_eff = max(base_iv + dv, 0.005)
                    res = pricer(s, leg.strike, t_years, iv_eff, _option_type_str(leg.right), r, q)
                    signed_val += w * float(res["price"])
            mag = abs(signed_val) if direction == "SHORT_CREDIT" and signed_val < 0 else signed_val
            p_row.append(round(mag, 4))
            if entry_cost_per_pkg is not None:
                if direction == "SHORT_CREDIT":
                    pnl = (float(entry_cost_per_pkg) - mag) * quantity * mult
                else:
                    pnl = (mag - float(entry_cost_per_pkg)) * quantity * mult
                pnl_row.append(round(pnl, 2))
        price_grid.append(p_row)
        if pnl_grid is not None:
            pnl_grid.append(pnl_row)

    return {
        "instrument_key": instrument.canonical_key(),
        "model": model,
        "valuation_time_et": val_dt.isoformat(),
        "hours_ahead": float(hours_ahead),
        "quantity": int(quantity),
        "direction": direction,
        "spot_pcts": [round(p, 4) for p in spot_pcts],
        "spots": spots,
        "iv_shifts": [round(v, 4) for v in iv_shifts],
        "values": price_grid,
        "pnl_usd": pnl_grid,
    }


def compute_pnl_attribution(
    *,
    entry_snapshot: GreeksSnapshot,
    exit_snapshot: GreeksSnapshot,
    quantity: int,
    direction: str,
    entry_staged_mid: float,
    entry_fill_price: float,
    exit_ref_mid: float,
    exit_fill_price: float,
    commission_usd: float,
    multiplier: float,
) -> dict[str, Any]:
    """Second-order Taylor Greeks attribution + slippage + exact net PnL identity."""
    t0 = datetime.fromisoformat(entry_snapshot.captured_at_utc)
    t1 = datetime.fromisoformat(exit_snapshot.captured_at_utc)
    dt_hours = max(0.0, (t1 - t0).total_seconds() / 3600.0)
    d_spot = float(exit_snapshot.spot) - float(entry_snapshot.spot)

    exit_by_key = {l.leg_key: l for l in exit_snapshot.legs}

    delta_pnl = 0.0
    gamma_pnl = 0.0
    theta_pnl = 0.0
    vega_pnl = 0.0

    for l0 in entry_snapshot.legs:
        l1 = exit_by_key.get(l0.leg_key)
        q_signed = l0.signed_weight * int(quantity)
        scale = q_signed * float(l0.multiplier)
        delta_pnl += scale * l0.delta * d_spot
        gamma_pnl += scale * 0.5 * l0.gamma * (d_spot ** 2)
        theta_pnl += scale * l0.theta_per_hour * dt_hours
        iv_1 = l1.iv if l1 is not None else l0.iv
        # option_pricer.py quotes vega per 1 IV percentage point (0.01), while iv is decimal.
        d_iv_pts = (iv_1 - l0.iv) * 100.0
        vega_pnl += scale * l0.vega * d_iv_pts

    dir_up = direction.strip().upper()
    qty_mult = float(quantity) * float(multiplier)
    if dir_up == "SHORT_CREDIT":
        gross_fill_pnl = (float(entry_fill_price) - float(exit_fill_price)) * qty_mult
        gross_mid_pnl = (float(entry_staged_mid) - float(exit_ref_mid)) * qty_mult
        entry_slippage = (float(entry_fill_price) - float(entry_staged_mid)) * qty_mult
        exit_slippage = (float(exit_ref_mid) - float(exit_fill_price)) * qty_mult
    else:
        gross_fill_pnl = (float(exit_fill_price) - float(entry_fill_price)) * qty_mult
        gross_mid_pnl = (float(exit_ref_mid) - float(entry_staged_mid)) * qty_mult
        entry_slippage = (float(entry_staged_mid) - float(entry_fill_price)) * qty_mult
        exit_slippage = (float(exit_fill_price) - float(exit_ref_mid)) * qty_mult

    total_slippage = entry_slippage + exit_slippage
    explained_theo = delta_pnl + gamma_pnl + theta_pnl + vega_pnl
    higher_order_residual = gross_mid_pnl - explained_theo
    net_realized_pnl = gross_fill_pnl - float(commission_usd)

    return {
        "dt_hours": round(dt_hours, 4),
        "d_spot": round(d_spot, 4),
        "delta_pnl_usd": round(delta_pnl, 6),
        "gamma_pnl_usd": round(gamma_pnl, 6),
        "theta_pnl_usd": round(theta_pnl, 6),
        "vega_pnl_usd": round(vega_pnl, 6),
        "explained_theo_pnl_usd": round(explained_theo, 6),
        "higher_order_residual_usd": round(higher_order_residual, 6),
        "entry_slippage_usd": round(entry_slippage, 6),
        "exit_slippage_usd": round(exit_slippage, 6),
        "total_slippage_usd": round(total_slippage, 6),
        "gross_mid_pnl_usd": round(gross_mid_pnl, 6),
        "gross_fill_pnl_usd": round(gross_fill_pnl, 6),
        "commission_usd": round(float(commission_usd), 6),
        "net_realized_pnl_usd": round(net_realized_pnl, 6),
    }

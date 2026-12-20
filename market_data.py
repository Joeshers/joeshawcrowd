"""US Market & QQQ Live Risk-Free Rate Curve and Dividend Yield Synchronization.

Data sources:
- US Risk-Free Yield Curve: Federal Reserve FRED CSV (SOFR, DGS1MO, DGS3MO, DGS6MO, DGS1)
  with Yahoo Finance (^IRX 13-week T-Bill) fallback, converted to continuous compounding.
- QQQ / US Equity Dividends & Spot: Yahoo Finance (`yfinance`) trailing 12-month (TTM) actual
  cash dividend history divided by current spot price, converted to continuous dividend yield.
"""

from __future__ import annotations

import math
import os
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
import yfinance as yf

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "data" / "us_market_rates.json"
DEFAULT_CACHE_TTL_HOURS = 6.0

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRED_SERIES: tuple[tuple[str, str, int, str], ...] = (
    ("SOFR", "SOFR (O/N)", 1, "sofr"),
    ("DGS1MO", "1M Treasury", 30, "bey"),
    ("DGS3MO", "3M Treasury", 91, "bey"),
    ("DGS6MO", "6M Treasury", 182, "bey"),
    ("DGS1", "1Y Treasury", 365, "bey"),
)

_STATIC_CURVE_FALLBACK: dict[str, Any] = {
    "source": "Static Fallback (Offline)",
    "fetched_at": "2026-11-22T00:00:00+00:00",
    "as_of": "2026-11-19",
    "points": [
        {
            "series_id": "SOFR",
            "label": "SOFR (O/N)",
            "tenor_days": 1,
            "tenor_years": 1.0 / 365.0,
            "nominal_yield": 0.0391,
            "continuous_rate": 365.0 * math.log(1.0 + 0.0391 / 360.0),
            "as_of": "2026-11-19",
        },
        {
            "series_id": "DGS1MO",
            "label": "1M Treasury",
            "tenor_days": 30,
            "tenor_years": 30.0 / 365.0,
            "nominal_yield": 0.0420,
            "continuous_rate": 2.0 * math.log(1.0 + 0.0420 / 2.0),
            "as_of": "2026-11-19",
        },
        {
            "series_id": "DGS3MO",
            "label": "3M Treasury",
            "tenor_days": 91,
            "tenor_years": 91.0 / 365.0,
            "nominal_yield": 0.0434,
            "continuous_rate": 2.0 * math.log(1.0 + 0.0434 / 2.0),
            "as_of": "2026-11-19",
        },
        {
            "series_id": "DGS6MO",
            "label": "6M Treasury",
            "tenor_days": 182,
            "tenor_years": 182.0 / 365.0,
            "nominal_yield": 0.0442,
            "continuous_rate": 2.0 * math.log(1.0 + 0.0442 / 2.0),
            "as_of": "2026-11-19",
        },
        {
            "series_id": "DGS1",
            "label": "1Y Treasury",
            "tenor_days": 365,
            "tenor_years": 1.0,
            "nominal_yield": 0.0462,
            "continuous_rate": 2.0 * math.log(1.0 + 0.0462 / 2.0),
            "as_of": "2026-11-19",
        },
    ],
}


def sofr_to_continuous(nominal_dec: float) -> float:
    """Convert overnight SOFR (Act/360 daily compounded quote) to continuous compounding."""
    if not math.isfinite(nominal_dec) or 1.0 + nominal_dec / 360.0 <= 0.0:
        raise ValueError(f"Invalid SOFR yield: {nominal_dec}")
    return 365.0 * math.log(1.0 + nominal_dec / 360.0)


def bey_to_continuous(nominal_dec: float) -> float:
    """Convert semiannual Bond Equivalent Yield (CMT) to continuous compounding."""
    if not math.isfinite(nominal_dec) or 1.0 + nominal_dec / 2.0 <= 0.0:
        raise ValueError(f"Invalid BEY yield: {nominal_dec}")
    return 2.0 * math.log(1.0 + nominal_dec / 2.0)


def tbill_discount_to_continuous(discount_dec: float, days: int = 91) -> float:
    """Convert T-Bill bank discount quote (e.g. ^IRX 91d) to continuous compounding."""
    if days <= 0 or not math.isfinite(discount_dec):
        raise ValueError(f"Invalid T-Bill discount inputs: {discount_dec}, days={days}")
    price_factor = 1.0 - discount_dec * (days / 360.0)
    if price_factor <= 0.0:
        raise ValueError(f"Invalid T-Bill price factor <= 0 for discount={discount_dec}")
    return -(365.0 / days) * math.log(price_factor)


def _convert_yield(nominal_dec: float, conv_kind: str) -> float:
    if conv_kind == "sofr":
        return sofr_to_continuous(nominal_dec)
    if conv_kind == "bey":
        return bey_to_continuous(nominal_dec)
    if conv_kind == "tbill":
        return tbill_discount_to_continuous(nominal_dec, days=91)
    raise ValueError(f"Unknown rate conversion kind: {conv_kind}")


def fetch_fred_series(series_id: str, timeout: float = 8.0) -> tuple[str, float]:
    """Fetch the latest valid observation (date_str, decimal_yield) from FRED CSV."""
    url = FRED_CSV_URL.format(series_id=series_id)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    lines = resp.text.strip().splitlines()
    for line in reversed(lines):
        if not line or line.startswith("DATE") or line.startswith("observation_date"):
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        obs_date = parts[0].strip()
        raw_val = parts[1].strip()
        if not raw_val or raw_val == ".":
            continue
        try:
            val_pct = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val_pct):
            return obs_date, val_pct / 100.0

    raise RuntimeError(f"No valid observations found in FRED series {series_id}")


def _fetch_irx_fallback() -> dict[str, Any]:
    ticker = yf.Ticker("^IRX")
    hist = ticker.history(period="5d")
    if hist is None or hist.empty:
        raise RuntimeError("Yahoo Finance ^IRX returned empty history.")
    close_val = float(hist["Close"].iloc[-1])
    if not math.isfinite(close_val):
        raise RuntimeError("Yahoo Finance ^IRX close price is non-finite.")
    discount_dec = close_val / 100.0
    obs_date = hist.index[-1].date().isoformat()
    cont_r = tbill_discount_to_continuous(discount_dec, days=91)
    return {
        "source": "Yahoo Finance (^IRX)",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "as_of": obs_date,
        "points": [
            {
                "series_id": "^IRX",
                "label": "3M T-Bill (^IRX)",
                "tenor_days": 91,
                "tenor_years": 91.0 / 365.0,
                "nominal_yield": discount_dec,
                "continuous_rate": cont_r,
                "as_of": obs_date,
            }
        ],
    }


def fetch_us_risk_free_curve(timeout: float = 8.0) -> dict[str, Any]:
    """Fetch US risk-free term structure from FRED with ^IRX fallback."""
    points: list[dict[str, Any]] = []
    errors: list[str] = []

    def _task(spec: tuple[str, str, int, str]) -> dict[str, Any]:
        sid, label, days, conv = spec
        obs_date, nom_dec = fetch_fred_series(sid, timeout=timeout)
        cont_r = _convert_yield(nom_dec, conv)
        return {
            "series_id": sid,
            "label": label,
            "tenor_days": days,
            "tenor_years": days / 365.0,
            "nominal_yield": nom_dec,
            "continuous_rate": cont_r,
            "as_of": obs_date,
        }

    with ThreadPoolExecutor(max_workers=len(FRED_SERIES)) as pool:
        futures = [pool.submit(_task, spec) for spec in FRED_SERIES]
        for spec, fut in zip(FRED_SERIES, futures):
            try:
                points.append(fut.result())
            except Exception as exc:
                errors.append(f"{spec[0]}: {exc}")

    if points:
        points.sort(key=lambda p: p["tenor_days"])
        latest_obs = max(str(p["as_of"]) for p in points)
        return {
            "source": "FRED (Federal Reserve)",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "as_of": latest_obs,
            "points": points,
        }

    try:
        return _fetch_irx_fallback()
    except Exception as exc:
        raise RuntimeError(
            f"All US risk-free curve sources failed. FRED errors: {errors}; ^IRX error: {exc}"
        ) from exc


def interpolate_risk_free_rate(curve_points: list[dict[str, Any]], t_years: float) -> dict[str, Any]:
    """Linearly interpolate continuous risk-free rate across the Treasury curve."""
    if not curve_points:
        raise ValueError("curve_points cannot be empty.")
    t_clamped = max(float(t_years), 0.0)
    pts = sorted(curve_points, key=lambda p: float(p["tenor_years"]))

    first = pts[0]
    last = pts[-1]
    if len(pts) == 1 or t_clamped <= float(first["tenor_years"]):
        return {
            "continuous_rate": float(first["continuous_rate"]),
            "nominal_yield": float(first["nominal_yield"]),
            "matched_tenor_desc": str(first["label"]),
            "as_of": str(first.get("as_of", "")),
        }
    if t_clamped >= float(last["tenor_years"]):
        return {
            "continuous_rate": float(last["continuous_rate"]),
            "nominal_yield": float(last["nominal_yield"]),
            "matched_tenor_desc": str(last["label"]),
            "as_of": str(last.get("as_of", "")),
        }

    for i in range(len(pts) - 1):
        p_lo = pts[i]
        p_hi = pts[i + 1]
        t_lo = float(p_lo["tenor_years"])
        t_hi = float(p_hi["tenor_years"])
        if t_lo <= t_clamped <= t_hi:
            if abs(t_clamped - t_lo) <= 1e-12:
                return {
                    "continuous_rate": float(p_lo["continuous_rate"]),
                    "nominal_yield": float(p_lo["nominal_yield"]),
                    "matched_tenor_desc": str(p_lo["label"]),
                    "as_of": str(p_lo.get("as_of", "")),
                }
            if abs(t_clamped - t_hi) <= 1e-12:
                return {
                    "continuous_rate": float(p_hi["continuous_rate"]),
                    "nominal_yield": float(p_hi["nominal_yield"]),
                    "matched_tenor_desc": str(p_hi["label"]),
                    "as_of": str(p_hi.get("as_of", "")),
                }
            w = (t_clamped - t_lo) / (t_hi - t_lo)
            cont = float(p_lo["continuous_rate"]) + w * (
                float(p_hi["continuous_rate"]) - float(p_lo["continuous_rate"])
            )
            nom = float(p_lo["nominal_yield"]) + w * (
                float(p_hi["nominal_yield"]) - float(p_lo["nominal_yield"])
            )
            as_of = max(str(p_lo.get("as_of", "")), str(p_hi.get("as_of", "")))
            return {
                "continuous_rate": cont,
                "nominal_yield": nom,
                "matched_tenor_desc": f"{p_lo['label']} ~ {p_hi['label']}",
                "as_of": as_of,
            }

    return {
        "continuous_rate": float(last["continuous_rate"]),
        "nominal_yield": float(last["nominal_yield"]),
        "matched_tenor_desc": str(last["label"]),
        "as_of": str(last.get("as_of", "")),
    }


def get_benchmark_rate(curve: dict[str, Any], target_days: int = 91) -> dict[str, Any]:
    """Return the curve point closest to `target_days` (default 3M Treasury)."""
    pts = curve.get("points") or []
    if not pts:
        raise ValueError("Yield curve contains no points.")
    best = min(pts, key=lambda p: abs(int(p["tenor_days"]) - target_days))
    return {
        "continuous_rate": float(best["continuous_rate"]),
        "nominal_yield": float(best["nominal_yield"]),
        "matched_tenor_desc": str(best["label"]),
        "as_of": str(best.get("as_of", curve.get("as_of", ""))),
        "tenor_days": int(best["tenor_days"]),
    }


def estimate_qqq_next_ex_div(ref_date: date) -> date:
    """Compute the Monday following the 3rd Friday of Mar/Jun/Sep/Dec strictly after `ref_date`."""
    for year in (ref_date.year, ref_date.year + 1):
        for month in (3, 6, 9, 12):
            d1 = date(year, month, 1)
            first_fri_offset = (4 - d1.weekday()) % 7
            third_fri = d1 + timedelta(days=first_fri_offset + 14)
            ex_monday = third_fri + timedelta(days=3)
            if ex_monday > ref_date:
                return ex_monday
    raise RuntimeError(f"Failed to compute QQQ ex-div date after {ref_date}")


def compute_ttm_dividends(dividends: list[tuple[date, float]], ref_date: date) -> dict[str, Any]:
    """Compute trailing 12-month cash dividends with a quarterly calendar-drift guard."""
    cutoff = ref_date - timedelta(days=365)
    cleaned = sorted(
        ((dt, float(amt)) for dt, amt in dividends if amt > 0.0 and cutoff < dt <= ref_date),
        key=lambda item: item[0],
    )

    if len(cleaned) == 5:
        gaps = [(cleaned[i + 1][0] - cleaned[i][0]).days for i in range(4)]
        med_gap = statistics.median(gaps)
        if 75.0 <= med_gap <= 105.0:
            cleaned = cleaned[-4:]

    count = len(cleaned)
    if count == 0:
        frequency = "none"
    elif count >= 10:
        frequency = "monthly"
    elif 3 <= count <= 5:
        gaps = [(cleaned[i + 1][0] - cleaned[i][0]).days for i in range(count - 1)]
        med_gap = statistics.median(gaps)
        frequency = "quarterly" if 70.0 <= med_gap <= 110.0 else "irregular"
    elif count == 2:
        gaps = (cleaned[1][0] - cleaned[0][0]).days
        frequency = "semi-annual" if 150 <= gaps <= 215 else "irregular"
    elif count == 1:
        frequency = "annual"
    else:
        frequency = "irregular"

    ttm_cash = sum(amt for _, amt in cleaned)
    return {
        "ttm_cash": float(ttm_cash),
        "payment_count": count,
        "recent_payments": [{"date": dt.isoformat(), "amount": float(amt)} for dt, amt in cleaned],
        "frequency": frequency,
    }


def _extract_calendar_ex_div(calendar: Any, ref_date: date) -> date | None:
    if not isinstance(calendar, dict):
        return None
    raw = calendar.get("Ex-Dividend Date")
    if raw is None:
        return None
    cand: date | None = None
    if isinstance(raw, datetime):
        cand = raw.date()
    elif isinstance(raw, date):
        cand = raw
    elif isinstance(raw, str):
        try:
            cand = date.fromisoformat(raw.strip()[:10])
        except ValueError:
            cand = None
    if cand is not None and cand > ref_date:
        return cand
    return None


def fetch_equity_dividend_data(symbol: str = "QQQ") -> dict[str, Any]:
    """Fetch current spot price and TTM cash dividend yield for a US ticker via yfinance."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")

    ticker = yf.Ticker(sym)
    hist = ticker.history(period="5d")

    info: dict[str, Any] = {}
    try:
        raw_info = ticker.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:
        info = {}

    if hist is not None and not hist.empty:
        spot = float(hist["Close"].iloc[-1])
        spot_date = hist.index[-1].date()
    else:
        fallback_px = info.get("regularMarketPrice") or info.get("previousClose")
        if fallback_px is None or not math.isfinite(float(fallback_px)):
            raise RuntimeError(f"Could not obtain spot price for {sym} from Yahoo Finance.")
        spot = float(fallback_px)
        spot_date = date.today()

    if spot <= 0.0 or not math.isfinite(spot):
        raise RuntimeError(f"Invalid spot price {spot} for {sym}.")

    div_pairs: list[tuple[date, float]] = []
    try:
        divs = ticker.dividends
        if divs is not None and not divs.empty:
            for idx, val in divs.items():
                amt = float(val)
                if math.isfinite(amt) and amt > 0.0:
                    div_pairs.append((idx.date(), amt))
    except Exception:
        div_pairs = []

    ttm_stats = compute_ttm_dividends(div_pairs, spot_date)
    ttm_yield = ttm_stats["ttm_cash"] / spot
    continuous_yield = math.log(1.0 + ttm_yield) if ttm_yield > 0.0 else 0.0

    next_ex_date: date | None = None
    raw_ex_ts = info.get("exDividendDate")
    if isinstance(raw_ex_ts, (int, float)) and math.isfinite(float(raw_ex_ts)):
        try:
            cand_dt = datetime.fromtimestamp(float(raw_ex_ts), tz=timezone.utc).date()
            if cand_dt > spot_date:
                next_ex_date = cand_dt
        except (ValueError, OSError, OverflowError):
            next_ex_date = None

    if next_ex_date is None and str(info.get("quoteType", "")).upper() == "EQUITY":
        try:
            next_ex_date = _extract_calendar_ex_div(ticker.calendar, spot_date)
        except Exception:
            next_ex_date = None

    next_ex_estimated = False
    if next_ex_date is None:
        if sym == "QQQ":
            next_ex_date = estimate_qqq_next_ex_div(spot_date)
            next_ex_estimated = True
        elif ttm_stats["frequency"] == "quarterly" and ttm_stats["recent_payments"]:
            last_dt = date.fromisoformat(ttm_stats["recent_payments"][-1]["date"])
            cand = last_dt + timedelta(days=91)
            while cand <= spot_date:
                cand += timedelta(days=91)
            next_ex_date = cand
            next_ex_estimated = True

    reported_yield: float | None = None
    raw_y = info.get("yield")
    if isinstance(raw_y, (int, float)) and math.isfinite(float(raw_y)) and float(raw_y) >= 0.0:
        reported_yield = float(raw_y)

    return {
        "symbol": sym,
        "source": "Yahoo Finance (yfinance)",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "spot": spot,
        "spot_date": spot_date.isoformat(),
        "ttm_cash_dividend": ttm_stats["ttm_cash"],
        "ttm_dividend_yield": ttm_yield,
        "continuous_dividend_yield": continuous_yield,
        "dividend_frequency": ttm_stats["frequency"],
        "payment_count": ttm_stats["payment_count"],
        "recent_payments": ttm_stats["recent_payments"],
        "next_ex_div_date": next_ex_date.isoformat() if next_ex_date is not None else None,
        "next_ex_div_estimated": next_ex_estimated,
        "reported_yield": reported_yield,
    }


def _is_fresh(entry: dict[str, Any] | None, ttl_hours: float, now_utc: datetime) -> bool:
    if not isinstance(entry, dict):
        return False
    raw_ts = entry.get("fetched_at")
    if not isinstance(raw_ts, str):
        return False
    try:
        dt = datetime.fromisoformat(raw_ts)
    except ValueError:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    age_secs = (now_utc - dt.astimezone(timezone.utc)).total_seconds()
    return 0.0 <= age_secs <= ttl_hours * 3600.0


def _read_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {"schema_version": 1, "symbols": {}}
    try:
        import json

        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("symbols", {})
            return data
    except Exception:
        pass
    return {"schema_version": 1, "symbols": {}}


def _write_cache_atomic(cache_path: Path, payload: dict[str, Any]) -> None:
    import json

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_rates_", suffix=".json", dir=str(cache_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, cache_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _static_equity_fallback(symbol: str) -> dict[str, Any]:
    sym = symbol.upper()
    if sym == "QQQ":
        spot = 608.45
        ttm_cash = 3.091
        ttm_y = ttm_cash / spot
        cont_q = math.log(1.0 + ttm_y)
        return {
            "symbol": "QQQ",
            "source": "Static Fallback (Offline)",
            "fetched_at": "2026-11-22T00:00:00+00:00",
            "spot": spot,
            "spot_date": "2026-11-20",
            "ttm_cash_dividend": ttm_cash,
            "ttm_dividend_yield": ttm_y,
            "continuous_dividend_yield": cont_q,
            "dividend_frequency": "quarterly",
            "payment_count": 4,
            "recent_payments": [
                {"date": "2025-12-22", "amount": 0.794},
                {"date": "2026-03-23", "amount": 0.733},
                {"date": "2026-06-22", "amount": 0.813},
                {"date": "2026-09-21", "amount": 0.751},
            ],
            "next_ex_div_date": "2026-12-21",
            "next_ex_div_estimated": True,
            "reported_yield": 0.0045,
        }
    return {
        "symbol": sym,
        "source": "Static Fallback (Offline)",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "spot": 100.0,
        "spot_date": date.today().isoformat(),
        "ttm_cash_dividend": 0.0,
        "ttm_dividend_yield": 0.0,
        "continuous_dividend_yield": 0.0,
        "dividend_frequency": "none",
        "payment_count": 0,
        "recent_payments": [],
        "next_ex_div_date": None,
        "next_ex_div_estimated": False,
        "reported_yield": None,
    }


def sync_market_data(
    symbol: str = "QQQ",
    *,
    force_refresh: bool = False,
    cache_ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> dict[str, Any]:
    """Synchronize US Treasury risk-free curve and target symbol dividend/spot with local caching."""
    sym = symbol.strip().upper() or "QQQ"
    now_utc = datetime.now(timezone.utc)
    cache = _read_cache(cache_path)

    warnings: list[str] = []
    cache_dirty = False
    curve_from_cache = False
    eq_from_cache = False
    stale = False

    cached_curve = cache.get("risk_free_curve")
    if not force_refresh and _is_fresh(cached_curve, cache_ttl_hours, now_utc):
        curve = cached_curve
        curve_from_cache = True
    else:
        try:
            curve = fetch_us_risk_free_curve()
            cache["risk_free_curve"] = curve
            cache_dirty = True
        except Exception as exc:
            stale = True
            if isinstance(cached_curve, dict) and cached_curve.get("points"):
                curve = cached_curve
                curve_from_cache = True
                warnings.append(f"美债利率实时同步失败，已回退本地缓存 ({exc})")
            else:
                curve = _STATIC_CURVE_FALLBACK
                warnings.append(f"美债利率实时同步失败且无缓存，已使用离线基准 ({exc})")

    symbols_map = cache.setdefault("symbols", {})
    cached_eq = symbols_map.get(sym)
    if not force_refresh and _is_fresh(cached_eq, cache_ttl_hours, now_utc):
        equity = cached_eq
        eq_from_cache = True
    else:
        try:
            equity = fetch_equity_dividend_data(sym)
            symbols_map[sym] = equity
            cache_dirty = True
        except Exception as exc:
            stale = True
            if isinstance(cached_eq, dict) and "spot" in cached_eq:
                equity = cached_eq
                eq_from_cache = True
                warnings.append(f"{sym} 分红与现价同步失败，已回退本地缓存 ({exc})")
            else:
                equity = _static_equity_fallback(sym)
                warnings.append(f"{sym} 分红与现价同步失败且无缓存，已使用离线基准 ({exc})")

    if cache_dirty:
        try:
            _write_cache_atomic(cache_path, cache)
        except Exception as exc:
            warnings.append(f"缓存写入失败 ({exc})")

    return {
        "symbol": sym,
        "synced_at": now_utc.isoformat(),
        "from_cache": curve_from_cache and eq_from_cache,
        "stale": stale,
        "warnings": warnings,
        "risk_free_curve": curve,
        "equity": equity,
    }

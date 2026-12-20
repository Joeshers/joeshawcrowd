"""Two-Week Evolution Analysis of NVDA Trade Crowding (2026-12-04 to 2026-12-18).

Tracks day-by-day and 3-phase changes across:
  1. Underlying volatility (RV5/RV10/TWS IV/1Y pct) and NVDA/QQQ dispersion;
  2. Leveraged ETF (NVDL+NVDX) 2x effective turnover share and 15:30-16:00 ET rebalance flow;
  3. Reconstructed historical option surface (2027-01-15 monthly & 2026-12-31 near-dated)
     via IBKR TWS 1-hour MIDPOINT/TRADES bars + option_pricer.py BSM inversion;
  4. Multi-scale higher-order tensor crowding (W=130 10d vs W=65 5d pure-December,
     plus Downside Co-Liquidation vs Upside Co-Squeeze distinct-triple tensors,
     and explicit roll-off attribution for the 2026-11-23 +31.48% jump).

Outputs:
  - data/nvda_crowding/nvda_2week_daily_evolution.csv
  - output/nvda_2week_evolution.json
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from ib_insync import IB, Option, Stock

from connect_tws import connect_tws
from market_data import DEFAULT_CACHE_PATH, interpolate_risk_free_rate
from option_pricer import bsm_price_and_greeks, compute_time_to_expiry, implied_volatility

ET = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "nvda_crowding"
OUT_JSON = BASE_DIR / "output" / "nvda_2week_evolution.json"
OUT_CSV = DATA_DIR / "nvda_2week_daily_evolution.csv"

TWS_CLIENT_ID = 39
WINDOW_START = "2026-12-04"
WINDOW_END = "2026-12-18"
UNIVERSE: tuple[str, ...] = ("NVDA", "AVGO", "AMD", "TSM", "MSFT", "SMH", "QQQ")

MONTHLY_EXP = "20270115"
MONTHLY_EXP_ISO = "2027-01-15"
MONTHLY_STRIKES: tuple[float, ...] = (110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160)

NEAR_EXP = "20261231"
NEAR_EXP_ISO = "2026-12-31"
NEAR_STRIKES: tuple[float, ...] = (115, 120, 125, 130, 135, 140, 145, 150)

PHASES: list[dict[str, Any]] = [
    {
        "id": "phase_1",
        "name": "Phase 1: Post-Breakdown High-Beta De-Risking",
        "start": "2026-12-04",
        "end": "2026-12-09",
    },
    {
        "id": "phase_2",
        "name": "Phase 2: Pairwise Decoupling & $118.25 Capitulation Washout",
        "start": "2026-12-10",
        "end": "2026-12-16",
    },
    {
        "id": "phase_3",
        "name": "Phase 3: Violent V-Reversal Squeeze & Short-Dated Call Chasing",
        "start": "2026-12-17",
        "end": "2026-12-18",
    },
]


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, 8) if math.isfinite(v) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _to_et_timestamp(val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        return ts.tz_localize(ET)
    return ts.tz_convert(ET)


def _load_rates() -> tuple[dict[str, Any] | None, float]:
    if not DEFAULT_CACHE_PATH.exists():
        return None, 0.00537
    data = json.loads(DEFAULT_CACHE_PATH.read_text(encoding="utf-8"))
    curve = data.get("risk_free_curve")
    q = float(((data.get("symbols") or {}).get("NVDA") or {}).get("continuous_dividend_yield") or 0.00537)
    return curve, q


def _interp_rate(curve: dict[str, Any] | None, t_years: float, fallback: float = 0.0437) -> float:
    if not curve or not curve.get("points"):
        return fallback
    try:
        return float(interpolate_risk_free_rate(curve, max(t_years, 1.0 / 365.0))["continuous_rate"])
    except Exception:
        return fallback


def _pct_rank_array(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr)
    vals = arr[mask]
    if vals.size == 0:
        return out
    sorted_vals = np.sort(vals)
    ranks = np.searchsorted(sorted_vals, vals, side="right") / vals.size * 100.0
    out[mask] = ranks
    return out


def _tws_daily_series(ib: IB, symbol: str, what_to_show: str, duration: str = "1 Y") -> pd.Series:
    c = Stock(symbol, "SMART", "USD")
    q = ib.qualifyContracts(c)
    if not q:
        return pd.Series(dtype=float)
    bars = ib.reqHistoricalData(
        q[0],
        endDateTime="",
        durationStr=duration,
        barSizeSetting="1 day",
        whatToShow=what_to_show,
        useRTH=True,
        formatDate=1,
    )
    time.sleep(0.20)
    if not bars:
        return pd.Series(dtype=float)
    idx = [pd.Timestamp(b.date).strftime("%Y-%m-%d") for b in bars]
    vals = [float(b.close) for b in bars]
    s = pd.Series(vals, index=pd.Index(idx, name="date"), name=f"{symbol}_{what_to_show}")
    return s[~s.index.duplicated(keep="last")].sort_index()


def _yf_30m_late_share(symbol: str, period: str = "60d") -> pd.Series:
    df = yf.Ticker(symbol).history(period=period, interval="30m", auto_adjust=True, prepost=False)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    idx = df.index
    idx = idx.tz_localize(ET) if idx.tz is None else idx.tz_convert(ET)
    df = df.copy()
    df.index = idx
    mask = ((df.index.hour > 9) | ((df.index.hour == 9) & (df.index.minute >= 30))) & (df.index.hour < 16)
    df = df.loc[mask]
    df["date"] = df.index.strftime("%Y-%m-%d")
    df["is_last_30m"] = (df.index.hour == 15) & (df.index.minute >= 30)
    tot = df.groupby("date")["Volume"].sum()
    last = df.loc[df["is_last_30m"]].groupby("date")["Volume"].sum()
    return (last.reindex(tot.index).fillna(0.0) / tot.replace(0.0, np.nan) * 100.0).dropna()


# ---------------------------------------------------------------------------
# Stage 2.1: Daily Volatility, Dispersion & Leveraged-ETF Flow
# ---------------------------------------------------------------------------
def stage_daily_vol_dispersion_etf(ib: IB) -> tuple[pd.DataFrame, dict[str, float]]:
    print("[Stage 2.1] Pulling 1Y daily volatility, dispersion, and leveraged-ETF flow...")
    nvda_iv = _tws_daily_series(ib, "NVDA", "OPTION_IMPLIED_VOLATILITY", "1 Y")
    qqq_iv = _tws_daily_series(ib, "QQQ", "OPTION_IMPLIED_VOLATILITY", "1 Y")

    yf_daily: dict[str, pd.DataFrame] = {}
    for sym in ("NVDA", "NVDL", "NVDX"):
        df = yf.Ticker(sym).history(period="1y", auto_adjust=True)
        df.index = pd.Index([pd.Timestamp(d).strftime("%Y-%m-%d") for d in df.index], name="date")
        yf_daily[sym] = df

    nvda = yf_daily["NVDA"].copy()
    nvda["ret_pct"] = nvda["Close"].pct_change() * 100.0
    nvda["log_ret"] = np.log(nvda["Close"] / nvda["Close"].shift(1))
    nvda["rv_5d_pct"] = nvda["log_ret"].rolling(5).std(ddof=1) * math.sqrt(252.0) * 100.0
    nvda["rv_10d_pct"] = nvda["log_ret"].rolling(10).std(ddof=1) * math.sqrt(252.0) * 100.0
    nvda["dvol_b"] = nvda["Close"] * nvda["Volume"] / 1e9

    nvdl_dvol = (yf_daily["NVDL"]["Close"] * yf_daily["NVDL"]["Volume"]).reindex(nvda.index)
    nvdx_dvol = (yf_daily["NVDX"]["Close"] * yf_daily["NVDX"]["Volume"]).reindex(nvda.index)
    comb_eff_share = (2.0 * (nvdl_dvol.fillna(0.0) + nvdx_dvol.fillna(0.0))) / (nvda["dvol_b"] * 1e9) * 100.0

    # Trailing 1Y empirical percentile as of each day (using expanding 1Y lookback up to 252 obs)
    iv_aligned = pd.concat([nvda_iv.rename("nvda_iv"), qqq_iv.rename("qqq_iv")], axis=1).sort_index()
    iv_aligned["iv_ratio"] = iv_aligned["nvda_iv"] / iv_aligned["qqq_iv"]

    nvda_iv_pct_trail: dict[str, float] = {}
    iv_ratio_pct_trail: dict[str, float] = {}
    comb_etf_pct_trail: dict[str, float] = {}

    dates_all = list(iv_aligned.index)
    for idx_i, d in enumerate(dates_all):
        hist_iv = iv_aligned["nvda_iv"].iloc[max(0, idx_i - 251) : idx_i + 1].dropna().values
        hist_rat = iv_aligned["iv_ratio"].iloc[max(0, idx_i - 251) : idx_i + 1].dropna().values
        if hist_iv.size > 0 and math.isfinite(iv_aligned["nvda_iv"].iloc[idx_i]):
            nvda_iv_pct_trail[d] = float(np.mean(hist_iv <= iv_aligned["nvda_iv"].iloc[idx_i]) * 100.0)
        if hist_rat.size > 0 and math.isfinite(iv_aligned["iv_ratio"].iloc[idx_i]):
            iv_ratio_pct_trail[d] = float(np.mean(hist_rat <= iv_aligned["iv_ratio"].iloc[idx_i]) * 100.0)

    etf_dates = list(comb_eff_share.index)
    for idx_i, d in enumerate(etf_dates):
        hist_e = comb_eff_share.iloc[max(0, idx_i - 251) : idx_i + 1].dropna().values
        if hist_e.size > 0 and math.isfinite(comb_eff_share.iloc[idx_i]):
            comb_etf_pct_trail[d] = float(np.mean(hist_e <= comb_eff_share.iloc[idx_i]) * 100.0)

    nvda_late = _yf_30m_late_share("NVDA", "60d")
    nvdl_late = _yf_30m_late_share("NVDL", "60d")

    target_dates = [d for d in nvda.index if WINDOW_START <= d <= WINDOW_END]
    rows: list[dict[str, Any]] = []
    spot_by_date: dict[str, float] = {}
    for d in target_dates:
        s_close = float(nvda.loc[d, "Close"])
        spot_by_date[d] = s_close
        niv = float(iv_aligned.loc[d, "nvda_iv"]) if d in iv_aligned.index else np.nan
        qiv = float(iv_aligned.loc[d, "qqq_iv"]) if d in iv_aligned.index else np.nan
        rows.append(
            {
                "date": d,
                "nvda_open": float(nvda.loc[d, "Open"]),
                "nvda_high": float(nvda.loc[d, "High"]),
                "nvda_low": float(nvda.loc[d, "Low"]),
                "nvda_close": s_close,
                "nvda_ret_pct": float(nvda.loc[d, "ret_pct"]),
                "nvda_dvol_b": float(nvda.loc[d, "dvol_b"]),
                "rv_5d_pct": float(nvda.loc[d, "rv_5d_pct"]),
                "rv_10d_pct": float(nvda.loc[d, "rv_10d_pct"]),
                "nvda_iv_pct": niv * 100.0 if math.isfinite(niv) else np.nan,
                "nvda_iv_1y_pct_rank": nvda_iv_pct_trail.get(d, np.nan),
                "qqq_iv_pct": qiv * 100.0 if math.isfinite(qiv) else np.nan,
                "iv_ratio_nvda_qqq": niv / qiv if (math.isfinite(niv) and math.isfinite(qiv) and qiv > 0) else np.nan,
                "iv_ratio_1y_pct_rank": iv_ratio_pct_trail.get(d, np.nan),
                "lev_etf_2x_share_pct": float(comb_eff_share.loc[d]) if d in comb_eff_share.index else np.nan,
                "lev_etf_2x_share_1y_pct_rank": comb_etf_pct_trail.get(d, np.nan),
                "nvda_last30m_vol_pct": float(nvda_late.loc[d]) if d in nvda_late.index else np.nan,
                "nvdl_last30m_vol_pct": float(nvdl_late.loc[d]) if d in nvdl_late.index else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("date"), spot_by_date


# ---------------------------------------------------------------------------
# Stage 2.2: Reconstruct Historical Option Surface & P/C Volume via TWS 1h Bars
# ---------------------------------------------------------------------------
def _fetch_option_ladder_1h(
    ib: IB,
    expiry_yyyymmdd: str,
    strikes: tuple[float, ...],
    *,
    duration: str = "14 D",
    sleep_sec: float = 0.20,
) -> tuple[dict[tuple[float, str], pd.Series], dict[tuple[float, str], pd.Series], int, int]:
    """Fetch RTH 1h MIDPOINT close & daily summed TRADES volume for a strike ladder.

    Always sets tradingClass='NVDA' to avoid IBKR 2NVDA flex ambiguity, and uses
    barSizeSetting='1 hour' because IBKR rejects '1 day' EODChart on options.
    """
    contracts: list[Option] = []
    keys: list[tuple[float, str]] = []
    for k in strikes:
        for right in ("C", "P"):
            c = Option("NVDA", expiry_yyyymmdd, float(k), right, "SMART", currency="USD", tradingClass="NVDA")
            contracts.append(c)
            keys.append((float(k), right))

    ib.qualifyContracts(*contracts)
    mid_daily: dict[tuple[float, str], pd.Series] = {}
    vol_daily: dict[tuple[float, str], pd.Series] = {}
    ok_mid = 0
    ok_vol = 0

    for c, key in zip(contracts, keys):
        if not c.conId:
            print(f"  [warn] Could not qualify {expiry_yyyymmdd} {key}")
            continue
        try:
            mbars = ib.reqHistoricalData(
                c, endDateTime="", durationStr=duration, barSizeSetting="1 hour", whatToShow="MIDPOINT", useRTH=True, formatDate=1
            )
            time.sleep(sleep_sec)
            if mbars:
                m_df = pd.DataFrame(
                    [( _to_et_timestamp(b.date).strftime("%Y-%m-%d"), _to_et_timestamp(b.date), float(b.close)) for b in mbars],
                    columns=["date", "dt", "close"],
                )
                m_df = m_df.sort_values("dt")
                mid_daily[key] = m_df.groupby("date")["close"].last()
                ok_mid += 1
        except Exception as exc:
            print(f"  [warn] MIDPOINT err {expiry_yyyymmdd} {key}: {exc}")

        try:
            tbars = ib.reqHistoricalData(
                c, endDateTime="", durationStr=duration, barSizeSetting="1 hour", whatToShow="TRADES", useRTH=True, formatDate=1
            )
            time.sleep(sleep_sec)
            if tbars:
                t_df = pd.DataFrame(
                    [( _to_et_timestamp(b.date).strftime("%Y-%m-%d"), float(getattr(b, "volume", 0.0) or 0.0)) for b in tbars],
                    columns=["date", "volume"],
                )
                vol_daily[key] = t_df.groupby("date")["volume"].sum()
                ok_vol += 1
        except Exception as exc:
            print(f"  [warn] TRADES err {expiry_yyyymmdd} {key}: {exc}")

    return mid_daily, vol_daily, ok_mid, ok_vol


def _interp_iv_at_delta(points: list[tuple[float, float]], target_delta: float) -> float | None:
    if not points:
        return None
    df = pd.DataFrame(points, columns=["delta", "iv"]).groupby("delta")["iv"].mean().sort_index()
    ds, ivs = df.index.values.astype(float), df.values.astype(float)
    if ds.size == 0:
        return None
    if ds.size == 1 or target_delta < ds[0] or target_delta > ds[-1]:
        idx = int(np.argmin(np.abs(ds - target_delta)))
        return float(ivs[idx]) if abs(ds[idx] - target_delta) <= 0.14 else None
    return float(np.interp(target_delta, ds, ivs))


def _solve_daily_surface(
    target_dates: list[str],
    spot_by_date: dict[str, float],
    exp_iso: str,
    mid_daily: dict[tuple[float, str], pd.Series],
    vol_daily: dict[tuple[float, str], pd.Series],
    curve: dict[str, Any] | None,
    div_yield: float,
    prefix: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    solved_total = 0
    attempted_total = 0
    days_high_fail = 0

    for d in target_dates:
        s_val = spot_by_date[d]
        _, _, _, t_years = compute_time_to_expiry(f"{exp_iso} 16:00", valuation_time=f"{d} 16:00")
        r = _interp_rate(curve, t_years, fallback=0.0437)

        call_pts: list[tuple[float, float]] = []
        put_pts: list[tuple[float, float]] = []
        c_vol = 0.0
        p_vol = 0.0
        attempted_day = 0
        solved_day = 0

        for (strike, right), ser in mid_daily.items():
            if d not in ser.index:
                continue
            mid = float(ser.loc[d])
            if not math.isfinite(mid) or mid <= 0.0:
                continue
            opt_type = "call" if right == "C" else "put"
            intrinsic = max(s_val - strike, 0.0) if opt_type == "call" else max(strike - s_val, 0.0)
            # Filter deep ITM / stale quotes with negligible extrinsic value
            if mid <= intrinsic + 0.02:
                continue
            attempted_day += 1
            attempted_total += 1
            try:
                iv = implied_volatility(
                    market_price=mid,
                    spot=s_val,
                    strike=strike,
                    t_years=t_years,
                    option_type=opt_type,
                    rate=r,
                    dividend_yield=div_yield,
                    model="bsm",
                )
                if math.isfinite(iv) and 0.05 < iv < 2.50:
                    g = bsm_price_and_greeks(s_val, strike, t_years, iv, opt_type, rate=r, dividend_yield=div_yield)
                    delta = float(g["delta"])
                    if opt_type == "call":
                        call_pts.append((delta, float(iv)))
                    else:
                        put_pts.append((delta, float(iv)))
                    solved_day += 1
                    solved_total += 1
            except Exception:
                pass

        for (strike, right), vser in vol_daily.items():
            if d in vser.index:
                v = float(vser.loc[d])
                if math.isfinite(v):
                    if right == "C":
                        c_vol += v
                    else:
                        p_vol += v

        if attempted_day > 0 and (1.0 - solved_day / attempted_day) > 0.30:
            days_high_fail += 1

        iv_50c = _interp_iv_at_delta(call_pts, 0.50)
        iv_50p = _interp_iv_at_delta(put_pts, -0.50)
        iv_25c = _interp_iv_at_delta(call_pts, 0.25)
        iv_25p = _interp_iv_at_delta(put_pts, -0.25)
        atm_vals = [v for v in (iv_50c, iv_50p) if v is not None]
        iv_atm = float(np.mean(atm_vals)) if atm_vals else np.nan
        rr_25d = (iv_25c - iv_25p) if (iv_25c is not None and iv_25p is not None) else np.nan
        bf_25d = (
            (0.5 * (iv_25c + iv_25p) - iv_atm)
            if (iv_25c is not None and iv_25p is not None and math.isfinite(iv_atm))
            else np.nan
        )

        rows.append(
            {
                "date": d,
                f"{prefix}_iv_atm_pct": iv_atm * 100.0 if math.isfinite(iv_atm) else np.nan,
                f"{prefix}_iv_25c_pct": iv_25c * 100.0 if iv_25c is not None else np.nan,
                f"{prefix}_iv_25p_pct": iv_25p * 100.0 if iv_25p is not None else np.nan,
                f"{prefix}_rr_25d_pct": rr_25d * 100.0 if math.isfinite(rr_25d) else np.nan,
                f"{prefix}_bf_25d_pct": bf_25d * 100.0 if math.isfinite(bf_25d) else np.nan,
                f"{prefix}_call_vol": int(round(c_vol)),
                f"{prefix}_put_vol": int(round(p_vol)),
                f"{prefix}_pc_vol_ratio": (p_vol / c_vol) if c_vol > 0 else np.nan,
                f"{prefix}_solved_strikes": solved_day,
                f"{prefix}_attempted_strikes": attempted_day,
            }
        )

    qa = {
        "expiry": exp_iso,
        "attempted_total": attempted_total,
        "solved_total": solved_total,
        "solve_rate_pct": (solved_total / attempted_total * 100.0) if attempted_total > 0 else 0.0,
        "days_exceeding_30pct_fail": days_high_fail,
    }
    return pd.DataFrame(rows).set_index("date"), qa


# ---------------------------------------------------------------------------
# Stage 2.3: Multi-Scale Tensor Crowding & 2026-11-23 Roll-Off Attribution
# ---------------------------------------------------------------------------
def _distinct_triple_mask(M: int) -> np.ndarray:
    idx = np.arange(M)
    i, j, k = np.meshgrid(idx, idx, idx, indexing="ij")
    return (i != j) & (j != k) & (i != k)


def _tensor_mode1_metrics(T: np.ndarray, nvda_idx: int = 0) -> dict[str, float]:
    M = T.shape[0]
    frob = float(np.linalg.norm(T))
    if not math.isfinite(frob) or frob <= 1e-12:
        return {
            "frob_norm": 0.0,
            "vn_entropy_bits": math.log2(M),
            "nvda_wire_share": 1.0 / M,
        }
    psi = T / frob
    mat1 = psi.reshape(M, M * M)
    rho = 0.5 * (mat1 @ mat1.T + (mat1 @ mat1.T).T)
    eigs = np.clip(np.linalg.eigvalsh(rho)[::-1], 0.0, None)
    s = float(eigs.sum())
    if s > 0:
        eigs /= s
    nz = eigs[eigs > 1e-15]
    h_vn = float(-np.sum(nz * np.log2(nz)))
    return {
        "frob_norm": frob,
        "vn_entropy_bits": h_vn,
        "nvda_wire_share": float(rho[nvda_idx, nvda_idx]),
    }


def _compute_rolling_tensor_df(log_rets: pd.DataFrame, W: int, tag: str, *, winsorize_nov23: bool = False) -> pd.DataFrame:
    df_r = log_rets[list(UNIVERSE)].copy()
    if winsorize_nov23:
        # Neutralize the extreme 2026-11-23 jump (and immediate opening bar spike) by clipping at 3x full-sample std
        s_std = df_r.std(axis=0, ddof=1)
        nov23_mask = df_r.index.strftime("%Y-%m-%d") == "2026-11-23"
        df_r.loc[nov23_mask] = df_r.loc[nov23_mask].clip(lower=-3.0 * s_std, upper=3.0 * s_std, axis=1)

    X = df_r.values
    ts_idx = df_r.index
    M = len(UNIVERSE)
    mask = _distinct_triple_mask(M)
    nvda_idx = UNIVERSE.index("NVDA")

    rows: list[dict[str, Any]] = []
    for end in range(W, len(X) + 1):
        win = X[end - W : end]
        mu = win.mean(axis=0, keepdims=True)
        sd = win.std(axis=0, ddof=1, keepdims=True)
        sd = np.where(sd <= 1e-12, 1.0, sd)
        Z = (win - mu) / sd

        C = (Z.T @ Z) / W
        eigs_c = np.linalg.eigvalsh(C)[::-1]
        pca1 = float(eigs_c[0] / M)
        nvda_corr = float(np.mean(np.delete(C[nvda_idx, :], nvda_idx)))

        D = np.maximum(-Z, 0.0)
        T_down = (np.einsum("ti,tj,tk->ijk", D, D, D) / W) * mask
        dm = _tensor_mode1_metrics(T_down, nvda_idx=nvda_idx)

        U = np.maximum(Z, 0.0)
        T_up = (np.einsum("ti,tj,tk->ijk", U, U, U) / W) * mask
        um = _tensor_mode1_metrics(T_up, nvda_idx=nvda_idx)

        rows.append(
            {
                "dt_et": ts_idx[end - 1].isoformat(),
                "date": ts_idx[end - 1].strftime("%Y-%m-%d"),
                f"{tag}_pca1": pca1,
                f"{tag}_nvda_corr": nvda_corr,
                f"{tag}_down_frob": dm["frob_norm"],
                f"{tag}_down_hvN": dm["vn_entropy_bits"],
                f"{tag}_down_nvda_wire_pct": dm["nvda_wire_share"] * 100.0,
                f"{tag}_up_frob": um["frob_norm"],
                f"{tag}_up_hvN": um["vn_entropy_bits"],
                f"{tag}_up_nvda_wire_pct": um["nvda_wire_share"] * 100.0,
            }
        )

    out = pd.DataFrame(rows)
    out[f"{tag}_pct_2nd"] = 0.5 * (
        _pct_rank_array(out[f"{tag}_pca1"].values) + _pct_rank_array(out[f"{tag}_nvda_corr"].values)
    )
    out[f"{tag}_pct_3rd_down"] = 0.5 * (
        _pct_rank_array(out[f"{tag}_down_frob"].values)
        + _pct_rank_array(out[f"{tag}_down_nvda_wire_pct"].values)
    )
    out[f"{tag}_gap_down_pp"] = out[f"{tag}_pct_3rd_down"] - out[f"{tag}_pct_2nd"]
    out[f"{tag}_pct_3rd_up"] = 0.5 * (
        _pct_rank_array(out[f"{tag}_up_frob"].values)
        + _pct_rank_array(out[f"{tag}_up_nvda_wire_pct"].values)
    )
    out[f"{tag}_gap_up_pp"] = out[f"{tag}_pct_3rd_up"] - out[f"{tag}_pct_2nd"]
    # End-of-day snapshot
    eod = out.groupby("date").last().sort_index()
    return eod


def stage_multiscale_tensors() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[Stage 2.3] Running multi-scale tensor crowding (W=130 raw, W=130 winsorized Nov23, W=65 pure-Dec)...")
    rets_csv = DATA_DIR / "multi_asset_30m_returns.csv"
    log_rets = pd.read_csv(rets_csv, index_col=0)
    log_rets.index = pd.to_datetime(log_rets.index, utc=True).tz_convert(ET)

    # Locate exact 2026-11-23 position to quantify roll-off timing
    nov23_rows = log_rets[log_rets.index.strftime("%Y-%m-%d") == "2026-11-23"]
    nov23_first_idx = int(log_rets.index.get_loc(nov23_rows.index[0])) if not nov23_rows.empty else None
    nov23_last_idx = int(log_rets.index.get_loc(nov23_rows.index[-1])) if not nov23_rows.empty else None
    nov23_nvda_ret_pct = float((np.exp(nov23_rows["NVDA"].sum()) - 1.0) * 100.0) if not nov23_rows.empty else None

    # Exact date when 2026-11-23 exits W=130 and W=65 windows
    rolloff_info = {
        "nov23_bar_count": int(len(nov23_rows)),
        "nov23_nvda_cum_ret_pct": nov23_nvda_ret_pct,
        "w130_last_date_containing_nov23": None,
        "w130_first_date_free_of_nov23": None,
        "w65_first_date_free_of_nov23": None,
    }
    if nov23_last_idx is not None:
        if nov23_last_idx + 130 < len(log_rets):
            rolloff_info["w130_last_date_containing_nov23"] = log_rets.index[nov23_last_idx + 129].strftime("%Y-%m-%d")
            rolloff_info["w130_first_date_free_of_nov23"] = log_rets.index[nov23_last_idx + 130].strftime("%Y-%m-%d")
        if nov23_last_idx + 65 < len(log_rets):
            rolloff_info["w65_first_date_free_of_nov23"] = log_rets.index[nov23_last_idx + 65].strftime("%Y-%m-%d")

    eod_w130 = _compute_rolling_tensor_df(log_rets, 130, "w130", winsorize_nov23=False)
    eod_w130_win = _compute_rolling_tensor_df(log_rets, 130, "w130win", winsorize_nov23=True)
    eod_w65 = _compute_rolling_tensor_df(log_rets, 65, "w65", winsorize_nov23=False)

    # Specifically inspect 2026-12-07 -> 2026-12-08 jump mechanism in W=130
    def _window_nvda_extreme_diag(date_str: str, W: int = 130) -> dict[str, Any]:
        sub_idx = np.where(log_rets.index.strftime("%Y-%m-%d") == date_str)[0]
        if sub_idx.size == 0:
            return {}
        end = int(sub_idx[-1]) + 1
        win = log_rets.iloc[end - W : end][list(UNIVERSE)]
        z_win = (win - win.mean()) / win.std(ddof=1)
        min_nvda_dt = z_win["NVDA"].idxmin()
        max_nvda_dt = z_win["NVDA"].idxmax()
        return {
            "date": date_str,
            "win_start": win.index[0].isoformat(),
            "win_end": win.index[-1].isoformat(),
            "nvda_min_z": round(float(z_win.loc[min_nvda_dt, "NVDA"]), 2),
            "nvda_min_z_dt": min_nvda_dt.isoformat(),
            "nvda_max_z": round(float(z_win.loc[max_nvda_dt, "NVDA"]), 2),
            "nvda_max_z_dt": max_nvda_dt.isoformat(),
            "contains_nov23": bool((win.index.strftime("%Y-%m-%d") == "2026-11-23").any()),
            "contains_nov20": bool((win.index.strftime("%Y-%m-%d") == "2026-11-20").any()),
            "w130_raw_down_frob": round(float(eod_w130.loc[date_str, "w130_down_frob"]), 2),
            "w130_raw_down_nvda_wire_pct": round(float(eod_w130.loc[date_str, "w130_down_nvda_wire_pct"]), 2),
            "w130_win_nov23_down_nvda_wire_pct": round(float(eod_w130_win.loc[date_str, "w130win_down_nvda_wire_pct"]), 2),
            "w65_down_nvda_wire_pct": round(float(eod_w65.loc[date_str, "w65_down_nvda_wire_pct"]), 2),
        }

    # Check which bar entered on 2026-12-08!
    dec08_idx = np.where(log_rets.index.strftime("%Y-%m-%d") == "2026-12-08")[0]
    dec08_end = int(dec08_idx[-1]) + 1
    dec07_idx = np.where(log_rets.index.strftime("%Y-%m-%d") == "2026-12-07")[0]
    dec07_end = int(dec07_idx[-1]) + 1
    dropped_dates = sorted(set(log_rets.iloc[dec07_end - 130 : dec08_end - 130].index.strftime("%Y-%m-%d")))
    added_dates = sorted(set(log_rets.iloc[dec07_end : dec08_end].index.strftime("%Y-%m-%d")))
    rolloff_info["w130_dec07_to_dec08_dropped_dates"] = dropped_dates
    rolloff_info["w130_dec07_to_dec08_added_dates"] = added_dates
    rolloff_info["dec07_diag"] = _window_nvda_extreme_diag("2026-12-07")
    rolloff_info["dec08_diag"] = _window_nvda_extreme_diag("2026-12-08")
    rolloff_info["dec18_diag"] = _window_nvda_extreme_diag("2026-12-18")

    # Find largest negative 30m return bar in NVDA between 2026-11-20 and 2026-12-18
    sub_nov_dec = log_rets.loc[log_rets.index.strftime("%Y-%m-%d") >= "2026-11-18", "NVDA"]
    top_neg_bars = []
    for dt_b, val in sub_nov_dec.sort_values().head(5).items():
        top_neg_bars.append({"dt_et": dt_b.isoformat(), "nvda_log_ret_pct": round(float(val * 100.0), 2)})
    rolloff_info["top5_neg_30m_bars_nvda_since_nov18"] = top_neg_bars

    # Check if 2026-11-23 jump caused a huge downward shift in mean/std or dropped a Nov 20 negative bar
    merged = pd.concat(
        [
            eod_w130[["w130_pca1", "w130_nvda_corr", "w130_pct_2nd", "w130_down_frob", "w130_down_hvN", "w130_down_nvda_wire_pct", "w130_pct_3rd_down", "w130_gap_down_pp", "w130_up_frob", "w130_up_nvda_wire_pct", "w130_gap_up_pp"]],
            eod_w130_win[["w130win_down_frob", "w130win_down_nvda_wire_pct", "w130win_gap_down_pp"]],
            eod_w65[["w65_pca1", "w65_nvda_corr", "w65_pct_2nd", "w65_down_frob", "w65_down_hvN", "w65_down_nvda_wire_pct", "w65_pct_3rd_down", "w65_gap_down_pp", "w65_up_frob", "w65_up_nvda_wire_pct", "w65_gap_up_pp"]],
        ],
        axis=1,
    )
    target_merged = merged.loc[(merged.index >= WINDOW_START) & (merged.index <= WINDOW_END)].copy()
    return target_merged, rolloff_info


def _build_phase_summaries(daily: pd.DataFrame) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for p in PHASES:
        sub = daily.loc[(daily.index >= p["start"]) & (daily.index <= p["end"])]
        if sub.empty:
            continue
        p_ret = float((sub["nvda_close"].iloc[-1] / sub["nvda_close"].iloc[0] - 1.0) * 100.0)
        summaries.append(
            {
                "id": p["id"],
                "name": p["name"],
                "start": p["start"],
                "end": p["end"],
                "days": int(len(sub)),
                "price_start_close": float(sub["nvda_close"].iloc[0]),
                "price_end_close": float(sub["nvda_close"].iloc[-1]),
                "price_low_intraday": float(sub["nvda_low"].min()),
                "price_high_intraday": float(sub["nvda_high"].max()),
                "phase_close_to_close_pct": p_ret,
                "avg_nvda_dvol_b": float(sub["nvda_dvol_b"].mean()),
                "avg_nvda_iv_pct": float(sub["nvda_iv_pct"].mean()),
                "avg_iv_ratio_nvda_qqq": float(sub["iv_ratio_nvda_qqq"].mean()),
                "avg_lev_etf_2x_share_pct": float(sub["lev_etf_2x_share_pct"].mean()),
                "avg_nvdl_last30m_pct": float(sub["nvdl_last30m_vol_pct"].mean()),
                "avg_m_iv_atm_pct": float(sub["m_iv_atm_pct"].mean()),
                "avg_m_rr_25d_pct": float(sub["m_rr_25d_pct"].mean()),
                "avg_m_bf_25d_pct": float(sub["m_bf_25d_pct"].mean()),
                "avg_term_1231_minus_0115_pp": float(sub["term_1231_minus_0115_pp"].mean()),
                "avg_comb_pc_vol_ratio": float(sub["comb_pc_vol_ratio"].mean()),
                "sum_comb_call_vol": int(sub["comb_call_vol"].sum()),
                "sum_comb_put_vol": int(sub["comb_put_vol"].sum()),
                "avg_w130_pca1": float(sub["w130_pca1"].mean()),
                "avg_w130_down_wire_pct": float(sub["w130_down_nvda_wire_pct"].mean()),
                "avg_w130_gap_down_pp": float(sub["w130_gap_down_pp"].mean()),
                "avg_w65_pca1": float(sub["w65_pca1"].mean()),
                "avg_w65_down_wire_pct": float(sub["w65_down_nvda_wire_pct"].mean()),
                "avg_w65_up_wire_pct": float(sub["w65_up_nvda_wire_pct"].mean()),
                "avg_w65_gap_down_pp": float(sub["w65_gap_down_pp"].mean()),
            }
        )
    return summaries


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    curve, div_yield = _load_rates()
    ib = connect_tws(client_id=TWS_CLIENT_ID, readonly=True, timeout=15.0)
    try:
        print(f"[TWS] Connected readonly=True on client_id={TWS_CLIENT_ID}")
        und_df, spot_by_date = stage_daily_vol_dispersion_etf(ib)
        target_dates = list(und_df.index)

        print(f"[Stage 2.2a] Fetching TWS 1h MIDPOINT/TRADES for {MONTHLY_EXP} ladder ({len(MONTHLY_STRIKES)*2} contracts)...")
        m_mid, m_vol, m_ok_mid, m_ok_vol = _fetch_option_ladder_1h(ib, MONTHLY_EXP, MONTHLY_STRIKES, duration="14 D")
        print(f"  -> {MONTHLY_EXP}: MIDPOINT ok={m_ok_mid}/{len(MONTHLY_STRIKES)*2}, TRADES ok={m_ok_vol}/{len(MONTHLY_STRIKES)*2}")

        print(f"[Stage 2.2b] Fetching TWS 1h MIDPOINT/TRADES for {NEAR_EXP} ladder ({len(NEAR_STRIKES)*2} contracts)...")
        n_mid, n_vol, n_ok_mid, n_ok_vol = _fetch_option_ladder_1h(ib, NEAR_EXP, NEAR_STRIKES, duration="14 D")
        print(f"  -> {NEAR_EXP}: MIDPOINT ok={n_ok_mid}/{len(NEAR_STRIKES)*2}, TRADES ok={n_ok_vol}/{len(NEAR_STRIKES)*2}")
    finally:
        if ib.isConnected():
            ib.disconnect()
            print("[TWS] Disconnected cleanly.")

    m_surf, m_qa = _solve_daily_surface(target_dates, spot_by_date, MONTHLY_EXP_ISO, m_mid, m_vol, curve, div_yield, "m")
    n_surf, n_qa = _solve_daily_surface(target_dates, spot_by_date, NEAR_EXP_ISO, n_mid, n_vol, curve, div_yield, "n")
    tensor_df, rolloff_info = stage_multiscale_tensors()

    daily = pd.concat([und_df, m_surf, n_surf, tensor_df], axis=1)
    daily["term_1231_minus_0115_pp"] = daily["n_iv_atm_pct"] - daily["m_iv_atm_pct"]
    daily["comb_call_vol"] = daily["m_call_vol"] + daily["n_call_vol"]
    daily["comb_put_vol"] = daily["m_put_vol"] + daily["n_put_vol"]
    daily["comb_pc_vol_ratio"] = daily["comb_put_vol"] / daily["comb_call_vol"].replace(0, np.nan)

    # Save daily CSV
    daily.to_csv(OUT_CSV, index_label="date")

    phase_summaries = _build_phase_summaries(daily)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_start": WINDOW_START,
        "window_end": WINDOW_END,
        "trading_days": int(len(daily)),
        "option_surface_qa": {
            "monthly_20270115": m_qa,
            "near_20261231": n_qa,
        },
        "tensor_rolloff_attribution": rolloff_info,
        "phase_summaries": phase_summaries,
        "daily_records": [
            {"date": str(d), **{k: row[k] for k in daily.columns}}
            for d, row in daily.iterrows()
        ],
    }

    clean = _clean_json(summary)
    OUT_JSON.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUT_CSV}")
    print(f"[OK] Saved {OUT_JSON}")
    print(f"[QA] 2027-01-15 solve_rate={m_qa['solve_rate_pct']:.1f}%, 2026-12-31 solve_rate={n_qa['solve_rate_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

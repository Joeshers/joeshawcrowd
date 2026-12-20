"""Quantitative & Tensor-Spectral Trade Crowding Analyzer for NVDA.

Connects to local IBKR TWS in read-only mode (client_id=37, avoiding TradingDaemon client_id=19)
and combines TWS historical bars with yfinance option chains and split-adjusted prices.
All Black-Scholes-Merton IV inversions and Greeks reuse `option_pricer.py`.

Outputs:
  - data/nvda_crowding/nvda_option_chains.csv
  - data/nvda_crowding/multi_asset_30m_returns.csv
  - data/nvda_crowding/rolling_crowding_timeseries.csv
  - output/nvda_crowding_summary.json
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
from ib_insync import IB, Stock

from connect_tws import connect_tws
from market_data import DEFAULT_CACHE_PATH, interpolate_risk_free_rate
from option_pricer import bsm_price_and_greeks, compute_time_to_expiry, implied_volatility

ET = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent
DATA_OUT_DIR = BASE_DIR / "data" / "nvda_crowding"
SUMMARY_OUT_PATH = BASE_DIR / "output" / "nvda_crowding_summary.json"

UNIVERSE: tuple[str, ...] = ("NVDA", "AVGO", "AMD", "TSM", "MSFT", "SMH", "QQQ")
LEVERAGED_ETFS: tuple[str, ...] = ("NVDL", "NVDX")
TWS_CLIENT_ID = 37
ROLLING_WINDOW_BARS = 130  # ~10 trading days of 30m RTH bars (13 bars/day)


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and replace non-finite floats with None."""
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


def _bars_to_df(bars: list[Any], *, intraday: bool = False) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for b in bars:
        row: dict[str, Any] = {
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(getattr(b, "volume", 0.0) or 0.0),
        }
        if intraday:
            dt = _to_et_timestamp(b.date)
            # Filter strictly to US RTH 09:30 <= t < 16:00 ET
            hm = (dt.hour, dt.minute)
            if not ((9, 30) <= hm < (16, 0)):
                continue
            row["dt_et"] = dt
        else:
            dt_str = pd.Timestamp(b.date).strftime("%Y-%m-%d")
            row["date"] = dt_str
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if intraday:
        df = df.drop_duplicates(subset=["dt_et"], keep="last").sort_values("dt_et").set_index("dt_et")
    else:
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").set_index("date")
    return df


def _tws_req_hist(
    ib: IB,
    symbol: str,
    duration: str,
    bar_size: str,
    what_to_show: str,
    *,
    intraday: bool = False,
    sleep_sec: float = 0.25,
) -> pd.DataFrame:
    c = Stock(symbol, "SMART", "USD")
    try:
        q = ib.qualifyContracts(c)
        if not q:
            print(f"  [warn] TWS could not qualify {symbol}")
            return pd.DataFrame()
        c = q[0]
        bars = ib.reqHistoricalData(
            c,
            endDateTime="",
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow=what_to_show,
            useRTH=True,
            formatDate=1,
        )
        time.sleep(sleep_sec)
        if not bars:
            print(f"  [warn] TWS returned empty bars for {symbol} {bar_size} {what_to_show}")
            return pd.DataFrame()
        return _bars_to_df(bars, intraday=intraday)
    except Exception as exc:
        print(f"  [warn] TWS error for {symbol} {bar_size} {what_to_show}: {exc}")
        return pd.DataFrame()


def _yf_intraday_30m(symbol: str, period: str = "60d") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period=period, interval="30m", auto_adjust=True, prepost=False)
    if df is None or df.empty:
        return pd.DataFrame()
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize(ET)
    else:
        idx = idx.tz_convert(ET)
    out = pd.DataFrame(
        {
            "open": df["Open"].astype(float).values,
            "high": df["High"].astype(float).values,
            "low": df["Low"].astype(float).values,
            "close": df["Close"].astype(float).values,
            "volume": df["Volume"].astype(float).fillna(0.0).values,
        },
        index=idx,
    )
    out.index.name = "dt_et"
    mask = ((out.index.hour > 9) | ((out.index.hour == 9) & (out.index.minute >= 30))) & (out.index.hour < 16)
    return out.loc[mask].sort_index()


def _load_market_rates() -> tuple[dict[str, Any] | None, float]:
    """Load cached risk-free curve and NVDA continuous dividend yield."""
    if not DEFAULT_CACHE_PATH.exists():
        return None, 0.0
    try:
        data = json.loads(DEFAULT_CACHE_PATH.read_text(encoding="utf-8"))
        curve = data.get("risk_free_curve")
        nvda_info = (data.get("symbols") or {}).get("NVDA") or {}
        q = float(nvda_info.get("continuous_dividend_yield") or 0.0)
        return curve, q
    except Exception:
        return None, 0.0


def _interp_rate(curve: dict[str, Any] | None, t_years: float, fallback: float = 0.043) -> float:
    if not curve or not curve.get("points"):
        return fallback
    try:
        return float(interpolate_risk_free_rate(curve, max(t_years, 1.0 / 365.0))["continuous_rate"])
    except Exception:
        return fallback


def _pct_rank_last(series: np.ndarray | pd.Series) -> float:
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 50.0
    last = arr[-1]
    return float(100.0 * np.mean(arr <= last))


def _pct_rank_array(arr: np.ndarray) -> np.ndarray:
    """For each element, return empirical percentile rank in [0, 100] over finite entries."""
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr)
    vals = arr[mask]
    if vals.size == 0:
        return out
    sorted_vals = np.sort(vals)
    ranks = np.searchsorted(sorted_vals, vals, side="right") / vals.size * 100.0
    out[mask] = ranks
    return out


# ---------------------------------------------------------------------------
# Stage 2.1: Underlying Volatility, Dispersion & Leveraged-ETF Rebalance Flow
# ---------------------------------------------------------------------------
def stage_underlying_and_etf(ib: IB | None) -> tuple[dict[str, Any], float, str, dict[str, pd.DataFrame]]:
    print("[Stage 2.1] Fetching daily volatility, dispersion, and leveraged-ETF flow data...")
    tws_daily: dict[str, dict[str, pd.DataFrame]] = {}
    tws_30m: dict[str, pd.DataFrame] = {}

    if ib is not None and ib.isConnected():
        for sym in ("NVDA", "QQQ"):
            tws_daily[sym] = {
                "TRADES": _tws_req_hist(ib, sym, "1 Y", "1 day", "TRADES"),
                "ADJUSTED_LAST": _tws_req_hist(ib, sym, "1 Y", "1 day", "ADJUSTED_LAST"),
                "IV": _tws_req_hist(ib, sym, "1 Y", "1 day", "OPTION_IMPLIED_VOLATILITY"),
                "HV": _tws_req_hist(ib, sym, "1 Y", "1 day", "HISTORICAL_VOLATILITY"),
            }
        # Fetch 60 D 30m bars for universe + leveraged ETFs + IV for NVDA/QQQ
        for sym in (*UNIVERSE, *LEVERAGED_ETFS):
            tws_30m[sym] = _tws_req_hist(ib, sym, "60 D", "30 mins", "TRADES", intraday=True)
        for sym in ("NVDA", "QQQ"):
            tws_30m[f"{sym}_IV"] = _tws_req_hist(
                ib, sym, "60 D", "30 mins", "OPTION_IMPLIED_VOLATILITY", intraday=True
            )

    # Pull clean split-adjusted 1Y daily history from yfinance
    yf_daily: dict[str, pd.DataFrame] = {}
    for sym in ("NVDA", "QQQ", *LEVERAGED_ETFS):
        try:
            df = yf.Ticker(sym).history(period="1y", auto_adjust=True)
            if df is not None and not df.empty:
                df.index = pd.Index([pd.Timestamp(d).strftime("%Y-%m-%d") for d in df.index], name="date")
                yf_daily[sym] = df
        except Exception as exc:
            print(f"  [warn] yfinance 1y daily error for {sym}: {exc}")

    # Check NVDA splits & large daily jumps to diagnose TWS HV=120.8%
    nvda_tkr = yf.Ticker("NVDA")
    splits_recent: list[dict[str, Any]] = []
    try:
        sp = nvda_tkr.splits
        if sp is not None and not sp.empty:
            for d, ratio in sp.tail(5).items():
                splits_recent.append({"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "ratio": float(ratio)})
    except Exception:
        pass

    nvda_yf = yf_daily["NVDA"].copy()
    nvda_yf["log_ret"] = np.log(nvda_yf["Close"] / nvda_yf["Close"].shift(1))
    last_rth_date = str(nvda_yf.index[-1])
    spot_close = float(nvda_yf["Close"].iloc[-1])

    # Cross-check TWS unadjusted TRADES vs ADJUSTED_LAST vs yfinance
    tws_nvda_trades = (tws_daily.get("NVDA") or {}).get("TRADES", pd.DataFrame())
    tws_nvda_adj = (tws_daily.get("NVDA") or {}).get("ADJUSTED_LAST", pd.DataFrame())
    tws_nvda_iv = (tws_daily.get("NVDA") or {}).get("IV", pd.DataFrame())
    tws_nvda_hv = (tws_daily.get("NVDA") or {}).get("HV", pd.DataFrame())
    tws_qqq_iv = (tws_daily.get("QQQ") or {}).get("IV", pd.DataFrame())
    tws_qqq_hv = (tws_daily.get("QQQ") or {}).get("HV", pd.DataFrame())

    # Top 5 largest absolute daily moves in NVDA over last 60 trading days (yfinance adjusted)
    recent60 = nvda_yf.dropna(subset=["log_ret"]).tail(60)
    top_jumps_yf = []
    for d, row in recent60.reindex(recent60["log_ret"].abs().sort_values(ascending=False).index).head(5).iterrows():
        top_jumps_yf.append(
            {
                "date": str(d),
                "close": round(float(row["Close"]), 4),
                "log_ret_pct": round(float(row["log_ret"] * 100.0), 2),
                "simple_ret_pct": round(float((math.exp(row["log_ret"]) - 1.0) * 100.0), 2),
            }
        )

    # Check if TWS unadjusted TRADES has a huge corporate action jump vs yfinance
    tws_max_abs_jump_60d = None
    tws_max_jump_date = None
    tws_trades_last_close = None
    if not tws_nvda_trades.empty:
        tws_trades_last_close = float(tws_nvda_trades["close"].iloc[-1])
        tr = np.log(tws_nvda_trades["close"] / tws_nvda_trades["close"].shift(1)).dropna().tail(60)
        if not tr.empty:
            idx_max = tr.abs().idxmax()
            tws_max_jump_date = str(idx_max)
            tws_max_abs_jump_60d = float(tr.loc[idx_max] * 100.0)

    rv_10d = float(nvda_yf["log_ret"].dropna().tail(10).std(ddof=1) * math.sqrt(252.0))
    rv_20d = float(nvda_yf["log_ret"].dropna().tail(20).std(ddof=1) * math.sqrt(252.0))
    rv_30d = float(nvda_yf["log_ret"].dropna().tail(30).std(ddof=1) * math.sqrt(252.0))
    rv_60d = float(nvda_yf["log_ret"].dropna().tail(60).std(ddof=1) * math.sqrt(252.0))
    rv_252d = float(nvda_yf["log_ret"].dropna().std(ddof=1) * math.sqrt(252.0))

    # Diagnose TWS HV vs yfinance split-adjusted RV
    tws_hv_last = float(tws_nvda_hv["close"].iloc[-1]) if not tws_nvda_hv.empty else None
    tws_hv_30d_med = float(tws_nvda_hv["close"].tail(30).median()) if not tws_nvda_hv.empty else None
    tws_hv_jump_date = None
    tws_hv_max_60d = None
    if not tws_nvda_hv.empty:
        hv60 = tws_nvda_hv["close"].tail(60)
        tws_hv_jump_date = str(hv60.idxmax())
        tws_hv_max_60d = float(hv60.max())

    if tws_hv_last is not None and abs(tws_hv_last - rv_30d) > 0.25:
        if tws_max_abs_jump_60d is not None and abs(tws_max_abs_jump_60d) > 25.0:
            hv_diagnosis = (
                f"TWS HISTORICAL_VOLATILITY ({tws_hv_last*100:.1f}%) is sharply above clean split-adjusted RV30 "
                f"({rv_30d*100:.1f}%); TWS unadjusted TRADES shows a {tws_max_abs_jump_60d:.1f}% move on {tws_max_jump_date} "
                f"(possible unadjusted split/corporate action or data spike vs yfinance)."
            )
        else:
            hv_diagnosis = (
                f"TWS HISTORICAL_VOLATILITY ({tws_hv_last*100:.1f}%) diverges from clean split-adjusted RV30 "
                f"({rv_30d*100:.1f}%) / RV20 ({rv_20d*100:.1f}%); using split-adjusted yfinance RV for VRP."
            )
    else:
        hv_diagnosis = (
            f"TWS HISTORICAL_VOLATILITY ({tws_hv_last*100 if tws_hv_last is not None else float('nan'):.1f}%) "
            f"is consistent with split-adjusted RV30 ({rv_30d*100:.1f}%)."
        )

    # Also check QQQ RV
    qqq_yf = yf_daily["QQQ"].copy()
    qqq_yf["log_ret"] = np.log(qqq_yf["Close"] / qqq_yf["Close"].shift(1))
    qqq_rv_20d = float(qqq_yf["log_ret"].dropna().tail(20).std(ddof=1) * math.sqrt(252.0))
    qqq_rv_60d = float(qqq_yf["log_ret"].dropna().tail(60).std(ddof=1) * math.sqrt(252.0))

    # IV percentile / rank from TWS 1Y daily OPTION_IMPLIED_VOLATILITY
    nvda_iv_stats: dict[str, Any] = {}
    if not tws_nvda_iv.empty:
        ivs = tws_nvda_iv["close"].dropna().values
        iv_last = float(ivs[-1])
        iv_min, iv_max = float(np.min(ivs)), float(np.max(ivs))
        iv_rank = float((iv_last - iv_min) / (iv_max - iv_min) * 100.0) if iv_max > iv_min else 50.0
        iv_pct = _pct_rank_last(ivs)
        nvda_iv_stats = {
            "source": "TWS OPTION_IMPLIED_VOLATILITY (1Y daily)",
            "obs": int(ivs.size),
            "as_of": str(tws_nvda_iv.index[-1]),
            "iv_last": iv_last,
            "iv_5d_avg": float(np.mean(ivs[-5:])),
            "iv_20d_avg": float(np.mean(ivs[-20:])),
            "iv_1y_min": iv_min,
            "iv_1y_max": iv_max,
            "iv_1y_median": float(np.median(ivs)),
            "iv_rank_1y_pct": iv_rank,
            "iv_percentile_1y_pct": iv_pct,
            "vrp_iv_minus_rv10d": iv_last - rv_10d,
            "vrp_iv_minus_rv20d": iv_last - rv_20d,
            "vrp_iv_minus_rv30d": iv_last - rv_30d,
            "vrp_iv_minus_rv60d": iv_last - rv_60d,
            "iv_over_rv20d": iv_last / rv_20d if rv_20d > 0 else None,
        }

    qqq_iv_stats: dict[str, Any] = {}
    if not tws_qqq_iv.empty:
        qivs = tws_qqq_iv["close"].dropna().values
        qiv_last = float(qivs[-1])
        qiv_min, qiv_max = float(np.min(qivs)), float(np.max(qivs))
        qqq_iv_stats = {
            "obs": int(qivs.size),
            "as_of": str(tws_qqq_iv.index[-1]),
            "iv_last": qiv_last,
            "iv_1y_min": qiv_min,
            "iv_1y_max": qiv_max,
            "iv_rank_1y_pct": float((qiv_last - qiv_min) / (qiv_max - qiv_min) * 100.0)
            if qiv_max > qiv_min
            else 50.0,
            "iv_percentile_1y_pct": _pct_rank_last(qivs),
            "rv_20d": qqq_rv_20d,
            "rv_60d": qqq_rv_60d,
        }

    # Dispersion summary (daily IV ratio)
    disp_daily_summary: dict[str, Any] = {}
    if not tws_nvda_iv.empty and not tws_qqq_iv.empty:
        joined_iv = pd.concat(
            [tws_nvda_iv["close"].rename("nvda_iv"), tws_qqq_iv["close"].rename("qqq_iv")], axis=1
        ).dropna()
        if not joined_iv.empty:
            joined_iv["ratio"] = joined_iv["nvda_iv"] / joined_iv["qqq_iv"]
            joined_iv["spread"] = joined_iv["nvda_iv"] - joined_iv["qqq_iv"]
            disp_daily_summary = {
                "obs": int(len(joined_iv)),
                "last_date": str(joined_iv.index[-1]),
                "nvda_qqq_iv_ratio_last": float(joined_iv["ratio"].iloc[-1]),
                "nvda_qqq_iv_ratio_1y_median": float(joined_iv["ratio"].median()),
                "nvda_qqq_iv_ratio_1y_pct": _pct_rank_last(joined_iv["ratio"]),
                "nvda_qqq_iv_spread_last": float(joined_iv["spread"].iloc[-1]),
                "nvda_qqq_iv_spread_1y_pct": _pct_rank_last(joined_iv["spread"]),
                "nvda_qqq_rv20_ratio": rv_20d / qqq_rv_20d if qqq_rv_20d > 0 else None,
            }

    # Leveraged ETF turnover & late-day rebalance concentration
    nvda_dvol = (nvda_yf["Close"] * nvda_yf["Volume"]).rename("nvda_dvol")
    etf_stats: dict[str, Any] = {}
    combined_lev_dvol = pd.Series(0.0, index=nvda_yf.index)
    for sym in LEVERAGED_ETFS:
        df_e = yf_daily.get(sym)
        if df_e is None or df_e.empty:
            etf_stats[sym] = {"available": False}
            continue
        aum = None
        mcap = None
        try:
            tkr = yf.Ticker(sym)
            info = tkr.info or {}
            aum = info.get("totalAssets") or info.get("netAssets")
            fi = tkr.fast_info
            mcap = getattr(fi, "market_cap", None)
        except Exception:
            pass

        e_dvol = (df_e["Close"] * df_e["Volume"]).rename(f"{sym}_dvol")
        aligned = pd.concat([nvda_dvol, e_dvol], axis=1).dropna()
        eff_share = (2.0 * aligned[f"{sym}_dvol"]) / aligned["nvda_dvol"].replace(0.0, np.nan)
        combined_lev_dvol = combined_lev_dvol.add(aligned[f"{sym}_dvol"], fill_value=0.0)

        # Late-day 15:30-16:00 ET rebalance concentration from 30m bars (prefer yfinance share vol for ETF)
        bars_30m = _yf_intraday_30m(sym, period="60d")
        source_30m = "yfinance_30m"
        if bars_30m.empty:
            bars_30m = tws_30m.get(sym, pd.DataFrame())
            source_30m = "tws_30m"
        late_stats = _compute_late_day_share(bars_30m)

        etf_stats[sym] = {
            "available": True,
            "last_date": str(aligned.index[-1]),
            "last_close": float(df_e["Close"].iloc[-1]),
            "aum_or_total_assets_usd": float(aum) if aum is not None else None,
            "market_cap_usd": float(mcap) if mcap is not None else None,
            "dvol_last_usd": float(aligned[f"{sym}_dvol"].iloc[-1]),
            "dvol_10d_avg_usd": float(aligned[f"{sym}_dvol"].tail(10).mean()),
            "dvol_60d_avg_usd": float(aligned[f"{sym}_dvol"].tail(60).mean()),
            "eff_2x_nvda_turnover_share_last_pct": float(eff_share.iloc[-1] * 100.0),
            "eff_2x_nvda_turnover_share_10d_pct": float(eff_share.tail(10).mean() * 100.0),
            "eff_2x_nvda_turnover_share_60d_pct": float(eff_share.tail(60).mean() * 100.0),
            "eff_2x_nvda_turnover_share_1y_pct_rank": _pct_rank_last(eff_share),
            "late_day_rebalance_source": source_30m,
            "late_day_rebalance": late_stats,
        }

    comb_aligned = pd.concat([nvda_dvol, combined_lev_dvol.rename("lev_dvol")], axis=1).dropna()
    comb_eff_share = (2.0 * comb_aligned["lev_dvol"]) / comb_aligned["nvda_dvol"].replace(0.0, np.nan)
    nvda_30m_yf = _yf_intraday_30m("NVDA", period="60d")
    nvda_late_stats = _compute_late_day_share(nvda_30m_yf if not nvda_30m_yf.empty else tws_30m.get("NVDA", pd.DataFrame()))

    # NVDA 1Y price context
    hi_52w = float(nvda_yf["High"].max())
    lo_52w = float(nvda_yf["Low"].min())
    ret_5d = float((nvda_yf["Close"].iloc[-1] / nvda_yf["Close"].iloc[-6] - 1.0) * 100.0) if len(nvda_yf) >= 6 else None
    ret_20d = float((nvda_yf["Close"].iloc[-1] / nvda_yf["Close"].iloc[-21] - 1.0) * 100.0) if len(nvda_yf) >= 21 else None
    ret_60d = float((nvda_yf["Close"].iloc[-1] / nvda_yf["Close"].iloc[-61] - 1.0) * 100.0) if len(nvda_yf) >= 61 else None

    result = {
        "as_of_rth_date": last_rth_date,
        "nvda_spot_rth_close": spot_close,
        "tws_trades_last_close": tws_trades_last_close,
        "tws_weekend_snapshot_ref": {"last": 139.65, "bid": 139.80, "ask": 139.99, "mid": 139.895},
        "nvda_price_context": {
            "52w_high": hi_52w,
            "52w_low": lo_52w,
            "pct_from_52w_high": (spot_close / hi_52w - 1.0) * 100.0,
            "ret_5d_pct": ret_5d,
            "ret_20d_pct": ret_20d,
            "ret_60d_pct": ret_60d,
            "nvda_dvol_last_usd": float(nvda_dvol.iloc[-1]),
            "nvda_dvol_10d_avg_usd": float(nvda_dvol.tail(10).mean()),
            "nvda_dvol_60d_avg_usd": float(nvda_dvol.tail(60).mean()),
            "recent_splits": splits_recent,
            "top_5_abs_moves_60d_yf": top_jumps_yf,
        },
        "hv_reconciliation": {
            "tws_hv_last": tws_hv_last,
            "tws_hv_30d_median": tws_hv_30d_med,
            "tws_hv_max_60d": tws_hv_max_60d,
            "tws_hv_max_date_60d": tws_hv_jump_date,
            "tws_trades_max_log_ret_60d_pct": tws_max_abs_jump_60d,
            "tws_trades_max_jump_date_60d": tws_max_jump_date,
            "yf_adj_rv_10d": rv_10d,
            "yf_adj_rv_20d": rv_20d,
            "yf_adj_rv_30d": rv_30d,
            "yf_adj_rv_60d": rv_60d,
            "yf_adj_rv_252d": rv_252d,
            "diagnosis": hv_diagnosis,
        },
        "nvda_iv_stats": nvda_iv_stats,
        "qqq_iv_stats": qqq_iv_stats,
        "dispersion_daily": disp_daily_summary,
        "leveraged_etfs": etf_stats,
        "combined_lev_etf_turnover": {
            "last_pct_of_nvda_dvol": float(comb_eff_share.iloc[-1] * 100.0),
            "10d_avg_pct_of_nvda_dvol": float(comb_eff_share.tail(10).mean() * 100.0),
            "60d_avg_pct_of_nvda_dvol": float(comb_eff_share.tail(60).mean() * 100.0),
            "1y_pct_rank": _pct_rank_last(comb_eff_share),
        },
        "nvda_late_day_rebalance": nvda_late_stats,
        "tws_adjusted_last_available": not tws_nvda_adj.empty,
    }
    return result, spot_close, last_rth_date, tws_30m


def _compute_late_day_share(df_30m: pd.DataFrame) -> dict[str, Any]:
    if df_30m is None or df_30m.empty or "volume" not in df_30m.columns:
        return {"available": False}
    tmp = df_30m.copy()
    tmp["trade_date"] = tmp.index.strftime("%Y-%m-%d")
    tmp["is_last_30m"] = (tmp.index.hour == 15) & (tmp.index.minute >= 30)
    daily_tot = tmp.groupby("trade_date")["volume"].sum()
    daily_last = tmp.loc[tmp["is_last_30m"]].groupby("trade_date")["volume"].sum()
    ratio = (daily_last.reindex(daily_tot.index).fillna(0.0) / daily_tot.replace(0.0, np.nan)).dropna()
    if ratio.empty:
        return {"available": False}
    last10 = ratio.tail(10)
    prior50 = ratio.iloc[:-10].tail(50) if len(ratio) > 10 else pd.Series(dtype=float)
    return {
        "available": True,
        "trading_days": int(len(ratio)),
        "last_date": str(ratio.index[-1]),
        "last_day_pct": float(ratio.iloc[-1] * 100.0),
        "last_10d_avg_pct": float(last10.mean() * 100.0),
        "prior_50d_avg_pct": float(prior50.mean() * 100.0) if not prior50.empty else None,
        "pct_delta_vs_prior_pp": float((last10.mean() - prior50.mean()) * 100.0) if not prior50.empty else None,
        "60d_pct_rank_of_last10d_mean": float(100.0 * np.mean(ratio.values <= last10.mean())),
    }


# ---------------------------------------------------------------------------
# Stage 2.2: Full Option Chain OI, Churn, GEX & Skew
# ---------------------------------------------------------------------------
def stage_option_chain(
    spot_close: float,
    last_rth_date: str,
    curve: dict[str, Any] | None,
    div_yield: float,
) -> dict[str, Any]:
    print(f"[Stage 2.2] Fetching NVDA option chains (first 6 expiries) around S0={spot_close:.2f}...")
    tkr = yf.Ticker("NVDA")
    expiries = list(tkr.options[:6])
    val_time_str = f"{last_rth_date} 16:00"

    all_rows: list[dict[str, Any]] = []
    for exp in expiries:
        chain = tkr.option_chain(exp)
        _, _, hours_rem, t_years = compute_time_to_expiry(f"{exp} 16:00", valuation_time=val_time_str)
        r = _interp_rate(curve, t_years, fallback=0.043)
        for opt_type, df_side in (("call", chain.calls), ("put", chain.puts)):
            for _, row in df_side.iterrows():
                strike = float(row["strike"])
                bid = float(row["bid"]) if pd.notna(row["bid"]) else 0.0
                ask = float(row["ask"]) if pd.notna(row["ask"]) else 0.0
                last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else 0.0
                vol = float(row["volume"]) if pd.notna(row["volume"]) else 0.0
                oi = float(row["openInterest"]) if pd.notna(row["openInterest"]) else 0.0
                yf_iv = float(row["impliedVolatility"]) if pd.notna(row["impliedVolatility"]) else np.nan
                mid = 0.5 * (bid + ask) if (bid > 0.0 and ask >= bid) else 0.0
                spread = (ask - bid) if (bid > 0.0 and ask >= bid) else np.nan

                all_rows.append(
                    {
                        "expiry": exp,
                        "dte_cal": round(hours_rem / 24.0, 2),
                        "t_years": t_years,
                        "rate": r,
                        "dividend_yield": div_yield,
                        "option_type": opt_type,
                        "contractSymbol": str(row.get("contractSymbol", "")),
                        "strike": strike,
                        "bid": bid,
                        "ask": ask,
                        "mid": mid,
                        "spread": spread,
                        "last": last,
                        "volume": vol,
                        "openInterest": oi,
                        "yf_iv": yf_iv,
                    }
                )

    raw_df = pd.DataFrame(all_rows)
    raw_csv = DATA_OUT_DIR / "nvda_option_chains.csv"
    raw_df.to_csv(raw_csv, index=False)

    # Filter strikes to [0.70 * S0, 1.35 * S0] for Greeks/GEX/Skew
    lo_k, hi_k = 0.70 * spot_close, 1.35 * spot_close
    df = raw_df[(raw_df["strike"] >= lo_k) & (raw_df["strike"] <= hi_k)].copy()

    ivs_solved: list[float] = []
    iv_sources: list[str] = []
    deltas: list[float] = []
    gammas: list[float] = []
    vegas: list[float] = []
    thetas: list[float] = []

    for _, row in df.iterrows():
        bid, ask, mid, spread = row["bid"], row["ask"], row["mid"], row["spread"]
        k, t_y, r, q, opt = row["strike"], row["t_years"], row["rate"], row["dividend_yield"], row["option_type"]
        yf_iv = row["yf_iv"]
        iv_val = np.nan
        iv_src = "none"

        if t_y > 0.0 and bid > 0.0 and ask >= bid and math.isfinite(spread) and spread <= max(0.50, 0.35 * mid):
            try:
                solved = implied_volatility(
                    market_price=mid,
                    spot=spot_close,
                    strike=k,
                    t_years=t_y,
                    option_type=opt,
                    rate=r,
                    dividend_yield=q,
                    model="bsm",
                )
                if math.isfinite(solved) and 0.01 < solved < 3.5:
                    iv_val = float(solved)
                    iv_src = "bsm_mid"
            except Exception:
                pass

        if not math.isfinite(iv_val) and math.isfinite(yf_iv) and 0.01 < yf_iv < 3.0:
            iv_val = float(yf_iv)
            iv_src = "yf_iv"

        if math.isfinite(iv_val) and t_y > 0.0:
            g = bsm_price_and_greeks(spot_close, k, t_y, iv_val, opt, rate=r, dividend_yield=q)
            deltas.append(float(g["delta"]))
            gammas.append(float(g["gamma"]))
            vegas.append(float(g["vega"]))
            thetas.append(float(g["theta_per_day"]))
        else:
            deltas.append(np.nan)
            gammas.append(np.nan)
            vegas.append(np.nan)
            thetas.append(np.nan)

        ivs_solved.append(iv_val)
        iv_sources.append(iv_src)

    df["iv"] = ivs_solved
    df["iv_source"] = iv_sources
    df["delta"] = deltas
    df["gamma"] = gammas
    df["vega"] = vegas
    df["theta_per_day"] = thetas
    df["vol_to_oi"] = df["volume"] / np.maximum(df["openInterest"], 1.0)
    # Standard naive OI-based dealer GEX ($ per 1% underlying move)
    sign = np.where(df["option_type"] == "call", 1.0, -1.0)
    df["gex_usd_per_1pct"] = sign * df["openInterest"] * df["gamma"].fillna(0.0) * 100.0 * (spot_close ** 2) * 0.01

    # Save enriched CSV
    df.to_csv(raw_csv, index=False)

    # 1) Aggregate & Front-Week Put/Call Ratios (use raw_df for all-strike totals too, plus filtered)
    calls_all = raw_df[raw_df["option_type"] == "call"]
    puts_all = raw_df[raw_df["option_type"] == "put"]
    call_vol_tot, put_vol_tot = float(calls_all["volume"].sum()), float(puts_all["volume"].sum())
    call_oi_tot, put_oi_tot = float(calls_all["openInterest"].sum()), float(puts_all["openInterest"].sum())

    front_all = raw_df[raw_df["dte_cal"] <= 7.0]
    f_calls = front_all[front_all["option_type"] == "call"]
    f_puts = front_all[front_all["option_type"] == "put"]
    f_call_vol, f_put_vol = float(f_calls["volume"].sum()), float(f_puts["volume"].sum())
    f_call_oi, f_put_oi = float(f_calls["openInterest"].sum()), float(f_puts["openInterest"].sum())

    # 2) Speculative Churn
    top_vol_strikes = []
    for _, row in df.sort_values("volume", ascending=False).head(8).iterrows():
        top_vol_strikes.append(
            {
                "expiry": str(row["expiry"]),
                "strike": float(row["strike"]),
                "type": str(row["option_type"]).upper(),
                "volume": int(row["volume"]),
                "oi": int(row["openInterest"]),
                "vol_to_oi": round(float(row["vol_to_oi"]), 2),
                "iv_pct": round(float(row["iv"] * 100.0), 2) if math.isfinite(row["iv"]) else None,
            }
        )

    high_churn_df = df[df["volume"] >= 2000].sort_values("vol_to_oi", ascending=False).head(5)
    top_churn_strikes = [
        {
            "expiry": str(row["expiry"]),
            "strike": float(row["strike"]),
            "type": str(row["option_type"]).upper(),
            "volume": int(row["volume"]),
            "oi": int(row["openInterest"]),
            "vol_to_oi": round(float(row["vol_to_oi"]), 2),
        }
        for _, row in high_churn_df.iterrows()
    ]

    # 3) Strike Concentration (Call Wall / Put Wall, HHI, Max Pain)
    call_oi_by_k = calls_all.groupby("strike")["openInterest"].sum().sort_values(ascending=False)
    put_oi_by_k = puts_all.groupby("strike")["openInterest"].sum().sort_values(ascending=False)
    call_hhi = float(np.sum((call_oi_by_k / max(call_oi_tot, 1.0)) ** 2))
    put_hhi = float(np.sum((put_oi_by_k / max(put_oi_tot, 1.0)) ** 2))

    top3_calls = [
        {"strike": float(k), "oi": int(v), "share_pct": round(float(v / max(call_oi_tot, 1.0) * 100.0), 2)}
        for k, v in call_oi_by_k.head(3).items()
    ]
    top3_puts = [
        {"strike": float(k), "oi": int(v), "share_pct": round(float(v / max(put_oi_tot, 1.0) * 100.0), 2)}
        for k, v in put_oi_by_k.head(3).items()
    ]

    # Max Pain (across all 6 expiries combined + nearest expiry)
    def _max_pain(sub_df: pd.DataFrame) -> float | None:
        strikes = sorted(sub_df["strike"].unique())
        if not strikes:
            return None
        c_oi = sub_df[sub_df["option_type"] == "call"].groupby("strike")["openInterest"].sum()
        p_oi = sub_df[sub_df["option_type"] == "put"].groupby("strike")["openInterest"].sum()
        ks_c, vs_c = c_oi.index.values.astype(float), c_oi.values.astype(float)
        ks_p, vs_p = p_oi.index.values.astype(float), p_oi.values.astype(float)
        best_k, best_pain = None, float("inf")
        for s_test in strikes:
            pain_c = float(np.sum(np.maximum(s_test - ks_c, 0.0) * vs_c))
            pain_p = float(np.sum(np.maximum(ks_p - s_test, 0.0) * vs_p))
            tot = pain_c + pain_p
            if tot < best_pain:
                best_pain = tot
                best_k = float(s_test)
        return best_k

    max_pain_all6 = _max_pain(raw_df)
    max_pain_front = _max_pain(raw_df[raw_df["expiry"] == expiries[0]]) if expiries else None

    # 4) Dealer GEX Profile & Zero-Gamma Flip across fine grid [0.80*S0, 1.20*S0]
    gex_by_k = df.groupby("strike")["gex_usd_per_1pct"].sum().sort_index()
    net_gex_s0 = float(gex_by_k.sum())
    peak_pos_k = float(gex_by_k.idxmax())
    peak_pos_val = float(gex_by_k.max())
    peak_neg_k = float(gex_by_k.idxmin())
    peak_neg_val = float(gex_by_k.min())

    # Active rows with valid IV & OI > 0 for grid recomputation
    gex_valid = df[(df["openInterest"] > 0) & df["iv"].notna() & (df["t_years"] > 0.0)].copy()
    spot_grid = np.linspace(0.80 * spot_close, 1.20 * spot_close, 81)
    k_arr = gex_valid["strike"].values
    t_arr = gex_valid["t_years"].values
    iv_arr = gex_valid["iv"].values
    r_arr = gex_valid["rate"].values
    q_arr = gex_valid["dividend_yield"].values
    oi_arr = gex_valid["openInterest"].values
    opt_arr = gex_valid["option_type"].values
    sign_arr = np.where(opt_arr == "call", 1.0, -1.0)

    grid_gex: list[float] = []
    for s_test in spot_grid:
        s_val = float(s_test)
        total = 0.0
        for i in range(len(k_arr)):
            g_val = bsm_price_and_greeks(
                s_val, float(k_arr[i]), float(t_arr[i]), float(iv_arr[i]), str(opt_arr[i]),
                rate=float(r_arr[i]), dividend_yield=float(q_arr[i])
            )["gamma"]
            total += float(sign_arr[i]) * float(oi_arr[i]) * g_val * 100.0 * (s_val ** 2) * 0.01
        grid_gex.append(total)

    grid_gex_arr = np.asarray(grid_gex, dtype=np.float64)
    flip_prices: list[float] = []
    for i in range(len(spot_grid) - 1):
        g0, g1 = grid_gex_arr[i], grid_gex_arr[i + 1]
        if g0 == 0.0:
            flip_prices.append(float(spot_grid[i]))
        elif g0 * g1 < 0.0:
            frac = abs(g0) / (abs(g0) + abs(g1))
            flip_prices.append(float(spot_grid[i] + frac * (spot_grid[i + 1] - spot_grid[i])))
    zero_gamma_flip = min(flip_prices, key=lambda x: abs(x - spot_close)) if flip_prices else None

    # 5) 25-Delta Skew & Smile Curvature by Expiry
    skew_by_expiry: list[dict[str, Any]] = []
    for exp in expiries:
        sub = df[(df["expiry"] == exp) & df["iv"].notna() & df["delta"].notna()]
        c_sub = sub[sub["option_type"] == "call"].sort_values("delta")
        p_sub = sub[sub["option_type"] == "put"].sort_values("delta")
        dte = float(sub["dte_cal"].iloc[0]) if not sub.empty else None

        def _interp_iv_at_delta(sdf: pd.DataFrame, target_d: float) -> float | None:
            if sdf.empty:
                return None
            # Collapse duplicates and restrict to monotonic range
            g = sdf.groupby("delta")["iv"].mean().sort_index()
            ds, ivs = g.index.values, g.values
            if ds.size < 2 or target_d < ds[0] or target_d > ds[-1]:
                idx = int(np.argmin(np.abs(ds - target_d)))
                return float(ivs[idx]) if abs(ds[idx] - target_d) <= 0.15 else None
            return float(np.interp(target_d, ds, ivs))

        iv_25c = _interp_iv_at_delta(c_sub, 0.25)
        iv_50c = _interp_iv_at_delta(c_sub, 0.50)
        iv_25p = _interp_iv_at_delta(p_sub, -0.25)
        iv_50p = _interp_iv_at_delta(p_sub, -0.50)
        atm_parts = [v for v in (iv_50c, iv_50p) if v is not None]
        iv_atm = float(np.mean(atm_parts)) if atm_parts else None
        rr_25d = (iv_25c - iv_25p) if (iv_25c is not None and iv_25p is not None) else None
        bf_25d = (0.5 * (iv_25c + iv_25p) - iv_atm) if (iv_25c is not None and iv_25p is not None and iv_atm is not None) else None

        exp_c_all = raw_df[(raw_df["expiry"] == exp) & (raw_df["option_type"] == "call")]
        exp_p_all = raw_df[(raw_df["expiry"] == exp) & (raw_df["option_type"] == "put")]
        skew_by_expiry.append(
            {
                "expiry": exp,
                "dte_cal": dte,
                "call_vol": int(exp_c_all["volume"].sum()),
                "put_vol": int(exp_p_all["volume"].sum()),
                "call_oi": int(exp_c_all["openInterest"].sum()),
                "put_oi": int(exp_p_all["openInterest"].sum()),
                "iv_atm_pct": round(iv_atm * 100.0, 2) if iv_atm is not None else None,
                "iv_25c_pct": round(iv_25c * 100.0, 2) if iv_25c is not None else None,
                "iv_25p_pct": round(iv_25p * 100.0, 2) if iv_25p is not None else None,
                "rr_25d_c_minus_p_pct": round(rr_25d * 100.0, 2) if rr_25d is not None else None,
                "bf_25d_pct": round(bf_25d * 100.0, 2) if bf_25d is not None else None,
            }
        )

    return {
        "valuation_time_et": f"{last_rth_date} 16:00 America/New_York",
        "spot_used": spot_close,
        "dividend_yield_cont": div_yield,
        "expiries_covered": expiries,
        "contracts_raw": int(len(raw_df)),
        "contracts_filtered_70_135": int(len(df)),
        "iv_source_counts": {k: int(v) for k, v in df["iv_source"].value_counts().items()},
        "put_call_ratios": {
            "total_call_vol": int(call_vol_tot),
            "total_put_vol": int(put_vol_tot),
            "total_pc_vol_ratio": put_vol_tot / max(call_vol_tot, 1.0),
            "total_call_oi": int(call_oi_tot),
            "total_put_oi": int(put_oi_tot),
            "total_pc_oi_ratio": put_oi_tot / max(call_oi_tot, 1.0),
            "front_week_call_vol": int(f_call_vol),
            "front_week_put_vol": int(f_put_vol),
            "front_week_pc_vol_ratio": f_put_vol / max(f_call_vol, 1.0),
            "front_week_call_oi": int(f_call_oi),
            "front_week_put_oi": int(f_put_oi),
            "front_week_pc_oi_ratio": f_put_oi / max(f_call_oi, 1.0),
            "front_week_vol_share_of_6exp_pct": (f_call_vol + f_put_vol) / max(call_vol_tot + put_vol_tot, 1.0) * 100.0,
        },
        "churn": {
            "call_vol_to_oi": call_vol_tot / max(call_oi_tot, 1.0),
            "put_vol_to_oi": put_vol_tot / max(put_oi_tot, 1.0),
            "front_week_call_vol_to_oi": f_call_vol / max(f_call_oi, 1.0),
            "front_week_put_vol_to_oi": f_put_vol / max(f_put_oi, 1.0),
            "top_volume_contracts": top_vol_strikes,
            "top_churn_contracts_min2k_vol": top_churn_strikes,
        },
        "concentration": {
            "call_oi_hhi": call_hhi,
            "put_oi_hhi": put_hhi,
            "top3_call_walls": top3_calls,
            "top3_put_walls": top3_puts,
            "max_pain_all_6_exp": max_pain_all6,
            "max_pain_front_exp": max_pain_front,
        },
        "dealer_gex_naive_oi": {
            "convention": "Call=+OI*gamma*100*S^2*0.01, Put=-OI*gamma*100*S^2*0.01 (USD per 1% spot move)",
            "net_gex_at_spot_usd_m": net_gex_s0 / 1e6,
            "regime": "POSITIVE_GAMMA_PINNING" if net_gex_s0 >= 0 else "NEGATIVE_GAMMA_AMPLIFYING",
            "peak_positive_gamma_strike": peak_pos_k,
            "peak_positive_gamma_usd_m": peak_pos_val / 1e6,
            "peak_negative_gamma_strike": peak_neg_k,
            "peak_negative_gamma_usd_m": peak_neg_val / 1e6,
            "zero_gamma_flip_price": zero_gamma_flip,
            "all_zero_crossings": flip_prices,
            "distance_spot_to_flip_pct": ((spot_close / zero_gamma_flip - 1.0) * 100.0) if zero_gamma_flip else None,
            "net_gex_by_strike_near_spot": [
                {"strike": float(k), "net_gex_usd_m": round(float(v / 1e6), 2)}
                for k, v in gex_by_k.loc[(gex_by_k.index >= 0.88 * spot_close) & (gex_by_k.index <= 1.12 * spot_close)].items()
            ],
        },
        "skew_by_expiry": skew_by_expiry,
    }


# ---------------------------------------------------------------------------
# Stage 2.3: Multi-Asset Synchronized Bars & Higher-Order Tensor Crowding
# ---------------------------------------------------------------------------
def _tensor_mode1_metrics(T: np.ndarray, nvda_idx: int = 0) -> dict[str, float]:
    """Compute Frobenius norm, mode-1 reduced density matrix spectra, vN entropy & Quantum Functional."""
    M = T.shape[0]
    frob = float(np.linalg.norm(T))
    if not math.isfinite(frob) or frob <= 1e-12:
        return {
            "frob_norm": 0.0,
            "sigma_1": 1.0 / M,
            "vn_entropy_bits": math.log2(M),
            "quantum_functional": float(M),
            "nvda_wire_share": 1.0 / M,
            "max_wire_share": 1.0 / M,
        }
    psi = T / frob
    mat1 = psi.reshape(M, M * M)
    rho = mat1 @ mat1.T
    # Numerical symmetrization and trace check
    rho = 0.5 * (rho + rho.T)
    eigvals = np.linalg.eigvalsh(rho)[::-1]
    eigvals = np.clip(eigvals, 0.0, None)
    s = float(np.sum(eigvals))
    if s > 0.0:
        eigvals /= s
    nz = eigvals[eigvals > 1e-15]
    h_vn = float(-np.sum(nz * np.log2(nz)))
    return {
        "frob_norm": frob,
        "sigma_1": float(eigvals[0]),
        "vn_entropy_bits": h_vn,
        "quantum_functional": float(2.0 ** h_vn),
        "nvda_wire_share": float(rho[nvda_idx, nvda_idx]),
        "max_wire_share": float(np.max(np.diag(rho))),
    }


def _distinct_triple_mask(M: int) -> np.ndarray:
    idx = np.arange(M)
    i, j, k = np.meshgrid(idx, idx, idx, indexing="ij")
    return (i != j) & (j != k) & (i != k)


def stage_higher_order_tensor_crowding(tws_30m: dict[str, pd.DataFrame]) -> dict[str, Any]:
    print("[Stage 2.3] Computing multi-asset 30m returns & higher-order tensor spectral crowding...")
    price_series: dict[str, pd.Series] = {}
    sources_used: dict[str, str] = {}

    for sym in UNIVERSE:
        df_s = tws_30m.get(sym, pd.DataFrame())
        src = "TWS_30m"
        if df_s.empty or len(df_s) < 300:
            df_yf = _yf_intraday_30m(sym, period="60d")
            if not df_yf.empty:
                df_s = df_yf
                src = "yfinance_30m"
        if df_s.empty:
            raise RuntimeError(f"Missing 30m intraday data for {sym} from both TWS and yfinance.")
        # Normalize timestamps to exact minute floor in ET
        s = df_s["close"].copy()
        s.index = s.index.floor("30min")
        s = s[~s.index.duplicated(keep="last")]
        price_series[sym] = s
        sources_used[sym] = src

    prices = pd.DataFrame(price_series).dropna(how="any").sort_index()
    # Compute within-day + overnight log returns across synchronized bars
    log_rets = np.log(prices / prices.shift(1)).dropna(how="any")
    rets_csv = DATA_OUT_DIR / "multi_asset_30m_returns.csv"
    log_rets.to_csv(rets_csv)

    # Synchronized 30m IV for NVDA and QQQ (from TWS if available)
    iv_nvda_30m = tws_30m.get("NVDA_IV", pd.DataFrame())
    iv_qqq_30m = tws_30m.get("QQQ_IV", pd.DataFrame())
    iv_30m_df = pd.DataFrame()
    if not iv_nvda_30m.empty and not iv_qqq_30m.empty:
        s1 = iv_nvda_30m["close"].copy()
        s1.index = s1.index.floor("30min")
        s1 = s1[~s1.index.duplicated(keep="last")]
        s2 = iv_qqq_30m["close"].copy()
        s2.index = s2.index.floor("30min")
        s2 = s2[~s2.index.duplicated(keep="last")]
        iv_30m_df = pd.concat([s1.rename("nvda_iv"), s2.rename("qqq_iv")], axis=1).dropna()
        iv_30m_df["iv_ratio"] = iv_30m_df["nvda_iv"] / iv_30m_df["qqq_iv"]
        iv_30m_df["iv_spread"] = iv_30m_df["nvda_iv"] - iv_30m_df["qqq_iv"]

    M = len(UNIVERSE)
    mask_distinct = _distinct_triple_mask(M)
    nvda_idx = UNIVERSE.index("NVDA")
    qqq_idx = UNIVERSE.index("QQQ")
    W = ROLLING_WINDOW_BARS
    if len(log_rets) <= W:
        raise RuntimeError(f"Insufficient aligned 30m return bars ({len(log_rets)}) for window W={W}.")

    X = log_rets[list(UNIVERSE)].values
    ts_idx = log_rets.index

    records: list[dict[str, Any]] = []
    # Step by 1 bar for smooth rolling empirical percentiles
    for end in range(W, len(X) + 1):
        win = X[end - W : end]
        mu = win.mean(axis=0, keepdims=True)
        sd = win.std(axis=0, ddof=1, keepdims=True)
        sd = np.where(sd <= 1e-12, 1.0, sd)
        Z = (win - mu) / sd  # shape (W, M)

        # 1) 2nd-Order Matrix Crowding
        C = (Z.T @ Z) / W
        eig_c = np.linalg.eigvalsh(C)[::-1]
        pca1_ratio = float(eig_c[0] / M)
        nvda_corrs = np.delete(C[nvda_idx, :], nvda_idx)
        nvda_mean_corr = float(np.mean(nvda_corrs))
        nvda_qqq_corr = float(C[nvda_idx, qqq_idx])

        # Realized vol ratio & beta (for dispersion wedge)
        raw_sd = win.std(axis=0, ddof=1)
        rv_ratio_nvda_qqq = float(raw_sd[nvda_idx] / max(raw_sd[qqq_idx], 1e-12))
        nvda_qqq_beta = nvda_qqq_corr * rv_ratio_nvda_qqq

        # 2) 3rd-Order Joint Tail-Shock Tensor (distinct triples i != j != k, max(|z|) > 1.0)
        # Note: einsum over all (t,i,j,k) is fast for W=130, M=7 (~45k ops)
        abs_z = np.abs(Z)
        # Build mask per bar (t, i, j, k): max(|z_i|, |z_j|, |z_k|) > 1.0
        # Equivalent to: T_tail = full_cube - cube_where_all_le_1
        Z_quiet = np.where(abs_z <= 1.0, Z, 0.0)
        T_all = np.einsum("ti,tj,tk->ijk", Z, Z, Z) / W
        T_quiet = np.einsum("ti,tj,tk->ijk", Z_quiet, Z_quiet, Z_quiet) / W
        T_tail = (T_all - T_quiet) * mask_distinct

        # 3) 3rd-Order Downside Co-Liquidation Tensor (distinct triples i != j != k)
        D = np.maximum(-Z, 0.0)
        T_down = (np.einsum("ti,tj,tk->ijk", D, D, D) / W) * mask_distinct

        tail_m = _tensor_mode1_metrics(T_tail, nvda_idx=nvda_idx)
        down_m = _tensor_mode1_metrics(T_down, nvda_idx=nvda_idx)

        records.append(
            {
                "dt_et": ts_idx[end - 1].isoformat(),
                "pca1_absorption_ratio": pca1_ratio,
                "nvda_mean_corr": nvda_mean_corr,
                "nvda_qqq_corr": nvda_qqq_corr,
                "rv_ratio_nvda_qqq": rv_ratio_nvda_qqq,
                "nvda_qqq_beta": nvda_qqq_beta,
                "tail_frob_norm": tail_m["frob_norm"],
                "tail_sigma1": tail_m["sigma_1"],
                "tail_vn_entropy_bits": tail_m["vn_entropy_bits"],
                "tail_quantum_functional": tail_m["quantum_functional"],
                "tail_nvda_wire_share": tail_m["nvda_wire_share"],
                "down_frob_norm": down_m["frob_norm"],
                "down_sigma1": down_m["sigma_1"],
                "down_vn_entropy_bits": down_m["vn_entropy_bits"],
                "down_quantum_functional": down_m["quantum_functional"],
                "down_nvda_wire_share": down_m["nvda_wire_share"],
            }
        )

    roll_df = pd.DataFrame(records)
    # Higher-order crowding gap across rolling windows
    roll_df["pct_pca1"] = _pct_rank_array(roll_df["pca1_absorption_ratio"].values)
    roll_df["pct_nvda_corr"] = _pct_rank_array(roll_df["nvda_mean_corr"].values)
    roll_df["pct_2nd_order"] = 0.5 * (roll_df["pct_pca1"] + roll_df["pct_nvda_corr"])

    roll_df["pct_down_norm"] = _pct_rank_array(roll_df["down_frob_norm"].values)
    roll_df["pct_down_nvda_wire"] = _pct_rank_array(roll_df["down_nvda_wire_share"].values)
    roll_df["pct_3rd_order_down"] = 0.5 * (roll_df["pct_down_norm"] + roll_df["pct_down_nvda_wire"])
    roll_df["higher_order_crowding_gap_pp"] = roll_df["pct_3rd_order_down"] - roll_df["pct_2nd_order"]

    roll_csv = DATA_OUT_DIR / "rolling_crowding_timeseries.csv"
    roll_df.to_csv(roll_csv, index=False)

    # Latest window breakdown: top 3 distinct triples driving downside co-liquidation & NVDA pairwise corr
    win_last = X[-W:]
    Z_last = (win_last - win_last.mean(axis=0, keepdims=True)) / np.where(
        win_last.std(axis=0, ddof=1, keepdims=True) <= 1e-12, 1.0, win_last.std(axis=0, ddof=1, keepdims=True)
    )
    C_last = (Z_last.T @ Z_last) / W
    D_last = np.maximum(-Z_last, 0.0)
    T_down_last = (np.einsum("ti,tj,tk->ijk", D_last, D_last, D_last) / W) * mask_distinct
    T_tail_last = (
        np.einsum("ti,tj,tk->ijk", Z_last, Z_last, Z_last) / W
        - np.einsum(
            "ti,tj,tk->ijk",
            np.where(np.abs(Z_last) <= 1.0, Z_last, 0.0),
            np.where(np.abs(Z_last) <= 1.0, Z_last, 0.0),
            np.where(np.abs(Z_last) <= 1.0, Z_last, 0.0),
        )
        / W
    ) * mask_distinct

    # Unique unordered triples i < j < k
    triples_down = []
    for i in range(M):
        for j in range(i + 1, M):
            for k in range(j + 1, M):
                triples_down.append(
                    {
                        "triple": f"{UNIVERSE[i]}-{UNIVERSE[j]}-{UNIVERSE[k]}",
                        "down_co_liq_score": round(float(T_down_last[i, j, k]), 4),
                        "tail_co_skew_score": round(float(T_tail_last[i, j, k]), 4),
                        "includes_nvda": (i == nvda_idx),
                    }
                )
    triples_down.sort(key=lambda d: d["down_co_liq_score"], reverse=True)

    # Full-sample NVDA wire shares for comparison across assets
    down_last_psi = T_down_last / max(float(np.linalg.norm(T_down_last)), 1e-12)
    mat1_last = down_last_psi.reshape(M, M * M)
    rho_last = mat1_last @ mat1_last.T
    wire_shares_by_asset = {
        UNIVERSE[idx]: round(float(rho_last[idx, idx] * 100.0), 2) for idx in range(M)
    }

    # Dispersion wedge (30m IV ratio vs realized vol ratio & realized corr)
    disp_30m_summary: dict[str, Any] = {"available": False}
    if not iv_30m_df.empty:
        latest_iv_row = iv_30m_df.iloc[-1]
        last_rv_ratio = float(roll_df["rv_ratio_nvda_qqq"].iloc[-1])
        last_corr = float(roll_df["nvda_qqq_corr"].iloc[-1])
        implied_minus_realized_ratio = float(latest_iv_row["iv_ratio"] - last_rv_ratio)
        disp_30m_summary = {
            "available": True,
            "obs": int(len(iv_30m_df)),
            "as_of": iv_30m_df.index[-1].isoformat(),
            "nvda_iv_last": float(latest_iv_row["nvda_iv"]),
            "qqq_iv_last": float(latest_iv_row["qqq_iv"]),
            "iv_ratio_last": float(latest_iv_row["iv_ratio"]),
            "iv_ratio_60d_pct_rank": _pct_rank_last(iv_30m_df["iv_ratio"]),
            "iv_spread_last": float(latest_iv_row["iv_spread"]),
            "realized_vol_ratio_10d": last_rv_ratio,
            "realized_corr_nvda_qqq_10d": last_corr,
            "dispersion_wedge_iv_minus_rv_ratio": implied_minus_realized_ratio,
        }

    # Check non-zero tail-minus-2nd-order comparison: latest row vs 60d average
    last = roll_df.iloc[-1]
    gap_pp = float(last["higher_order_crowding_gap_pp"])
    if gap_pp >= 15.0:
        tensor_regime = "HIDDEN_HIGHER_ORDER_CROWDING_ELEVATED"
    elif gap_pp <= -15.0:
        tensor_regime = "PAIRWISE_BETA_DOMINATED_LOW_TAIL_COUPLING"
    else:
        tensor_regime = "BALANCED_2ND_AND_3RD_ORDER_COUPLING"

    return {
        "universe": list(UNIVERSE),
        "sources_used": sources_used,
        "aligned_30m_bars": int(len(log_rets)),
        "date_range_start": ts_idx[0].isoformat(),
        "date_range_end": ts_idx[-1].isoformat(),
        "rolling_window_bars": W,
        "rolling_windows_count": int(len(roll_df)),
        "latest_2nd_order": {
            "pca1_absorption_ratio": float(last["pca1_absorption_ratio"]),
            "pca1_60d_pct_rank": float(last["pct_pca1"]),
            "nvda_mean_pairwise_corr": float(last["nvda_mean_corr"]),
            "nvda_mean_corr_60d_pct_rank": float(last["pct_nvda_corr"]),
            "nvda_qqq_corr": float(last["nvda_qqq_corr"]),
            "nvda_qqq_beta_10d": float(last["nvda_qqq_beta"]),
            "nvda_pairwise_corrs_latest": {
                UNIVERSE[j]: round(float(C_last[nvda_idx, j]), 4) for j in range(M) if j != nvda_idx
            },
        },
        "latest_3rd_order_tail": {
            "frob_norm": float(last["tail_frob_norm"]),
            "frob_norm_60d_pct_rank": _pct_rank_last(roll_df["tail_frob_norm"]),
            "sigma_1": float(last["tail_sigma1"]),
            "vn_entropy_bits": float(last["tail_vn_entropy_bits"]),
            "quantum_functional_2_pow_H": float(last["tail_quantum_functional"]),
            "nvda_wire_share_pct": float(last["tail_nvda_wire_share"] * 100.0),
            "nvda_wire_share_60d_pct_rank": _pct_rank_last(roll_df["tail_nvda_wire_share"]),
        },
        "latest_3rd_order_downside_coliq": {
            "frob_norm": float(last["down_frob_norm"]),
            "frob_norm_60d_pct_rank": float(last["pct_down_norm"]),
            "sigma_1": float(last["down_sigma1"]),
            "vn_entropy_bits": float(last["down_vn_entropy_bits"]),
            "quantum_functional_2_pow_H": float(last["down_quantum_functional"]),
            "nvda_wire_share_pct": float(last["down_nvda_wire_share"] * 100.0),
            "nvda_wire_share_60d_pct_rank": float(last["pct_down_nvda_wire"]),
            "wire_shares_all_assets_pct": wire_shares_by_asset,
            "top_10_downside_triples": triples_down[:10],
        },
        "higher_order_crowding_gap": {
            "pct_2nd_order_composite": float(last["pct_2nd_order"]),
            "pct_3rd_order_down_composite": float(last["pct_3rd_order_down"]),
            "gap_pp_3rd_minus_2nd": gap_pp,
            "regime": tensor_regime,
            "rolling_gap_min_pp": float(roll_df["higher_order_crowding_gap_pp"].min()),
            "rolling_gap_max_pp": float(roll_df["higher_order_crowding_gap_pp"].max()),
            "rolling_gap_median_pp": float(roll_df["higher_order_crowding_gap_pp"].median()),
        },
        "dispersion_30m": disp_30m_summary,
        "rolling_series_summary": {
            "pca1_60d_min": float(roll_df["pca1_absorption_ratio"].min()),
            "pca1_60d_max": float(roll_df["pca1_absorption_ratio"].max()),
            "down_norm_60d_min": float(roll_df["down_frob_norm"].min()),
            "down_norm_60d_max": float(roll_df["down_frob_norm"].max()),
            "down_vn_entropy_min": float(roll_df["down_vn_entropy_bits"].min()),
            "down_vn_entropy_max": float(roll_df["down_vn_entropy_bits"].max()),
        },
    }


def _build_composite_score(
    und: dict[str, Any],
    opt: dict[str, Any],
    ten: dict[str, Any],
) -> dict[str, Any]:
    """Build transparent 0-100 sub-scores & weighted composite crowding index."""
    # 1) Options Surface & Speculative Churn (0-100)
    pc_vol = float(opt["put_call_ratios"]["total_pc_vol_ratio"])
    # Lower P/C volume ratio -> more call chasing crowding
    pc_score = float(np.clip((1.2 - pc_vol) / (1.2 - 0.35) * 100.0, 0.0, 100.0))
    call_churn = float(opt["churn"]["front_week_call_vol_to_oi"])
    churn_score = float(np.clip(call_churn / 5.0 * 100.0, 0.0, 100.0))
    front_rr = opt["skew_by_expiry"][0]["rr_25d_c_minus_p_pct"] if opt["skew_by_expiry"] else None
    skew_score = float(np.clip(((front_rr or 0.0) + 12.0) / 24.0 * 100.0, 0.0, 100.0))
    opt_score = float(0.40 * pc_score + 0.35 * churn_score + 0.25 * skew_score)

    # 2) Volatility & Dispersion Crowding (0-100)
    iv_pct = float((und.get("nvda_iv_stats") or {}).get("iv_percentile_1y_pct", 50.0))
    disp_pct = float((und.get("dispersion_daily") or {}).get("nvda_qqq_iv_ratio_1y_pct", 50.0))
    vol_disp_score = float(0.50 * iv_pct + 0.50 * disp_pct)

    # 3) Leveraged ETF Flow & Rebalance Crowding (0-100)
    etf_pct_rank = float((und.get("combined_lev_etf_turnover") or {}).get("1y_pct_rank", 50.0))
    nvdl_late_rank = float(
        (((und.get("leveraged_etfs") or {}).get("NVDL") or {}).get("late_day_rebalance") or {}).get(
            "60d_pct_rank_of_last10d_mean", 50.0
        )
    )
    etf_score = float(0.60 * etf_pct_rank + 0.40 * nvdl_late_rank)

    # 4) Higher-Order Tensor Coupling (0-100)
    tensor_score = float(ten["higher_order_crowding_gap"]["pct_3rd_order_down_composite"])
    pairwise_score = float(ten["higher_order_crowding_gap"]["pct_2nd_order_composite"])

    composite = float(0.30 * opt_score + 0.20 * vol_disp_score + 0.20 * etf_score + 0.30 * tensor_score)
    if composite >= 70.0:
        label = "HIGH_CROWDING"
    elif composite >= 50.0:
        label = "MODERATE_TO_ELEVATED"
    elif composite >= 30.0:
        label = "NEUTRAL_MODERATE"
    else:
        label = "LOW_CROWDING"

    return {
        "options_surface_score": opt_score,
        "options_components": {
            "call_chasing_pc_score": pc_score,
            "front_week_call_churn_score": churn_score,
            "front_week_25d_skew_score": skew_score,
        },
        "vol_dispersion_score": vol_disp_score,
        "leveraged_etf_flow_score": etf_score,
        "tensor_3rd_order_down_score": tensor_score,
        "classical_2nd_order_score": pairwise_score,
        "composite_crowding_0_100": composite,
        "label": label,
    }


def main() -> int:
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    curve, div_yield = _load_market_rates()
    ib: IB | None = None
    tws_connected = False
    try:
        try:
            ib = connect_tws(client_id=TWS_CLIENT_ID, readonly=True, timeout=15.0)
            tws_connected = ib.isConnected()
            print(f"[TWS] Connected readonly=True on client_id={TWS_CLIENT_ID}")
        except Exception as exc:
            print(f"[warn] TWS readonly connection failed ({exc}); falling back to yfinance where available.")
            ib = None

        und_summary, spot_close, last_rth_date, tws_30m = stage_underlying_and_etf(ib)
        opt_summary = stage_option_chain(spot_close, last_rth_date, curve, div_yield)
        tensor_summary = stage_higher_order_tensor_crowding(tws_30m)
    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()
            print("[TWS] Disconnected cleanly.")

    composite = _build_composite_score(und_summary, opt_summary, tensor_summary)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tws_readonly_connected": tws_connected,
        "tws_client_id": TWS_CLIENT_ID,
        "composite_verdict": composite,
        "underlying_vol_and_etf": und_summary,
        "options_microstructure": opt_summary,
        "higher_order_tensor_crowding": tensor_summary,
    }

    clean = _clean_json(summary)
    SUMMARY_OUT_PATH.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved summary JSON to {SUMMARY_OUT_PATH}")
    print(
        f"[VERDICT] Composite={clean['composite_verdict']['composite_crowding_0_100']:.1f} "
        f"({clean['composite_verdict']['label']}), "
        f"TensorGap={clean['higher_order_tensor_crowding']['higher_order_crowding_gap']['gap_pp_3rd_minus_2nd']:.1f}pp "
        f"({clean['higher_order_tensor_crowding']['higher_order_crowding_gap']['regime']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

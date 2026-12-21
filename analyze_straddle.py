"""Backtest and analyze QQQ opening long straddles ('开盘双买') using TWS data."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "output"

RISK_FREE_RATE = 0.045
COMMISSION_PER_STRADDLE_RT = 2.60  # $0.65 * 4 legs (2 open + 2 close)
MULTIPLIER = 100.0


def bs_call_put(spot: float, strike: float, t_years: float, rate: float, sigma: float) -> tuple[float, float]:
    """Black-Scholes European call and put values (no dividends)."""
    if t_years <= 0.0 or sigma <= 0.0:
        return max(spot - strike, 0.0), max(strike - spot, 0.0)
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-rate * t_years)
    call_px = spot * float(norm.cdf(d1)) - strike * disc * float(norm.cdf(d2))
    put_px = strike * disc * float(norm.cdf(-d2)) - spot * float(norm.cdf(-d1))
    return call_px, put_px


def bs_straddle(spot: float, strike: float, t_years: float, rate: float, sigma: float) -> float:
    c, p = bs_call_put(spot, strike, t_years, rate, sigma)
    return c + p


def implied_vol_from_straddle(
    market_straddle: float, spot: float, strike: float, t_years: float, rate: float = RISK_FREE_RATE
) -> float:
    intrinsic = abs(spot - strike)
    if market_straddle <= intrinsic + 1e-6:
        return 0.05
    return float(
        brentq(
            lambda sig: bs_straddle(spot, strike, t_years, rate, sig) - market_straddle,
            0.01,
            3.0,
            xtol=1e-6,
        )
    )


def _compute_spread_stats(ba_df: pd.DataFrame, mid_df_20: pd.DataFrame, mid_df_19: pd.DataFrame) -> dict:
    """Measure empirical bid-ask spreads from TWS BID_ASK 5-min RTH bars."""
    if ba_df.empty:
        return {
            "20261119": {"median_leg_spread": 0.06, "mean_leg_spread": 0.10, "median_pct": 0.015},
            "20261120": {"median_leg_spread": 0.05, "mean_leg_spread": 0.07, "median_pct": 0.008},
        }

    ba = ba_df.copy()
    ba["expiry"] = ba["expiry"].astype(str)
    # In IBKR BID_ASK historical bars, open = time-avg bid, close = time-avg ask
    ba["spread"] = (ba["close"] - ba["open"]).clip(lower=0.0)
    ba["mid_approx"] = 0.5 * (ba["open"] + ba["close"])

    mid_comb = pd.concat(
        [
            mid_df_19.assign(expiry=mid_df_19["expiry"].astype(str)),
            mid_df_20.assign(expiry=mid_df_20["expiry"].astype(str)),
        ],
        ignore_index=True,
    )
    merged = ba.merge(
        mid_comb[["datetime", "expiry", "strike", "right", "close"]].rename(columns={"close": "midpoint"}),
        on=["datetime", "expiry", "strike", "right"],
        how="left",
    )
    merged["ref_mid"] = merged["midpoint"].fillna(merged["mid_approx"])
    merged["spread_pct"] = np.where(merged["ref_mid"] > 0.05, merged["spread"] / merged["ref_mid"], np.nan)

    stats: dict[str, dict] = {}
    for exp in ["20261119", "20261120"]:
        sub = merged[merged["expiry"] == exp]
        if sub.empty:
            continue
        by_right = {}
        for r in ("C", "P"):
            sr = sub[sub["right"] == r]
            if not sr.empty:
                by_right[r] = {
                    "median_spread": float(sr["spread"].median()),
                    "mean_spread": float(sr["spread"].mean()),
                }
        stats[exp] = {
            "bars": int(len(sub)),
            "median_leg_spread": float(sub["spread"].median()),
            "mean_leg_spread": float(sub["spread"].mean()),
            "median_pct": float(sub["spread_pct"].median()),
            "mean_pct": float(sub["spread_pct"].mean()),
            "by_right": by_right,
            "round_trip_slippage_dollars": float(2.0 * sub["spread"].median() * MULTIPLIER),
        }
    return stats


def _strategy_catalog() -> list[tuple[str, Callable[[float, pd.DataFrame], tuple[float, str]]]]:
    """Return ordered list of causal intraday exit rules."""

    def hold_close(_entry: float, bars: pd.DataFrame) -> tuple[float, str]:
        row = bars.iloc[-1]
        return float(row["straddle_close"]), str(row["hhmm"])

    def make_fixed_time(target_hhmm: str) -> Callable[[float, pd.DataFrame], tuple[float, str]]:
        def _fn(_entry: float, bars: pd.DataFrame) -> tuple[float, str]:
            match = bars[bars["hhmm"] >= target_hhmm]
            row = match.iloc[0] if not match.empty else bars.iloc[-1]
            return float(row["straddle_close"]), str(row["hhmm"])

        return _fn

    def make_tp_sl(tp: float, sl: float) -> Callable[[float, pd.DataFrame], tuple[float, str]]:
        def _fn(entry: float, bars: pd.DataFrame) -> tuple[float, str]:
            for row in bars.itertuples(index=False):
                ret = row.straddle_close / entry - 1.0
                if ret >= tp or ret <= -sl:
                    return float(row.straddle_close), str(row.hhmm)
            last = bars.iloc[-1]
            return float(last["straddle_close"]), str(last["hhmm"])

        return _fn

    def trailing_stop(entry: float, bars: pd.DataFrame) -> tuple[float, str]:
        peak_val = entry
        activated = False
        for row in bars.itertuples(index=False):
            val = float(row.straddle_close)
            if val > peak_val:
                peak_val = val
            if peak_val >= entry * 1.15:
                activated = True
            if activated and val <= peak_val * (1.0 - 0.08):
                return val, str(row.hhmm)
        last = bars.iloc[-1]
        return float(last["straddle_close"]), str(last["hhmm"])

    return [
        ("Hold to Close (16:00 ET)", hold_close),
        ("Fixed 30m (10:00 ET)", make_fixed_time("09:55")),
        ("Fixed 1h (10:30 ET)", make_fixed_time("10:25")),
        ("Fixed 2h (11:30 ET)", make_fixed_time("11:25")),
        ("Fixed 4.5h (14:00 ET)", make_fixed_time("13:55")),
        ("TP +15% / SL -15%", make_tp_sl(0.15, 0.15)),
        ("TP +25% / SL -15%", make_tp_sl(0.25, 0.15)),
        ("TP +30% / SL -20%", make_tp_sl(0.30, 0.20)),
        ("TP +50% / SL -30%", make_tp_sl(0.50, 0.30)),
        ("Trailing (+15% act / 8% tr)", trailing_stop),
    ]


def _summarize_trades(records: list[dict], strategies: list[tuple[str, Callable]], round_trip_cost: float) -> pd.DataFrame:
    rows: list[dict] = []
    for strat_name, strat_fn in strategies:
        gross_pnls: list[float] = []
        net_pnls: list[float] = []
        gross_rets: list[float] = []
        net_rets: list[float] = []
        costs_dollars: list[float] = []

        for rec in records:
            entry = float(rec["entry_straddle"])
            bars = rec["bars"]
            exit_px, _ = strat_fn(entry, bars)
            cost_d = entry * MULTIPLIER
            g_pnl = (exit_px - entry) * MULTIPLIER
            n_pnl = g_pnl - round_trip_cost
            gross_pnls.append(g_pnl)
            net_pnls.append(n_pnl)
            gross_rets.append(g_pnl / cost_d)
            net_rets.append(n_pnl / cost_d)
            costs_dollars.append(cost_d)

        g_arr = np.array(gross_pnls, dtype=float)
        n_arr = np.array(net_pnls, dtype=float)
        gr_arr = np.array(gross_rets, dtype=float)
        nr_arr = np.array(net_rets, dtype=float)

        cum = np.concatenate([[0.0], np.cumsum(n_arr)])
        running_max = np.maximum.accumulate(cum)
        max_dd = float(np.max(running_max - cum)) if len(cum) else 0.0

        pos_sum = float(n_arr[n_arr > 0].sum())
        neg_sum = float(abs(n_arr[n_arr < 0].sum()))
        pf = pos_sum / neg_sum if neg_sum > 0 else (float("inf") if pos_sum > 0 else 0.0)

        rows.append(
            {
                "strategy": strat_name,
                "N": len(records),
                "gross_win_rate_pct": float((g_arr > 0).mean() * 100.0),
                "net_win_rate_pct": float((n_arr > 0).mean() * 100.0),
                "total_gross_pnl": float(g_arr.sum()),
                "total_net_pnl": float(n_arr.sum()),
                "avg_gross_ret_pct": float(gr_arr.mean() * 100.0),
                "avg_net_ret_pct": float(nr_arr.mean() * 100.0),
                "median_net_ret_pct": float(np.median(nr_arr) * 100.0),
                "avg_cost_per_pair": float(np.mean(costs_dollars)),
                "profit_factor": pf,
                "max_win_net": float(n_arr.max()),
                "max_loss_net": float(n_arr.min()),
                "max_drawdown_net": max_dd,
            }
        )
    return pd.DataFrame(rows)


def _build_real_records(
    qqq_5m: pd.DataFrame, opt_df: pd.DataFrame, valid_strikes: list[float]
) -> list[dict]:
    """Synchronize QQQ 5m underlying bars with real Call+Put MIDPOINT bars per trading day."""
    records: list[dict] = []
    opt_df = opt_df.copy()
    opt_df["hhmm"] = opt_df["datetime"].str.slice(11, 16)
    qqq_5m = qqq_5m.copy()
    qqq_5m["hhmm"] = qqq_5m["datetime"].str.slice(11, 16)

    for td, qgrp in qqq_5m.groupby("trade_date", sort=True):
        qgrp = qgrp.sort_values("datetime").reset_index(drop=True)
        s_open = float(qgrp.iloc[0]["open"])
        s_close = float(qgrp.iloc[-1]["close"])
        s_high = float(qgrp["high"].max())
        s_low = float(qgrp["low"].min())
        k = min(valid_strikes, key=lambda s: abs(s - s_open))

        sub = opt_df[(opt_df["trade_date"] == td) & (opt_df["strike"] == k)]
        calls = sub[sub["right"] == "C"][["datetime", "hhmm", "open", "close"]].rename(
            columns={"open": "c_open", "close": "c_close"}
        )
        puts = sub[sub["right"] == "P"][["datetime", "open", "close"]].rename(
            columns={"open": "p_open", "close": "p_close"}
        )
        synced = calls.merge(puts, on="datetime", how="inner").sort_values("datetime").reset_index(drop=True)
        if synced.empty:
            continue

        synced["straddle_open"] = synced["c_open"] + synced["p_open"]
        synced["straddle_close"] = synced["c_close"] + synced["p_close"]
        entry = float(synced.iloc[0]["straddle_open"])

        # Diagnostic MFE / MAE on synchronized 5-min closes (hindsight ceiling)
        rets = synced["straddle_close"] / entry - 1.0
        mfe_pct = float(rets.max() * 100.0)
        mae_pct = float(rets.min() * 100.0)

        # 09:35 entry sensitivity
        entry_0935 = float(synced.iloc[1]["straddle_open"]) if len(synced) > 1 else entry
        bars_0935 = synced.iloc[1:].reset_index(drop=True) if len(synced) > 1 else synced

        records.append(
            {
                "trade_date": td,
                "s_open": s_open,
                "s_close": s_close,
                "s_high": s_high,
                "s_low": s_low,
                "strike": float(k),
                "bar_count": int(len(synced)),
                "entry_straddle": entry,
                "close_straddle": float(synced.iloc[-1]["straddle_close"]),
                "entry_0935": entry_0935,
                "bars_0935": bars_0935,
                "mfe_pct": mfe_pct,
                "mae_pct": mae_pct,
                "implied_move_pct": float(entry / s_open * 100.0),
                "realized_oc_pct": float(abs(s_close - s_open) / s_open * 100.0),
                "signed_oc_pct": float((s_close - s_open) / s_open * 100.0),
                "intraday_range_pct": float((s_high - s_low) / s_open * 100.0),
                "bars": synced,
            }
        )
    return records


def _build_estimated_0dte_records(
    qqq_5m: pd.DataFrame,
    iv_map: dict[str, float],
    k_iv: float,
    iv_mult: float = 1.0,
) -> list[dict]:
    """Construct calibrated 0DTE 5-min straddle paths across all trading days."""
    records: list[dict] = []
    qqq_5m = qqq_5m.copy()
    qqq_5m["hhmm"] = qqq_5m["datetime"].str.slice(11, 16)
    sorted_iv_dates = sorted(iv_map.keys())

    for td, qgrp in qqq_5m.groupby("trade_date", sort=True):
        qgrp = qgrp.sort_values("datetime").reset_index(drop=True)
        s_open = float(qgrp.iloc[0]["open"])
        s_close = float(qgrp.iloc[-1]["close"])
        s_high = float(qgrp["high"].max())
        s_low = float(qgrp["low"].min())
        strike = float(round(s_open))

        if td in iv_map:
            base_iv = iv_map[td]
        else:
            prev = [d for d in sorted_iv_dates if d <= td]
            base_iv = iv_map[prev[-1]] if prev else float(np.mean(list(iv_map.values())))
        sigma = base_iv * k_iv * iv_mult

        t_open = 1.0 / 252.0
        entry_straddle = bs_straddle(s_open, strike, t_open, RISK_FREE_RATE, sigma)

        n_bars = len(qgrp)
        bar_rows: list[dict] = []
        for idx, row in enumerate(qgrp.itertuples(index=False)):
            rem_frac = max(0.0, (n_bars - 1 - idx) / float(n_bars))
            t_rem = rem_frac / 252.0
            val = bs_straddle(float(row.close), strike, t_rem, RISK_FREE_RATE, sigma)
            bar_rows.append(
                {
                    "datetime": row.datetime,
                    "hhmm": row.hhmm,
                    "straddle_close": val,
                }
            )
        bars_df = pd.DataFrame(bar_rows)
        rets = bars_df["straddle_close"] / entry_straddle - 1.0

        records.append(
            {
                "trade_date": td,
                "s_open": s_open,
                "s_close": s_close,
                "s_high": s_high,
                "s_low": s_low,
                "strike": strike,
                "base_iv": base_iv,
                "used_sigma": sigma,
                "entry_straddle": entry_straddle,
                "close_straddle": float(bars_df.iloc[-1]["straddle_close"]),
                "mfe_pct": float(rets.max() * 100.0),
                "mae_pct": float(rets.min() * 100.0),
                "implied_move_pct": float(entry_straddle / s_open * 100.0),
                "realized_oc_pct": float(abs(s_close - s_open) / s_open * 100.0),
                "signed_oc_pct": float((s_close - s_open) / s_open * 100.0),
                "intraday_range_pct": float((s_high - s_low) / s_open * 100.0),
                "bars": bars_df,
            }
        )
    return records


def _build_daily_table(records: list[dict], strategies: list[tuple[str, Callable]], round_trip_cost: float) -> pd.DataFrame:
    strat_dict = dict(strategies)
    rows: list[dict] = []
    for rec in records:
        entry = float(rec["entry_straddle"])
        bars = rec["bars"]
        hold_px, _ = strat_dict["Hold to Close (16:00 ET)"](entry, bars)
        tp25_px, tp25_t = strat_dict["TP +25% / SL -15%"](entry, bars)
        tp30_px, tp30_t = strat_dict["TP +30% / SL -20%"](entry, bars)

        hold_gross = (hold_px - entry) * MULTIPLIER
        hold_net = hold_gross - round_trip_cost
        tp25_net = (tp25_px - entry) * MULTIPLIER - round_trip_cost
        tp30_net = (tp30_px - entry) * MULTIPLIER - round_trip_cost

        rows.append(
            {
                "trade_date": rec["trade_date"],
                "s_open": round(rec["s_open"], 2),
                "s_close": round(rec["s_close"], 2),
                "strike": rec["strike"],
                "entry_straddle": round(entry, 3),
                "cost_dollars": round(entry * MULTIPLIER, 2),
                "close_straddle": round(hold_px, 3),
                "hold_gross_pnl": round(hold_gross, 2),
                "hold_net_pnl": round(hold_net, 2),
                "hold_net_ret_pct": round(hold_net / (entry * MULTIPLIER) * 100.0, 2),
                "tp25_sl15_net_pnl": round(tp25_net, 2),
                "tp25_sl15_exit_time": tp25_t,
                "tp30_sl20_net_pnl": round(tp30_net, 2),
                "tp30_sl20_exit_time": tp30_t,
                "mfe_pct": round(rec["mfe_pct"], 2),
                "mae_pct": round(rec["mae_pct"], 2),
                "implied_move_pct": round(rec["implied_move_pct"], 2),
                "realized_oc_pct": round(rec["realized_oc_pct"], 2),
                "signed_oc_pct": round(rec["signed_oc_pct"], 2),
                "intraday_range_pct": round(rec["intraday_range_pct"], 2),
            }
        )
    return pd.DataFrame(rows)


def _generate_chart(
    daily_real: pd.DataFrame,
    daily_0dte: pd.DataFrame,
    strat_real_5d: pd.DataFrame,
    strat_real_30d: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 1, figsize=(13, 13.5), dpi=160)
    dates = daily_real["trade_date"].tolist()
    x = np.arange(len(dates))
    short_labels = [d[5:] for d in dates]

    # Panel 1: 30-day cumulative net PnL curves
    ax1 = axes[0]
    cum_real_hold = daily_real["hold_net_pnl"].cumsum()
    cum_real_tp30 = daily_real["tp30_sl20_net_pnl"].cumsum()
    cum_0dte_hold = daily_0dte["hold_net_pnl"].cumsum()

    ax1.plot(x, cum_real_hold, marker="o", markersize=4, linewidth=2.0, label="实盘20261120 持有至收盘 (净PnL)")
    ax1.plot(x, cum_real_tp30, marker="s", markersize=3.5, linewidth=1.8, linestyle="--", label="实盘20261120 止盈+30%/止损-20% (净PnL)")
    ax1.plot(x, cum_0dte_hold, marker="^", markersize=4, linewidth=2.0, label="校准0DTE 持有至收盘 (净PnL)")
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1.1)
    if len(x) >= 5:
        ax1.axvspan(len(x) - 5 - 0.4, len(x) - 0.6, color="#ffd580", alpha=0.25, label="近5个交易日")
    ax1.set_title("QQQ 开盘平值双买（1手Call+1手Put）近30日累计净盈亏走势 ($)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("累计净盈亏 ($)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=45, fontsize=8)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9)

    # Panel 2: Daily Hold-to-Close Net PnL (Real 20261120) + QQQ |Close-Open| %
    ax2 = axes[1]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in daily_real["hold_net_pnl"]]
    ax2.bar(x, daily_real["hold_net_pnl"], color=colors, alpha=0.82, width=0.62, label="实盘20261120 日内净盈亏 ($)")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    if len(x) >= 5:
        ax2.axvspan(len(x) - 5 - 0.4, len(x) - 0.6, color="#ffd580", alpha=0.22)
    ax2.set_title("每日开盘双买持有至收盘净盈亏 vs QQQ 实际开收盘波幅 |Close-Open|%", fontsize=12, fontweight="bold")
    ax2.set_ylabel("单日净盈亏 ($)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=45, fontsize=8)
    ax2.grid(alpha=0.25, axis="y")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, daily_real["realized_oc_pct"], color="#1f77b4", marker="o", markersize=3.5, linewidth=1.6, label="QQQ |Close-Open|% (右轴)")
    ax2_r.set_ylabel("QQQ 实际波幅 (%)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    # Panel 3: Strategy comparison (Avg Net Return % & Win Rate %: 5D vs 30D)
    ax3 = axes[2]
    strat_names = strat_real_30d["strategy"].tolist()
    short_strat = [
        s.replace(" (16:00 ET)", "")
        .replace(" (10:00 ET)", "")
        .replace(" (10:30 ET)", "")
        .replace(" (11:30 ET)", "")
        .replace(" (14:00 ET)", "")
        for s in strat_names
    ]
    sx = np.arange(len(strat_names))
    w = 0.36
    ax3.bar(sx - w / 2, strat_real_5d["avg_net_ret_pct"], width=w, color="#ff7f0e", alpha=0.88, label="近5日 平均日净收益率 (%)")
    ax3.bar(sx + w / 2, strat_real_30d["avg_net_ret_pct"], width=w, color="#1f77b4", alpha=0.88, label="近30日 平均日净收益率 (%)")
    ax3.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax3.set_title("不同出场策略对比（实盘 20261120：近5日 vs 近30日平均净收益率 & 胜率）", fontsize=12, fontweight="bold")
    ax3.set_ylabel("平均单日净收益率 (%)")
    ax3.set_xticks(sx)
    ax3.set_xticklabels(short_strat, rotation=28, ha="right", fontsize=8.5)
    ax3.grid(alpha=0.25, axis="y")

    ax3_r = ax3.twinx()
    ax3_r.plot(sx, strat_real_5d["net_win_rate_pct"], color="#d62728", marker="^", linewidth=1.5, linestyle="--", label="近5日 胜率% (右轴)")
    ax3_r.plot(sx, strat_real_30d["net_win_rate_pct"], color="#2ca02c", marker="o", linewidth=1.5, linestyle="-.", label="近30日 胜率% (右轴)")
    ax3_r.set_ylabel("净胜率 (%)")
    ax3_r.set_ylim(0, 105)

    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5, ncol=2)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qqq_5m = pd.read_csv(DATA_DIR / "qqq_5m.csv")
    qqq_iv = pd.read_csv(DATA_DIR / "qqq_iv_daily.csv")
    opt_20 = pd.read_csv(DATA_DIR / "opt_20261120_5m_midpoint.csv")
    opt_19 = pd.read_csv(DATA_DIR / "opt_20261119_0dte_5m_midpoint.csv")
    opt_ba = pd.read_csv(DATA_DIR / "opt_bid_ask_samples.csv")
    meta = json.loads((DATA_DIR / "chains_meta.json").read_text(encoding="utf-8"))
    valid_strikes: list[float] = [float(s) for s in meta["strikes"]]

    spread_stats = _compute_spread_stats(opt_ba, opt_20, opt_19)
    rt_slip_20 = spread_stats.get("20261120", {}).get("round_trip_slippage_dollars", 10.0)
    rt_slip_19 = spread_stats.get("20261119", {}).get("round_trip_slippage_dollars", 12.0)
    rt_cost_20 = COMMISSION_PER_STRADDLE_RT + rt_slip_20
    rt_cost_19 = COMMISSION_PER_STRADDLE_RT + rt_slip_19

    print("=== Empirical Transaction Cost Calibration ===")
    for exp in ["20261120", "20261119"]:
        if exp in spread_stats:
            s = spread_stats[exp]
            print(
                f"  Expiry {exp}: bars={s['bars']}, median_leg_spread=${s['median_leg_spread']:.4f} "
                f"({s['median_pct']*100:.2f}%), mean_leg_spread=${s['mean_leg_spread']:.4f}, "
                f"RT_slippage=${s['round_trip_slippage_dollars']:.2f}, "
                f"total_RT_cost=${s['round_trip_slippage_dollars'] + COMMISSION_PER_STRADDLE_RT:.2f}"
            )

    strategies = _strategy_catalog()

    # Backtest A: Real TWS 20261120 option data
    real_records = _build_real_records(qqq_5m, opt_20, valid_strikes)
    real_5d = real_records[-5:]
    real_30d = real_records

    strat_real_5d = _summarize_trades(real_5d, strategies, rt_cost_20)
    strat_real_30d = _summarize_trades(real_30d, strategies, rt_cost_20)

    # 09:35 entry sensitivity check on Hold to Close & TP +30%/SL -20%
    records_0935 = [
        {**r, "entry_straddle": r["entry_0935"], "bars": r["bars_0935"]}
        for r in real_records
    ]
    sens_0935_strats = [s for s in strategies if s[0] in ("Hold to Close (16:00 ET)", "TP +30% / SL -20%")]
    sens_0935_5d = _summarize_trades(records_0935[-5:], sens_0935_strats, rt_cost_20)
    sens_0935_30d = _summarize_trades(records_0935, sens_0935_strats, rt_cost_20)

    print(f"\n=== Backtest A: Real TWS 20261120 (N_30d={len(real_30d)}, N_5d={len(real_5d)}, RT_cost=${rt_cost_20:.2f}) ===")
    print("\n--- Last 5 Trading Days (Real 20261120, 1-5 DTE) ---")
    print(strat_real_5d.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n--- Last 30 Trading Days (Real 20261120, 1-30 DTE) ---")
    print(strat_real_30d.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Backtest B: 2026-11-19 Real 0DTE verification & calibration
    real_1119_0dte = _build_real_records(
        qqq_5m[qqq_5m["trade_date"] == "2026-11-19"], opt_19, valid_strikes
    )
    iv_map = dict(zip(qqq_iv["trade_date"].astype(str), qqq_iv["open"].astype(float)))
    if not real_1119_0dte:
        raise RuntimeError("Missing 2026-11-19 real 0DTE record.")
    rec_19 = real_1119_0dte[0]
    iv_0dte_open = implied_vol_from_straddle(
        rec_19["entry_straddle"], rec_19["s_open"], rec_19["strike"], 1.0 / 252.0, RISK_FREE_RATE
    )
    qqq_iv_open_1119 = iv_map["2026-11-19"]
    k_iv = iv_0dte_open / qqq_iv_open_1119

    print("\n=== Backtest B: 2026-11-19 Real 0DTE vs Real 1DTE (20261120) ===")
    print(
        f"  2026-11-19 QQQ Open={rec_19['s_open']:.2f}, Close={rec_19['s_close']:.2f}, Strike={rec_19['strike']:g}\n"
        f"  Real 0DTE (20261119): Open=${rec_19['entry_straddle']:.3f} (${rec_19['entry_straddle']*100:.2f}), "
        f"Close=${rec_19['close_straddle']:.3f} (${rec_19['close_straddle']*100:.2f}), "
        f"GrossPnL=${(rec_19['close_straddle']-rec_19['entry_straddle'])*100:.2f}\n"
        f"  Calibration: BS_0DTE_IV_open={iv_0dte_open:.4f}, QQQ_daily_IV_open={qqq_iv_open_1119:.4f}, k_iv={k_iv:.4f}"
    )
    strat_1119_0dte = _summarize_trades(real_1119_0dte, strategies, rt_cost_19)
    strat_1119_1dte = _summarize_trades([real_records[-1]], strategies, rt_cost_20)
    comp_1119 = strat_1119_0dte[["strategy", "total_gross_pnl", "total_net_pnl", "avg_net_ret_pct"]].merge(
        strat_1119_1dte[["strategy", "total_gross_pnl", "total_net_pnl", "avg_net_ret_pct"]],
        on="strategy",
        suffixes=("_0dte", "_1dte"),
    )
    print(comp_1119.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Backtest C: Calibrated Estimated 0DTE (5D & 30D) + Conservative Sensitivity (k_iv * 1.05)
    est_0dte_records = _build_estimated_0dte_records(qqq_5m, iv_map, k_iv, iv_mult=1.0)
    est_0dte_cons = _build_estimated_0dte_records(qqq_5m, iv_map, k_iv, iv_mult=1.05)

    strat_0dte_5d = _summarize_trades(est_0dte_records[-5:], strategies, rt_cost_19)
    strat_0dte_30d = _summarize_trades(est_0dte_records, strategies, rt_cost_19)
    strat_0dte_cons_5d = _summarize_trades(est_0dte_cons[-5:], strategies, rt_cost_19)
    strat_0dte_cons_30d = _summarize_trades(est_0dte_cons, strategies, rt_cost_19)

    print(f"\n=== Backtest C: Calibrated Estimated 0DTE (k_iv={k_iv:.4f}, RT_cost=${rt_cost_19:.2f}) ===")
    print("\n--- Last 5 Trading Days (Estimated 0DTE) ---")
    print(strat_0dte_5d.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n--- Last 30 Trading Days (Estimated 0DTE) ---")
    print(strat_0dte_30d.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Save daily tables & summary JSON & charts
    daily_real_df = _build_daily_table(real_records, strategies, rt_cost_20)
    daily_0dte_df = _build_daily_table(est_0dte_records, strategies, rt_cost_19)
    daily_real_df.to_csv(OUT_DIR / "straddle_daily_real_20261120.csv", index=False)
    daily_0dte_df.to_csv(OUT_DIR / "straddle_daily_est_0dte.csv", index=False)

    print("\n=== Last 5 Trading Days Detail (Real 20261120) ===")
    print(daily_real_df.tail(5).to_string(index=False))

    print("\n=== Last 5 Trading Days Detail (Estimated 0DTE) ===")
    print(daily_0dte_df.tail(5).to_string(index=False))

    # Mechanism stats: Implied Move vs Realized Move
    mech_stats = {
        "real_20261120_5d": {
            "avg_implied_move_pct": float(daily_real_df.tail(5)["implied_move_pct"].mean()),
            "avg_realized_oc_pct": float(daily_real_df.tail(5)["realized_oc_pct"].mean()),
            "avg_intraday_range_pct": float(daily_real_df.tail(5)["intraday_range_pct"].mean()),
            "avg_mfe_pct": float(daily_real_df.tail(5)["mfe_pct"].mean()),
            "avg_mae_pct": float(daily_real_df.tail(5)["mae_pct"].mean()),
        },
        "real_20261120_30d": {
            "avg_implied_move_pct": float(daily_real_df["implied_move_pct"].mean()),
            "avg_realized_oc_pct": float(daily_real_df["realized_oc_pct"].mean()),
            "avg_intraday_range_pct": float(daily_real_df["intraday_range_pct"].mean()),
            "avg_mfe_pct": float(daily_real_df["mfe_pct"].mean()),
            "avg_mae_pct": float(daily_real_df["mae_pct"].mean()),
        },
        "est_0dte_5d": {
            "avg_implied_move_pct": float(daily_0dte_df.tail(5)["implied_move_pct"].mean()),
            "avg_realized_oc_pct": float(daily_0dte_df.tail(5)["realized_oc_pct"].mean()),
            "avg_mfe_pct": float(daily_0dte_df.tail(5)["mfe_pct"].mean()),
            "avg_mae_pct": float(daily_0dte_df.tail(5)["mae_pct"].mean()),
        },
        "est_0dte_30d": {
            "avg_implied_move_pct": float(daily_0dte_df["implied_move_pct"].mean()),
            "avg_realized_oc_pct": float(daily_0dte_df["realized_oc_pct"].mean()),
            "avg_mfe_pct": float(daily_0dte_df["mfe_pct"].mean()),
            "avg_mae_pct": float(daily_0dte_df["mae_pct"].mean()),
        },
    }

    summary = {
        "date_range": {
            "30d_start": real_records[0]["trade_date"],
            "30d_end": real_records[-1]["trade_date"],
            "5d_start": real_records[-5]["trade_date"],
            "5d_end": real_records[-1]["trade_date"],
            "n_days_30d": len(real_records),
            "n_days_5d": len(real_5d),
        },
        "transaction_costs": {
            "commission_per_straddle_rt": COMMISSION_PER_STRADDLE_RT,
            "spread_stats": spread_stats,
            "rt_cost_20261120": rt_cost_20,
            "rt_cost_0dte": rt_cost_19,
        },
        "calibration_20261119": {
            "s_open": rec_19["s_open"],
            "s_close": rec_19["s_close"],
            "strike": rec_19["strike"],
            "real_0dte_open": rec_19["entry_straddle"],
            "real_0dte_close": rec_19["close_straddle"],
            "iv_0dte_open": iv_0dte_open,
            "qqq_daily_iv_open": qqq_iv_open_1119,
            "k_iv": k_iv,
        },
        "mechanism_stats": mech_stats,
        "strategies_real_20261120_5d": strat_real_5d.to_dict(orient="records"),
        "strategies_real_20261120_30d": strat_real_30d.to_dict(orient="records"),
        "entry_0935_sensitivity_5d": sens_0935_5d.to_dict(orient="records"),
        "entry_0935_sensitivity_30d": sens_0935_30d.to_dict(orient="records"),
        "strategies_est_0dte_5d": strat_0dte_5d.to_dict(orient="records"),
        "strategies_est_0dte_30d": strat_0dte_30d.to_dict(orient="records"),
        "strategies_est_0dte_conservative_5d": strat_0dte_cons_5d.to_dict(orient="records"),
        "strategies_est_0dte_conservative_30d": strat_0dte_cons_30d.to_dict(orient="records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    chart_path = OUT_DIR / "qqq_straddle_analysis.png"
    _generate_chart(daily_real_df, daily_0dte_df, strat_real_5d, strat_real_30d, chart_path)
    print(f"\nSaved outputs -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

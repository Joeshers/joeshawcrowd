"""Compare Open vs Close ATM long straddle entry timing on non-0DTE QQQ options."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_straddle import (
    COMMISSION_PER_STRADDLE_RT,
    MULTIPLIER,
    RISK_FREE_RATE,
    implied_vol_from_straddle,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "output"
ET = ZoneInfo("US/Eastern")


def _time_bucket(hhmm: str) -> str:
    if hhmm == "09:30":
        return "Open 09:30"
    if hhmm == "09:35":
        return "Open+5m 09:35"
    if hhmm in ("15:50", "15:55"):
        return "Close 15:50-15:55"
    return "Midday 10:00-15:45"


def _compute_microstructure(
    ba_df: pd.DataFrame, opt_20: pd.DataFrame, opt_18: pd.DataFrame
) -> dict[str, dict]:
    """Compute empirical bid-ask spreads by time-of-day bucket for 20261120 and 20261218."""
    ba = ba_df.copy()
    ba["expiry"] = ba["expiry"].astype(str)
    ba["hhmm"] = ba["datetime"].str.slice(11, 16)
    ba["bucket"] = ba["hhmm"].map(_time_bucket)
    ba["spread"] = (ba["close"] - ba["open"]).clip(lower=0.0)
    ba["mid_approx"] = 0.5 * (ba["open"] + ba["close"])

    mid_all = pd.concat(
        [
            opt_20.assign(expiry=opt_20["expiry"].astype(str)),
            opt_18.assign(expiry=opt_18["expiry"].astype(str)),
        ],
        ignore_index=True,
    )
    merged = ba.merge(
        mid_all[["datetime", "expiry", "strike", "right", "close"]].rename(columns={"close": "midpoint"}),
        on=["datetime", "expiry", "strike", "right"],
        how="left",
    )
    merged["ref_mid"] = merged["midpoint"].fillna(merged["mid_approx"])
    merged["spread_pct"] = np.where(merged["ref_mid"] > 0.05, merged["spread"] / merged["ref_mid"], np.nan)

    buckets = ["Open 09:30", "Open+5m 09:35", "Midday 10:00-15:45", "Close 15:50-15:55"]
    result: dict[str, dict] = {}
    for exp in ("20261120", "20261218"):
        sub = merged[merged["expiry"] == exp]
        exp_stats: dict[str, dict] = {"buckets": {}, "overall": {}}
        if sub.empty:
            result[exp] = exp_stats
            continue
        exp_stats["overall"] = {
            "bars": int(len(sub)),
            "median_leg_spread": float(sub["spread"].median()),
            "mean_leg_spread": float(sub["spread"].mean()),
            "median_pct": float(sub["spread_pct"].median() * 100.0),
        }
        for b in buckets:
            sb = sub[sub["bucket"] == b]
            if sb.empty:
                continue
            med_c = sb[sb["right"] == "C"]["spread"].median()
            med_p = sb[sb["right"] == "P"]["spread"].median()
            med_leg = float(sb["spread"].median())
            # 2 legs * half-spread = 0.5*(C+P) per share -> * 100
            if pd.notna(med_c) and pd.notna(med_p):
                one_way_slip = float(0.5 * (med_c + med_p) * MULTIPLIER)
            else:
                one_way_slip = float(med_leg * MULTIPLIER)
            exp_stats["buckets"][b] = {
                "bars": int(len(sb)),
                "median_leg_spread": med_leg,
                "mean_leg_spread": float(sb["spread"].mean()),
                "median_c_spread": float(med_c) if pd.notna(med_c) else med_leg,
                "median_p_spread": float(med_p) if pd.notna(med_p) else med_leg,
                "median_pct": float(sb["spread_pct"].median() * 100.0),
                "one_way_straddle_slip_dollars": one_way_slip,
            }
        result[exp] = exp_stats
    return result


def _one_way_slip(micro_exp: dict, bucket_name: str, fallback: float = 7.0) -> float:
    b = micro_exp.get("buckets", {}).get(bucket_name)
    if b and "one_way_straddle_slip_dollars" in b:
        return float(b["one_way_straddle_slip_dollars"])
    return fallback


def _build_price_lookup(opt_df: pd.DataFrame) -> dict[tuple[str, float, str], dict[str, float]]:
    """Index synchronized Call+Put prices by (trade_date, strike, hhmm)."""
    df = opt_df.copy()
    df["hhmm"] = df["datetime"].str.slice(11, 16)
    calls = df[df["right"] == "C"][["trade_date", "strike", "hhmm", "open", "close"]].rename(
        columns={"open": "c_open", "close": "c_close"}
    )
    puts = df[df["right"] == "P"][["trade_date", "strike", "hhmm", "open", "close"]].rename(
        columns={"open": "p_open", "close": "p_close"}
    )
    merged = calls.merge(puts, on=["trade_date", "strike", "hhmm"], how="inner")
    merged["straddle_open"] = merged["c_open"] + merged["p_open"]
    merged["straddle_close"] = merged["c_close"] + merged["p_close"]

    lookup: dict[tuple[str, float, str], dict[str, float]] = {}
    for row in merged.itertuples(index=False):
        lookup[(str(row.trade_date), float(row.strike), str(row.hhmm))] = {
            "open": float(row.straddle_open),
            "close": float(row.straddle_close),
        }
    return lookup


def _calendar_t_years(dt_str: str, expiry: str, at_bar_end: bool) -> float:
    dt = datetime.fromisoformat(dt_str).astimezone(ET)
    if at_bar_end:
        dt = dt + pd.Timedelta(minutes=5)
    exp_dt = datetime(int(expiry[:4]), int(expiry[4:6]), int(expiry[6:8]), 16, 0, tzinfo=ET)
    secs = max((exp_dt - dt).total_seconds(), 3600.0)
    return secs / (365.0 * 86400.0)


def _evaluate_expiry(
    expiry: str,
    qqq_5m: pd.DataFrame,
    opt_df: pd.DataFrame,
    strikes_map: dict[str, dict[str, float]],
    micro_exp: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-day entry strategy trades and open/close IV diagnostics for one expiry."""
    lookup = _build_price_lookup(opt_df)
    qqq_sorted = qqq_5m.sort_values("datetime")
    days = sorted(qqq_sorted["trade_date"].unique().tolist())

    day_spots: dict[str, dict[str, object]] = {}
    for td, grp in qqq_sorted.groupby("trade_date", sort=True):
        grp = grp.sort_values("datetime")
        day_spots[str(td)] = {
            "s_open": float(grp.iloc[0]["open"]),
            "s_close": float(grp.iloc[-1]["close"]),
            "dt_open": str(grp.iloc[0]["datetime"]),
            "dt_close": str(grp.iloc[-1]["datetime"]),
        }

    slip_open = _one_way_slip(micro_exp, "Open 09:30")
    slip_open5 = _one_way_slip(micro_exp, "Open+5m 09:35")
    slip_close = _one_way_slip(micro_exp, "Close 15:50-15:55")

    cost_open_close = COMMISSION_PER_STRADDLE_RT + slip_open + slip_close
    cost_open5_close = COMMISSION_PER_STRADDLE_RT + slip_open5 + slip_close
    cost_close_open = COMMISSION_PER_STRADDLE_RT + slip_close + slip_open
    cost_close_open5 = COMMISSION_PER_STRADDLE_RT + slip_close + slip_open5
    cost_open_open = COMMISSION_PER_STRADDLE_RT + slip_open + slip_open
    cost_open5_open5 = COMMISSION_PER_STRADDLE_RT + slip_open5 + slip_open5
    cost_close_close = COMMISSION_PER_STRADDLE_RT + slip_close + slip_close

    def _px(td: str, k: float, hhmm: str, field: str) -> float | None:
        rec = lookup.get((td, float(k), hhmm))
        return None if rec is None else float(rec[field])

    daily_rows: list[dict] = []
    iv_rows: list[dict] = []

    for i, td in enumerate(days):
        k_open = float(strikes_map[td]["k_open"])
        k_close = float(strikes_map[td]["k_close"])
        s_open = float(day_spots[td]["s_open"])
        s_close = float(day_spots[td]["s_close"])
        dt_open = str(day_spots[td]["dt_open"])
        dt_close = str(day_spots[td]["dt_close"])
        dow = pd.Timestamp(td).dayofweek
        is_friday = dow == 4

        p_o0 = _px(td, k_open, "09:30", "open")
        p_o5 = _px(td, k_open, "09:35", "open")
        p_oc = _px(td, k_open, "15:55", "close")

        p_cc_entry = _px(td, k_close, "15:55", "close")
        p_cc_1550 = _px(td, k_close, "15:50", "close")

        # IV diagnostics at open & close
        iv_open = np.nan
        iv_close = np.nan
        if p_o0 is not None:
            t_o = _calendar_t_years(dt_open, expiry, at_bar_end=False)
            try:
                iv_open = implied_vol_from_straddle(p_o0, s_open, k_open, t_o, RISK_FREE_RATE)
            except Exception:
                pass
        if p_cc_entry is not None:
            t_c = _calendar_t_years(dt_close, expiry, at_bar_end=True)
            try:
                iv_close = implied_vol_from_straddle(p_cc_entry, s_close, k_close, t_c, RISK_FREE_RATE)
            except Exception:
                pass

        row: dict[str, object] = {
            "trade_date": td,
            "dow": pd.Timestamp(td).day_name()[:3],
            "is_friday": is_friday,
            "next_date": days[i + 1] if i + 1 < len(days) else None,
            "s_open": s_open,
            "s_close": s_close,
            "k_open": k_open,
            "k_close": k_close,
            "intraday_abs_pct": abs(s_close - s_open) / s_open * 100.0,
            "iv_open": iv_open,
            "iv_close": iv_close,
        }

        # Intraday strategies (available all 30 days)
        if p_o0 is not None and p_oc is not None:
            row["A1_entry"] = p_o0 * MULTIPLIER
            row["A1_gross"] = (p_oc - p_o0) * MULTIPLIER
            row["A1_net"] = row["A1_gross"] - cost_open_close
            row["A1_cost_rt"] = cost_open_close
        if p_o5 is not None and p_oc is not None:
            row["A1b_entry"] = p_o5 * MULTIPLIER
            row["A1b_gross"] = (p_oc - p_o5) * MULTIPLIER
            row["A1b_net"] = row["A1b_gross"] - cost_open5_close
            row["A1b_cost_rt"] = cost_open5_close

        # Overnight & 24h strategies (available 29 pairs D -> D+1)
        if i + 1 < len(days):
            nd = days[i + 1]
            s_next_open = float(day_spots[nd]["s_open"])
            s_next_close = float(day_spots[nd]["s_close"])
            row["overnight_abs_pct"] = abs(s_next_open - s_close) / s_close * 100.0
            row["o2o_abs_pct"] = abs(s_next_open - s_open) / s_open * 100.0
            row["c2c_abs_pct"] = abs(s_next_close - s_close) / s_close * 100.0

            p_ko_next_o0 = _px(nd, k_open, "09:30", "open")
            p_ko_next_o5 = _px(nd, k_open, "09:35", "open")
            p_kc_next_o0 = _px(nd, k_close, "09:30", "open")
            p_kc_next_o5 = _px(nd, k_close, "09:35", "open")
            p_kc_next_c = _px(nd, k_close, "15:55", "close")

            if p_cc_entry is not None and p_kc_next_o0 is not None:
                row["B1_entry"] = p_cc_entry * MULTIPLIER
                row["B1_gross"] = (p_kc_next_o0 - p_cc_entry) * MULTIPLIER
                row["B1_net"] = row["B1_gross"] - cost_close_open
                row["B1_cost_rt"] = cost_close_open
            if p_cc_entry is not None and p_kc_next_o5 is not None:
                row["B1b_entry"] = p_cc_entry * MULTIPLIER
                row["B1b_gross"] = (p_kc_next_o5 - p_cc_entry) * MULTIPLIER
                row["B1b_net"] = row["B1b_gross"] - cost_close_open5
                row["B1b_cost_rt"] = cost_close_open5
            if p_o0 is not None and p_ko_next_o0 is not None:
                row["A2_entry"] = p_o0 * MULTIPLIER
                row["A2_gross"] = (p_ko_next_o0 - p_o0) * MULTIPLIER
                row["A2_net"] = row["A2_gross"] - cost_open_open
                row["A2_cost_rt"] = cost_open_open
            if p_o5 is not None and p_ko_next_o5 is not None:
                row["A2b_entry"] = p_o5 * MULTIPLIER
                row["A2b_gross"] = (p_ko_next_o5 - p_o5) * MULTIPLIER
                row["A2b_net"] = row["A2b_gross"] - cost_open5_open5
                row["A2b_cost_rt"] = cost_open5_open5
            if p_cc_entry is not None and p_kc_next_c is not None:
                row["B2_entry"] = p_cc_entry * MULTIPLIER
                row["B2_gross"] = (p_kc_next_c - p_cc_entry) * MULTIPLIER
                row["B2_net"] = row["B2_gross"] - cost_close_close
                row["B2_cost_rt"] = cost_close_close
            if p_cc_1550 is not None and p_kc_next_c is not None:
                row["B2b_entry"] = p_cc_1550 * MULTIPLIER
                row["B2b_gross"] = (p_kc_next_c - p_cc_1550) * MULTIPLIER
                row["B2b_net"] = row["B2b_gross"] - cost_close_close
                row["B2b_cost_rt"] = cost_close_close

        daily_rows.append(row)

    df_daily = pd.DataFrame(daily_rows)

    # Compute IV change comparisons
    df_daily["iv_intraday_chg"] = df_daily["iv_close"] - df_daily["iv_open"]
    df_daily["iv_next_open"] = df_daily["iv_open"].shift(-1)
    df_daily["iv_overnight_chg"] = df_daily["iv_next_open"] - df_daily["iv_close"]

    iv_rows.append(
        {
            "expiry": expiry,
            "n_days": int(df_daily["iv_open"].notna().sum()),
            "mean_iv_open_pct": float(df_daily["iv_open"].mean() * 100.0),
            "mean_iv_close_pct": float(df_daily["iv_close"].mean() * 100.0),
            "median_iv_open_pct": float(df_daily["iv_open"].median() * 100.0),
            "median_iv_close_pct": float(df_daily["iv_close"].median() * 100.0),
            "mean_intraday_iv_chg_pts": float(df_daily["iv_intraday_chg"].mean() * 100.0),
            "mean_overnight_iv_chg_pts": float(df_daily["iv_overnight_chg"].mean() * 100.0),
            "mean_overnight_iv_chg_weekday_pts": float(
                df_daily[~df_daily["is_friday"]]["iv_overnight_chg"].mean() * 100.0
            ),
            "mean_overnight_iv_chg_friday_pts": float(
                df_daily[df_daily["is_friday"]]["iv_overnight_chg"].mean() * 100.0
            ),
        }
    )
    return df_daily, pd.DataFrame(iv_rows)


def _calc_metrics(sub: pd.DataFrame, prefix: str, label: str) -> dict:
    cols = [f"{prefix}_entry", f"{prefix}_gross", f"{prefix}_net"]
    valid = sub.dropna(subset=cols)
    if valid.empty:
        return {"strategy": label, "N": 0}
    entry = valid[f"{prefix}_entry"].to_numpy(dtype=float)
    gross = valid[f"{prefix}_gross"].to_numpy(dtype=float)
    net = valid[f"{prefix}_net"].to_numpy(dtype=float)
    net_ret = net / entry * 100.0

    cum = np.concatenate([[0.0], np.cumsum(net)])
    max_dd = float(np.max(np.maximum.accumulate(cum) - cum))
    pos_sum = float(net[net > 0].sum())
    neg_sum = float(abs(net[net < 0].sum()))
    pf = pos_sum / neg_sum if neg_sum > 0 else (float("inf") if pos_sum > 0 else 0.0)

    if len(net) > 2:
        sorted_net = np.sort(net)
        excl_top2 = float(sorted_net[:-2].sum())
    else:
        excl_top2 = 0.0

    return {
        "strategy": label,
        "N": int(len(valid)),
        "gross_win_rate_pct": float((gross > 0).mean() * 100.0),
        "net_win_rate_pct": float((net > 0).mean() * 100.0),
        "total_gross_pnl": float(gross.sum()),
        "total_net_pnl": float(net.sum()),
        "avg_net_ret_pct": float(net_ret.mean()),
        "median_net_ret_pct": float(np.median(net_ret)),
        "avg_entry_cost": float(entry.mean()),
        "avg_rt_friction": float(valid[f"{prefix}_cost_rt"].mean()),
        "profit_factor": float(pf),
        "max_win_net": float(net.max()),
        "max_loss_net": float(net.min()),
        "max_drawdown_net": max_dd,
        "net_pnl_excl_top2": excl_top2,
    }


def _build_strategy_tables(df_daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pairs_29 = df_daily[df_daily["next_date"].notna()].copy()
    last5_pairs = pairs_29.tail(5)
    last5_intraday = df_daily.tail(5)
    next29_intraday = df_daily.iloc[1:].copy()  # 10/12..11/19

    specs = [
        ("A1", "A1: 开盘买->当日收盘 (09:30->16:00)"),
        ("A1b", "A1b: 开盘+5分->当日收盘 (09:35->16:00)"),
        ("B1", "B1: 尾盘买->次日开盘 (15:55->Next 09:30)"),
        ("B1b", "B1b: 尾盘买->次日09:35 (15:55->Next 09:35)"),
        ("A2", "A2: 开盘买->次日开盘 (24h: 09:30->Next 09:30)"),
        ("A2b", "A2b: 开盘+5分->次日09:35 (24h: 09:35->Next 09:35)"),
        ("B2", "B2: 尾盘买->次日收盘 (24h: 15:55->Next 16:00)"),
        ("B2b", "B2b: 尾盘15:50买->次日收盘 (15:55ET->Next 16:00)"),
    ]

    rows_full: list[dict] = []
    for prefix, label in specs:
        src = df_daily if prefix in ("A1", "A1b") else pairs_29
        rows_full.append(_calc_metrics(src, prefix, label))
    # Aligned 29-day intraday checks (without 11/19, and 10/12..11/19)
    rows_full.append(_calc_metrics(pairs_29, "A1", "A1_aligned29_first29 (10/09..11/18)"))
    rows_full.append(_calc_metrics(next29_intraday, "A1", "A1_aligned29_next29 (10/12..11/19)"))

    rows_5d: list[dict] = []
    for prefix, label in specs:
        src = last5_intraday if prefix in ("A1", "A1b") else last5_pairs
        rows_5d.append(_calc_metrics(src, prefix, label))
    rows_5d.append(_calc_metrics(last5_pairs, "A1", "A1_aligned5_pairs (11/12..11/18)"))

    # Weekend split on B1 and B2
    wkday = pairs_29[~pairs_29["is_friday"]]
    fri = pairs_29[pairs_29["is_friday"]]
    rows_weekend = [
        _calc_metrics(wkday, "B1", "B1 周中尾盘->次日开盘 (Mon-Thu, 1晚)"),
        _calc_metrics(fri, "B1", "B1 周五尾盘->周一开盘 (Fri, 过周末2.5天)"),
        _calc_metrics(wkday, "B2", "B2 周中尾盘->次日收盘 (Mon-Thu, 24h)"),
        _calc_metrics(fri, "B2", "B2 周五尾盘->周一收盘 (Fri, 过周末)"),
    ]

    return {
        "full": pd.DataFrame(rows_full),
        "last5": pd.DataFrame(rows_5d),
        "weekend": pd.DataFrame(rows_weekend),
    }


def _generate_chart(
    df_18: pd.DataFrame,
    df_20: pd.DataFrame,
    tbl_18: dict[str, pd.DataFrame],
    tbl_20: dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 14.0), dpi=160)

    def _plot_cum(ax, df: pd.DataFrame, title: str) -> None:
        d_pairs = df[df["next_date"].notna()].reset_index(drop=True)
        labels = [f"{r.trade_date[5:]}->{str(r.next_date)[5:]}" for r in d_pairs.itertuples(index=False)]
        x = np.arange(len(d_pairs))
        ax.plot(x, d_pairs["A1_net"].cumsum(), marker="o", ms=3.5, lw=1.8, label="A1: 开盘->当日收盘 (对齐前29日)")
        ax.plot(x, d_pairs["B1_net"].cumsum(), marker="s", ms=3.5, lw=1.8, label="B1: 尾盘->次日开盘 (纯隔夜)")
        ax.plot(x, d_pairs["A2_net"].cumsum(), marker="^", ms=4.0, lw=2.1, linestyle="--", label="A2: 开盘->次日开盘 (24h)")
        ax.plot(x, d_pairs["B2_net"].cumsum(), marker="D", ms=4.0, lw=2.3, label="B2: 尾盘->次日收盘 (24h)")
        ax.axhline(0.0, color="gray", linestyle=":", lw=1.1)
        if len(x) >= 5:
            ax.axvspan(len(x) - 5 - 0.4, len(x) - 0.6, color="#ffd580", alpha=0.25, label="近5组隔夜/24h样本")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("累计净盈亏 ($)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5, ncol=2)

    _plot_cum(axes[0], df_18, "次月稳态合约 (20261218, 29~70 DTE)：开盘双买 vs 尾盘双买累计净盈亏 ($)")
    _plot_cum(axes[1], df_20, "近月合约 (20261120, 1~30 DTE)：开盘双买 vs 尾盘双买累计净盈亏 ($)")

    # Panel 3: Bar comparison across 20261218 vs 20261120 (Avg Net Ret % + Net Win Rate %)
    ax3 = axes[2]
    core_keys = [
        ("A1: 开盘买->当日收盘 (09:30->16:00)", "A1 开盘->收盘"),
        ("B1: 尾盘买->次日开盘 (15:55->Next 09:30)", "B1 尾盘->次日开"),
        ("A2: 开盘买->次日开盘 (24h: 09:30->Next 09:30)", "A2 开盘->次日开(24h)"),
        ("B2: 尾盘买->次日收盘 (24h: 15:55->Next 16:00)", "B2 尾盘->次日收(24h)"),
    ]
    f18 = tbl_18["full"].set_index("strategy")
    f20 = tbl_20["full"].set_index("strategy")
    w18 = tbl_18["weekend"].set_index("strategy")
    w20 = tbl_20["weekend"].set_index("strategy")

    bar_labels = [short for _, short in core_keys] + ["B1 周中(1晚)", "B1 周五(过周末)"]
    rets_18 = [float(f18.loc[k, "avg_net_ret_pct"]) for k, _ in core_keys] + [
        float(w18.loc["B1 周中尾盘->次日开盘 (Mon-Thu, 1晚)", "avg_net_ret_pct"]),
        float(w18.loc["B1 周五尾盘->周一开盘 (Fri, 过周末2.5天)", "avg_net_ret_pct"]),
    ]
    rets_20 = [float(f20.loc[k, "avg_net_ret_pct"]) for k, _ in core_keys] + [
        float(w20.loc["B1 周中尾盘->次日开盘 (Mon-Thu, 1晚)", "avg_net_ret_pct"]),
        float(w20.loc["B1 周五尾盘->周一开盘 (Fri, 过周末2.5天)", "avg_net_ret_pct"]),
    ]
    wr_18 = [float(f18.loc[k, "net_win_rate_pct"]) for k, _ in core_keys] + [
        float(w18.loc["B1 周中尾盘->次日开盘 (Mon-Thu, 1晚)", "net_win_rate_pct"]),
        float(w18.loc["B1 周五尾盘->周一开盘 (Fri, 过周末2.5天)", "net_win_rate_pct"]),
    ]
    wr_20 = [float(f20.loc[k, "net_win_rate_pct"]) for k, _ in core_keys] + [
        float(w20.loc["B1 周中尾盘->次日开盘 (Mon-Thu, 1晚)", "net_win_rate_pct"]),
        float(w20.loc["B1 周五尾盘->周一开盘 (Fri, 过周末2.5天)", "net_win_rate_pct"]),
    ]

    sx = np.arange(len(bar_labels))
    w = 0.35
    ax3.bar(sx - w / 2, rets_18, width=w, color="#1f77b4", alpha=0.88, label="20261218 次月 平均净收益率 (%)")
    ax3.bar(sx + w / 2, rets_20, width=w, color="#ff7f0e", alpha=0.88, label="20261120 近月 平均净收益率 (%)")
    ax3.axhline(0.0, color="gray", linestyle=":", lw=1.0)
    ax3.set_title("入场方式核心对比：平均单笔净收益率 (%) 与 净胜率 (%)（近30日实盘）", fontsize=12, fontweight="bold")
    ax3.set_ylabel("平均单笔净收益率 (%)")
    ax3.set_xticks(sx)
    ax3.set_xticklabels(bar_labels, fontsize=9)
    ax3.grid(alpha=0.25, axis="y")

    ax3_r = ax3.twinx()
    ax3_r.plot(sx, wr_18, color="#2ca02c", marker="o", lw=1.6, linestyle="--", label="20261218 净胜率% (右轴)")
    ax3_r.plot(sx, wr_20, color="#d62728", marker="^", lw=1.6, linestyle="-.", label="20261120 净胜率% (右轴)")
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
    opt_20 = pd.read_csv(DATA_DIR / "opt_20261120_entry_5m.csv")
    opt_18 = pd.read_csv(DATA_DIR / "opt_20261218_entry_5m.csv")
    ba_df = pd.read_csv(DATA_DIR / "opt_bid_ask_entry_samples.csv")
    strikes_map = json.loads((DATA_DIR / "entry_strikes_map.json").read_text(encoding="utf-8"))

    micro = _compute_microstructure(ba_df, opt_20, opt_18)
    print("=== Microstructure: Time-of-Day Median Spreads ===")
    for exp in ("20261120", "20261218"):
        print(f"\nExpiry {exp} (overall: {micro[exp].get('overall', {})}):")
        for b_name, b_vals in micro[exp].get("buckets", {}).items():
            print(
                f"  {b_name:20s} | bars={b_vals['bars']:3d} | med_spread=${b_vals['median_leg_spread']:.4f} "
                f"({b_vals['median_pct']:.2f}%) | C=${b_vals['median_c_spread']:.4f}, P=${b_vals['median_p_spread']:.4f} "
                f"| 1-way_slip=${b_vals['one_way_straddle_slip_dollars']:.2f}"
            )

    df_20, iv_20 = _evaluate_expiry("20261120", qqq_5m, opt_20, strikes_map["20261120"], micro["20261120"])
    df_18, iv_18 = _evaluate_expiry("20261218", qqq_5m, opt_18, strikes_map["20261218"], micro["20261218"])

    iv_summary = pd.concat([iv_20, iv_18], ignore_index=True)
    print("\n=== Open vs Close Implied Volatility (IV) Check ===")
    print(iv_summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    tbl_20 = _build_strategy_tables(df_20)
    tbl_18 = _build_strategy_tables(df_18)

    for exp_label, tbl in (("20261218 Next-Month Steady (29-70 DTE)", tbl_18), ("20261120 Near-Term (1-30 DTE)", tbl_20)):
        print(f"\n================ {exp_label} ================")
        print("\n--- Full 29/30 Trading Days ---")
        print(tbl["full"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("\n--- Last 5 Days / Pairs ---")
        print(tbl["last5"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("\n--- Weekend Split on Close Entry (B1 & B2) ---")
        print(tbl["weekend"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    df_20.to_csv(OUT_DIR / "entry_daily_20261120.csv", index=False)
    df_18.to_csv(OUT_DIR / "entry_daily_20261218.csv", index=False)

    summary = {
        "microstructure": micro,
        "iv_summary": iv_summary.to_dict(orient="records"),
        "20261218": {k: v.to_dict(orient="records") for k, v in tbl_18.items()},
        "20261120": {k: v.to_dict(orient="records") for k, v in tbl_20.items()},
    }
    (OUT_DIR / "entry_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    chart_path = OUT_DIR / "entry_open_vs_close.png"
    _generate_chart(df_18, df_20, tbl_18, tbl_20, chart_path)
    print(f"\nSaved entry comparison outputs -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

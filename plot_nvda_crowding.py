"""Plot NVDA stock price alongside trade crowding metrics (2-week & 60-day views).

Inputs:
  - data/nvda_crowding/nvda_2week_daily_evolution.csv
  - data/nvda_crowding/rolling_crowding_timeseries.csv
  - data/nvda_crowding/multi_asset_30m_returns.csv (fallback if yfinance offline)

Outputs:
  - output/nvda_plot_payload.json
  - output/nvda_price_vs_crowding.png
  - Optionally copies PNG to $ARTIFACT_OUT_DIR if set in environment.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "nvda_crowding"
OUT_DIR = BASE_DIR / "output"
PAYLOAD_PATH = OUT_DIR / "nvda_plot_payload.json"
PNG_PATH = OUT_DIR / "nvda_price_vs_crowding.png"
_ART_DIR = os.environ.get("ARTIFACT_OUT_DIR")
ARTIFACT_PNG_PATH = (Path(_ART_DIR) / "nvda_price_vs_crowding.png") if _ART_DIR else None

LEVELS = {
    "call_wall": 150.0,
    "gamma_pin": 140.0,
    "max_pain": 130.0,
    "zero_gamma_flip": 124.06,
    "low_52w": 118.25,
}


def _phase_for_date(d: str) -> str:
    if d <= "2026-12-09":
        return "P1"
    if d <= "2026-12-16":
        return "P2"
    return "P3"


def _load_nvda_60d_closes(eod_dates: list[str], anchor_close_1204: float) -> pd.Series:
    try:
        df = yf.Ticker("NVDA").history(period="3mo", auto_adjust=True)
        if df is not None and not df.empty:
            df.index = pd.Index([pd.Timestamp(d).strftime("%Y-%m-%d") for d in df.index], name="date")
            s = df["Close"].astype(float)
            s = s[~s.index.duplicated(keep="last")]
            aligned = s.reindex(eod_dates)
            if aligned.notna().sum() == len(eod_dates):
                return aligned
    except Exception as exc:
        print(f"[warn] yfinance 3mo fetch failed ({exc}); falling back to 30m cumulative returns.")

    r30 = pd.read_csv(DATA_DIR / "multi_asset_30m_returns.csv", index_col=0)
    r30["date"] = r30.index.str.slice(0, 10)
    daily_log = r30.groupby("date")["NVDA"].sum()
    cum = np.exp(daily_log.cumsum())
    anchor_val = cum.loc["2026-12-04"] if "2026-12-04" in cum.index else cum.iloc[-1]
    scale = anchor_close_1204 / anchor_val
    return (cum * scale).reindex(eod_dates)


def _r(val: Any, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, ndigits) if math.isfinite(f) else None


def build_datasets() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    d2 = pd.read_csv(DATA_DIR / "nvda_2week_daily_evolution.csv")
    d2["date"] = d2["date"].astype(str)
    d2 = d2.sort_values("date").reset_index(drop=True)

    # Exact daily composite crowding score (0-100) matching the 4-pillar weighting
    d2["opt_call_chase_score"] = np.clip((1.20 - d2["comb_pc_vol_ratio"]) / (1.20 - 0.18) * 100.0, 0.0, 100.0)
    d2["opt_skew_score"] = np.clip((d2["m_rr_25d_pct"] + 12.0) / 24.0 * 100.0, 0.0, 100.0)
    d2["opt_pillar"] = 0.65 * d2["opt_call_chase_score"] + 0.35 * d2["opt_skew_score"]
    d2["vol_disp_pillar"] = 0.50 * d2["nvda_iv_1y_pct_rank"] + 0.50 * d2["iv_ratio_1y_pct_rank"]
    d2["etf_pillar"] = 0.60 * d2["lev_etf_2x_share_1y_pct_rank"] + 0.40 * np.clip(
        d2["nvdl_last30m_vol_pct"] / 15.0 * 100.0, 0.0, 100.0
    )
    w65_pct_3rd_up = (
        d2["w65_pct_3rd_up"] if "w65_pct_3rd_up" in d2.columns else (d2["w65_pct_2nd"] + d2["w65_gap_up_pp"])
    )
    d2["tensor_active_pillar"] = np.maximum(d2["w65_pct_3rd_down"], w65_pct_3rd_up)
    d2["composite"] = (
        0.30 * d2["opt_pillar"]
        + 0.20 * d2["vol_disp_pillar"]
        + 0.20 * d2["etf_pillar"]
        + 0.30 * d2["tensor_active_pillar"]
    )
    d2["phase"] = d2["date"].apply(_phase_for_date)

    # 60-day EOD rolling crowding
    roll = pd.read_csv(DATA_DIR / "rolling_crowding_timeseries.csv")
    roll["date"] = roll["dt_et"].astype(str).str.slice(0, 10)
    eod = roll.groupby("date").last().sort_index().reset_index()
    anchor_1204 = float(d2.loc[d2["date"] == "2026-12-04", "nvda_close"].iloc[0])
    closes_60 = _load_nvda_60d_closes(list(eod["date"]), anchor_1204)
    eod["close"] = closes_60.values
    eod["pca1_pct"] = eod["pca1_absorption_ratio"] * 100.0
    eod["down_nvda_wire_pct"] = eod["down_nvda_wire_share"] * 100.0

    two_week_payload = []
    for _, row in d2.iterrows():
        two_week_payload.append(
            {
                "date": str(row["date"]),
                "open": _r(row["nvda_open"], 2),
                "high": _r(row["nvda_high"], 2),
                "low": _r(row["nvda_low"], 2),
                "close": _r(row["nvda_close"], 2),
                "ret_pct": _r(row["nvda_ret_pct"], 2),
                "composite": _r(row["composite"], 1),
                "opt_call_chase_score": _r(row["opt_call_chase_score"], 1),
                "comb_pc_vol_ratio": _r(row["comb_pc_vol_ratio"], 2),
                "nvda_iv_pct": _r(row["nvda_iv_pct"], 1),
                "m_rr_25d_pct": _r(row["m_rr_25d_pct"], 2),
                "lev_etf_2x_share_pct": _r(row["lev_etf_2x_share_pct"], 2),
                "w65_pca1_pct": _r(row["w65_pca1"] * 100.0, 1),
                "w65_down_wire_pct": _r(row["w65_down_nvda_wire_pct"], 2),
                "w65_up_wire_pct": _r(row["w65_up_nvda_wire_pct"], 2),
                "w130_down_wire_pct": _r(row["w130_down_nvda_wire_pct"], 2),
                "phase": str(row["phase"]),
            }
        )

    sixty_day_payload = []
    for _, row in eod.iterrows():
        sixty_day_payload.append(
            {
                "date": str(row["date"]),
                "close": _r(row["close"], 2),
                "pct_2nd_order": _r(row["pct_2nd_order"], 1),
                "pct_3rd_order_down": _r(row["pct_3rd_order_down"], 1),
                "gap_pp": _r(row["higher_order_crowding_gap_pp"], 1),
                "down_nvda_wire_pct": _r(row["down_nvda_wire_pct"], 2),
                "pca1_pct": _r(row["pca1_pct"], 1),
            }
        )

    payload = {
        "two_week": two_week_payload,
        "sixty_day": sixty_day_payload,
        "levels": LEVELS,
    }
    return d2, eod, payload


def render_png(d2: pd.DataFrame, eod: pd.DataFrame) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Dark financial theme
    BG = "#0b1120"
    PANEL = "#111a2e"
    GRID = "#22304a"
    TEXT = "#e2e8f0"
    MUTED = "#94a3b8"
    UP = "#22c55e"
    DOWN = "#ef4444"
    BLUE = "#38bdf8"
    AMBER = "#f59e0b"
    PURPLE = "#a78bfa"
    CYAN = "#2dd4bf"
    ROSE = "#fb7185"

    fig = plt.figure(figsize=(14, 10.6), facecolor=BG)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.12, 1.05, 1.12], hspace=0.38, left=0.062, right=0.865, top=0.872, bottom=0.055)

    fig.suptitle(
        "NVDA 股价 vs. 多维交易拥挤度演化（近两周微观三阶段 & 近60日高阶张量全周期）",
        color=TEXT,
        fontsize=15.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.932,
        "数据基准: 2026-12-18 RTH 收盘 ($141.22)  |  来源: IBKR TWS (30m 7标的同步 / 1h 期权链) + yfinance  |  仅作研究分析",
        color=MUTED,
        fontsize=9.8,
        ha="center",
    )

    # ------------------------------------------------------------------
    # Panel 1: Past 2 Weeks OHLC Candlesticks + GEX Levels + 3 Phases
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0], facecolor=PANEL)
    xs = np.arange(len(d2))
    labels_2w = [d[5:] for d in d2["date"]]

    # Phase shaded bands: P1 (0..3), P2 (4..8), P3 (9..10)
    phase_bands = [
        (-0.5, 3.5, "#ef4444", "Phase 1: 破位去杠杆\n(12-04 ~ 12-09)"),
        (3.5, 8.5, "#f59e0b", "Phase 2: 脱钩出清 & 抄底Call\n(12-10 ~ 12-16)"),
        (8.5, 10.5, "#22c55e", "Phase 3: V型逼空\n(12-17 ~ 12-18)"),
    ]
    for x0, x1, col, plabel in phase_bands:
        ax1.axvspan(x0, x1, color=col, alpha=0.075, zorder=0)
        ax1.text((x0 + x1) / 2.0, 152.3, plabel, color=TEXT, alpha=0.88, fontsize=8.8, ha="center", va="top")

    # Candlesticks
    for i, row in d2.iterrows():
        o, h, l, c = float(row["nvda_open"]), float(row["nvda_high"]), float(row["nvda_low"]), float(row["nvda_close"])
        color = UP if c >= o else DOWN
        ax1.plot([i, i], [l, h], color=color, linewidth=1.6, zorder=3)
        body_lo = min(o, c)
        body_h = max(abs(c - o), 0.35)
        rect = mpatches.Rectangle((i - 0.27, body_lo), 0.54, body_h, facecolor=color, edgecolor=color, alpha=0.9, zorder=4)
        ax1.add_patch(rect)

    ax1.plot(xs, d2["nvda_close"], color=BLUE, linewidth=1.8, linestyle="-", alpha=0.85, marker="o", markersize=4, zorder=5, label="收盘价")

    # Options GEX & key levels
    lvl_specs = [
        (150.0, "#f43f5e", "--", "$150 Call Wall"),
        (140.0, "#2dd4bf", "--", "$140 Peak +GEX Pin"),
        (124.06, "#f59e0b", ":", "$124.06 Zero-Gamma Flip"),
        (118.25, "#94a3b8", ":", "$118.25 52W Low"),
    ]
    for yv, col, ls, txt in lvl_specs:
        ax1.axhline(yv, color=col, linestyle=ls, linewidth=1.05, alpha=0.78, zorder=1)
        ax1.text(10.58, yv, txt, color=col, fontsize=8.2, va="center", ha="left")

    # Key price annotations
    ax1.annotate("最低 $118.25", xy=(8, 118.25), xytext=(6.6, 115.1), color=TEXT, fontsize=8.3,
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
    ax1.annotate("+11.8%", xy=(9, 137.77), xytext=(8.15, 143.6), color=UP, fontsize=8.6, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=UP, lw=0.9))
    ax1.annotate("$141.22", xy=(10, 141.22), xytext=(9.48, 144.2), color=BLUE, fontsize=8.6, fontweight="bold")

    ax1.set_title("A. 近两周 NVDA 日线 K 线、关键 GEX 价位与三阶段划分（2026-12-04 ~ 2026-12-18）",
                  color=TEXT, fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax1.set_xlim(-0.5, 10.5)
    ax1.set_ylim(113.5, 154.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels_2w, color=MUTED, fontsize=9)
    ax1.set_ylabel("股价 (USD)", color=MUTED, fontsize=9.8)
    ax1.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    for sp in ax1.spines.values():
        sp.set_color(GRID)

    # ------------------------------------------------------------------
    # Panel 2: Past 2 Weeks Crowding Sub-Indicators (Dual Axis)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1], facecolor=PANEL)
    ax2r = ax2.twinx()

    for x0, x1, col, _ in phase_bands:
        ax2.axvspan(x0, x1, color=col, alpha=0.055, zorder=0)

    l1 = ax2.plot(xs, d2["composite"], color=BLUE, linewidth=2.4, marker="o", markersize=4.8,
                  label="每日综合拥挤度 (0–100, 左轴)")
    l2 = ax2.plot(xs, d2["opt_call_chase_score"], color=AMBER, linewidth=1.75, linestyle="--", marker="^", markersize=4.2,
                  label="期权追Call强度 (P/C反转 0–100, 左轴)")
    l3 = ax2.plot(xs, d2["nvda_iv_pct"], color=PURPLE, linewidth=1.75, linestyle="-.", marker="s", markersize=3.8,
                  label="TWS 隐含波动率 IV% (左轴)")

    l4 = ax2r.plot(xs, d2["w65_down_nvda_wire_pct"], color=ROSE, linewidth=2.0, marker="v", markersize=4.2,
                   label="W=65 下行共爆仓导线份额 % (右轴)")
    l5 = ax2r.plot(xs, d2["w65_up_nvda_wire_pct"], color=UP, linewidth=2.0, marker="D", markersize=3.8,
                   label="W=65 上行逼空导线份额 % (右轴)")

    # Annotations for critical inflection points
    ax2.annotate("IV峰 68.1%", xy=(2, 68.10), xytext=(1.35, 76.5), color=PURPLE, fontsize=8.3,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8))
    ax2.annotate("P/C=0.18 极端追Call", xy=(8, float(d2.loc[8, "opt_call_chase_score"])), xytext=(6.2, 92.5),
                 color=AMBER, fontsize=8.3, fontweight="bold", arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8))
    ax2r.annotate("导线翻多\n12-17", xy=(9, float(d2.loc[9, "w65_up_nvda_wire_pct"])), xytext=(9.35, 20.6),
                  color=UP, fontsize=8.1, fontweight="bold", arrowprops=dict(arrowstyle="->", color=UP, lw=0.8))

    ax2.set_title("B. 近两周拥挤度核心指标拆解：综合分、追 Call 极值与 W=65 导线翻多",
                  color=TEXT, fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax2.set_xlim(-0.5, 10.5)
    ax2.set_ylim(25, 106)
    ax2r.set_ylim(8, 23.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels_2w, color=MUTED, fontsize=9)
    ax2.set_ylabel("评分 / IV%", color=MUTED, fontsize=9.8)
    ax2r.set_ylabel("张量导线份额 (%)", color=MUTED, fontsize=9.8)
    ax2.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax2r.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax2.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    for sp in ax2.spines.values():
        sp.set_color(GRID)
    for sp in ax2r.spines.values():
        sp.set_color(GRID)

    lines_all = l1 + l2 + l3 + l4 + l5
    ax2.legend(lines_all, [ln.get_label() for ln in lines_all], loc="lower left", ncol=3,
               fontsize=8.1, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 3: Full 60-Day Context (Price vs 3rd-Order Tensor vs 2nd-Order PCA)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[2], facecolor=PANEL)
    ax3r = ax3.twinx()

    dt60 = pd.to_datetime(eod["date"])
    p3 = eod["pct_3rd_order_down"].values
    p2 = eod["pct_2nd_order"].values

    l_p = ax3.plot(dt60, eod["close"], color=TEXT, linewidth=2.1, label="NVDA 收盘价 (左轴)")
    l_3 = ax3r.plot(dt60, p3, color=CYAN, linewidth=1.9, label="三阶下行张量拥挤分位 (右轴)")
    l_2 = ax3r.plot(dt60, p2, color=AMBER, linewidth=1.55, linestyle="--", label="二阶 PCA/相关性分位 (右轴)")

    ax3r.fill_between(dt60, p2, p3, where=(p3 >= p2), interpolate=True, color=CYAN, alpha=0.19,
                      label="隐性高阶拥挤溢价 (Gap > 0)")
    ax3r.fill_between(dt60, p2, p3, where=(p3 < p2), interpolate=True, color=AMBER, alpha=0.11)

    # Highlight past 2-week window inside 60-day view
    ax3.axvspan(pd.Timestamp("2026-12-04"), pd.Timestamp("2026-12-18"), color=BLUE, alpha=0.09, zorder=0)
    ax3.text(pd.Timestamp("2026-12-11"), 229, "近两周窗口", color=BLUE, fontsize=8.4, ha="center", va="bottom")

    # End annotation
    ax3r.annotate("12-18 Gap +22.1pp", xy=(dt60.iloc[-1], p3[-1]), xytext=(dt60.iloc[-11], 95),
                  color=CYAN, fontsize=8.3, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=CYAN, lw=0.9))

    ax3.set_title("C. 近 60 个交易日全周期对照：NVDA 股价 vs. 三阶张量拥挤分位与二阶 PCA 分位（2026-10-09 ~ 2026-12-18）",
                  color=TEXT, fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax3.set_ylabel("股价 (USD)", color=MUTED, fontsize=9.8)
    ax3r.set_ylabel("经验分位 (0–100%)", color=MUTED, fontsize=9.8)
    ax3.set_ylim(108, 258)
    ax3r.set_ylim(-3, 128)
    ax3.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax3.tick_params(axis="x", colors=MUTED, labelsize=8.8)
    ax3.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax3r.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax3.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    for sp in ax3.spines.values():
        sp.set_color(GRID)
    for sp in ax3r.spines.values():
        sp.set_color(GRID)

    h3, lab3 = ax3.get_legend_handles_labels()
    h3r, lab3r = ax3r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, lab3 + lab3r, loc="upper center", ncol=4,
               fontsize=8.2, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.94)

    fig.savefig(PNG_PATH, dpi=220, facecolor=BG)
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d2, eod, payload = build_datasets()
    PAYLOAD_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    render_png(d2, eod)

    if ARTIFACT_PNG_PATH is not None and ARTIFACT_PNG_PATH.parent.exists():
        shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)
        print(f"[OK] Copied PNG to {ARTIFACT_PNG_PATH}")

    print(f"[OK] Saved payload JSON to {PAYLOAD_PATH} (2w={len(d2)} rows, 60d={len(eod)} rows)")
    print(f"[OK] Saved high-DPI PNG to {PNG_PATH} ({PNG_PATH.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fetch and cache QQQ underlying, IV, and option intraday data from local TWS."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
from ib_insync import IB, Option, Stock

from connect_tws import connect_tws

ET = ZoneInfo("US/Eastern")
DATA_DIR = Path(__file__).resolve().parent / "data"


def _to_et_datetime(val: object) -> datetime:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=ET)
        return val.astimezone(ET)
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day, tzinfo=ET)
    raise TypeError(f"Unsupported bar date type: {type(val)!r}")


def _is_rth_bar(dt_et: datetime) -> bool:
    hm = (dt_et.hour, dt_et.minute)
    return (9, 30) <= hm <= (15, 55)


def _bars_to_intraday_df(
    bars: list,
    *,
    expiry: str | None = None,
    strike: float | None = None,
    right: str | None = None,
    what_to_show: str | None = None,
    rth_only: bool = True,
) -> pd.DataFrame:
    rows: list[dict] = []
    for bar in bars:
        dt_et = _to_et_datetime(bar.date)
        if rth_only and not _is_rth_bar(dt_et):
            continue
        row: dict[str, object] = {
            "trade_date": dt_et.strftime("%Y-%m-%d"),
            "datetime": dt_et.isoformat(),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(getattr(bar, "volume", 0.0) or 0.0),
        }
        if expiry is not None:
            row["expiry"] = expiry
        if strike is not None:
            row["strike"] = float(strike)
        if right is not None:
            row["right"] = right
        if what_to_show is not None:
            row["what_to_show"] = what_to_show
        rows.append(row)
    return pd.DataFrame(rows)


def _bars_to_daily_df(bars: list) -> pd.DataFrame:
    rows: list[dict] = []
    for bar in bars:
        d = bar.date
        d_str = d.strftime("%Y-%m-%d") if isinstance(d, (date, datetime)) else str(d)
        rows.append(
            {
                "trade_date": d_str,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(getattr(bar, "volume", 0.0) or 0.0),
            }
        )
    return pd.DataFrame(rows)


def _req_hist_with_retry(
    ib: IB,
    contract,
    end_dt: str,
    duration: str,
    bar_size: str,
    what_to_show: str,
    use_rth: bool = True,
    sleep_after: float = 0.35,
) -> list:
    for attempt in range(2):
        try:
            bars = ib.reqHistoricalData(
                contract,
                endDateTime=end_dt,
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow=what_to_show,
                useRTH=use_rth,
                formatDate=1,
            )
            if bars:
                time.sleep(sleep_after)
                return bars
            print(
                f"  [warn] empty bars for {contract.localSymbol or contract.symbol} "
                f"({what_to_show}, end={end_dt}, dur={duration}), attempt={attempt + 1}"
            )
        except Exception as exc:
            print(
                f"  [warn] error fetching {contract.localSymbol or contract.symbol} "
                f"({what_to_show}, end={end_dt}, dur={duration}): {exc}"
            )
        time.sleep(5.0)
    return []


def _split_trade_dates_for_strike(
    target_dates: list[str], all_trading_dates: list[str], max_trading_span: int = 10
) -> list[tuple[str, str, set[str]]]:
    """Group target dates into chunks covering <= max_trading_span trading days each."""
    idx_map = {d: i for i, d in enumerate(all_trading_dates)}
    sorted_targets = sorted(target_dates, key=lambda d: idx_map[d])

    chunks: list[tuple[str, str, set[str]]] = []
    cur: list[str] = []
    for d in sorted_targets:
        if not cur:
            cur.append(d)
            continue
        span = idx_map[d] - idx_map[cur[0]] + 1
        if span <= max_trading_span:
            cur.append(d)
        else:
            chunks.append(_make_chunk_spec(cur, idx_map))
            cur = [d]
    if cur:
        chunks.append(_make_chunk_spec(cur, idx_map))
    return chunks


def _make_chunk_spec(dates_in_chunk: list[str], idx_map: dict[str, int]) -> tuple[str, str, set[str]]:
    first_d, last_d = dates_in_chunk[0], dates_in_chunk[-1]
    trading_span = idx_map[last_d] - idx_map[first_d] + 1
    duration_days = max(1, trading_span)
    end_dt = f"{last_d.replace('-', '')} 16:15:00 US/Eastern"
    return end_dt, f"{duration_days} D", set(dates_in_chunk)


def fetch_all(
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 20,
    force: bool = False,
) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    qqq_5m_path = DATA_DIR / "qqq_5m.csv"
    qqq_daily_path = DATA_DIR / "qqq_daily.csv"
    qqq_iv_path = DATA_DIR / "qqq_iv_daily.csv"
    chains_meta_path = DATA_DIR / "chains_meta.json"
    opt_20261120_path = DATA_DIR / "opt_20261120_5m_midpoint.csv"
    opt_20261119_0dte_path = DATA_DIR / "opt_20261119_0dte_5m_midpoint.csv"
    opt_bid_ask_path = DATA_DIR / "opt_bid_ask_samples.csv"

    ib: IB | None = None
    try:
        for attempt in range(2):
            cid = client_id + attempt
            try:
                ib = connect_tws(
                    host=host,
                    port=port,
                    client_id=cid,
                    timeout=30.0,
                    readonly=True,
                )
                break
            except TimeoutError:
                print(f"Connect timeout with clientId={cid}, retrying...", flush=True)
                if attempt == 1:
                    raise
        assert ib is not None
        qqq = Stock("QQQ", "SMART", "USD")
        ib.qualifyContracts(qqq)
        print(f"Qualified QQQ stock conId={qqq.conId}", flush=True)

        # 1. Underlying 5m, daily, and IV daily
        if force or not qqq_5m_path.exists():
            print("Fetching QQQ 30D 5-min RTH bars...")
            bars_5m = _req_hist_with_retry(ib, qqq, "", "30 D", "5 mins", "TRADES", use_rth=True)
            df_5m = _bars_to_intraday_df(bars_5m, rth_only=True)
            df_5m = df_5m.drop_duplicates(subset=["datetime"]).sort_values("datetime")
            df_5m.to_csv(qqq_5m_path, index=False)
            print(f"  Saved {len(df_5m)} bars across {df_5m['trade_date'].nunique()} days -> {qqq_5m_path.name}")
        else:
            df_5m = pd.read_csv(qqq_5m_path)
            print(f"Loaded cached {qqq_5m_path.name}: {len(df_5m)} bars, {df_5m['trade_date'].nunique()} days")

        if force or not qqq_daily_path.exists():
            print("Fetching QQQ 35D daily TRADES bars...")
            bars_d = _req_hist_with_retry(ib, qqq, "", "35 D", "1 day", "TRADES", use_rth=True)
            df_d = _bars_to_daily_df(bars_d).drop_duplicates(subset=["trade_date"]).sort_values("trade_date")
            df_d.to_csv(qqq_daily_path, index=False)
            print(f"  Saved {len(df_d)} daily bars -> {qqq_daily_path.name}")
        else:
            print(f"Loaded cached {qqq_daily_path.name}")

        if force or not qqq_iv_path.exists():
            print("Fetching QQQ 35D daily OPTION_IMPLIED_VOLATILITY bars...")
            bars_iv = _req_hist_with_retry(
                ib, qqq, "", "35 D", "1 day", "OPTION_IMPLIED_VOLATILITY", use_rth=True
            )
            df_iv = _bars_to_daily_df(bars_iv).drop_duplicates(subset=["trade_date"]).sort_values("trade_date")
            df_iv.to_csv(qqq_iv_path, index=False)
            print(f"  Saved {len(df_iv)} IV daily bars -> {qqq_iv_path.name}")
        else:
            print(f"Loaded cached {qqq_iv_path.name}")

        # 2. Option chain metadata
        if force or not chains_meta_path.exists():
            print("Fetching QQQ SMART option chain params...")
            chains = ib.reqSecDefOptParams(qqq.symbol, "", qqq.secType, qqq.conId)
            smart_qqq = [c for c in chains if c.exchange == "SMART" and c.tradingClass == "QQQ"]
            if not smart_qqq:
                raise RuntimeError("No SMART QQQ option chain returned by TWS.")
            chain = smart_qqq[0]
            meta = {
                "symbol": qqq.symbol,
                "conId": qqq.conId,
                "exchange": chain.exchange,
                "tradingClass": chain.tradingClass,
                "multiplier": chain.multiplier,
                "expirations": sorted(chain.expirations),
                "strikes": sorted(float(s) for s in chain.strikes),
            }
            chains_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"  Saved {chains_meta_path.name}: {len(meta['expirations'])} expirations, "
                f"{len(meta['strikes'])} strikes"
            )
        else:
            meta = json.loads(chains_meta_path.read_text(encoding="utf-8"))
            print(f"Loaded cached {chains_meta_path.name}")

        valid_strikes: list[float] = meta["strikes"]

        # 3. Compute daily 09:30 open & ATM strike
        df_5m_sorted = df_5m.sort_values("datetime")
        all_trading_dates = sorted(df_5m_sorted["trade_date"].unique().tolist())
        daily_atm: dict[str, float] = {}
        daily_open: dict[str, float] = {}
        for td, grp in df_5m_sorted.groupby("trade_date", sort=True):
            open_px = float(grp.iloc[0]["open"])
            atm_k = min(valid_strikes, key=lambda s: abs(s - open_px))
            daily_open[td] = open_px
            daily_atm[td] = float(atm_k)

        print(f"Computed daily ATM strikes for {len(all_trading_dates)} trading days.")

        # 4. Fetch real 20261120 ATM Call & Put 5m MIDPOINT bars
        if force or not opt_20261120_path.exists():
            strike_to_dates: dict[float, list[str]] = {}
            for td, k in daily_atm.items():
                strike_to_dates.setdefault(k, []).append(td)

            print(
                f"Fetching real 20261120 MIDPOINT 5-min bars across {len(strike_to_dates)} unique ATM strikes..."
            )
            all_opt_frames: list[pd.DataFrame] = []
            for k in sorted(strike_to_dates):
                dates_for_k = strike_to_dates[k]
                chunks = _split_trade_dates_for_strike(dates_for_k, all_trading_dates, max_trading_span=10)
                for right in ("C", "P"):
                    opt = Option(
                        "QQQ",
                        "20261120",
                        k,
                        right,
                        "SMART",
                        currency="USD",
                        tradingClass="QQQ",
                    )
                    q = ib.qualifyContracts(opt)
                    if not q:
                        print(f"  [ERROR] Failed to qualify 20261120 {k}{right}")
                        continue
                    for end_dt, duration, target_set in chunks:
                        bars = _req_hist_with_retry(
                            ib, opt, end_dt, duration, "5 mins", "MIDPOINT", use_rth=True
                        )
                        if not bars:
                            print(f"  [ERROR] Empty bars for 20261120 {k}{right} ({end_dt}, {duration})")
                            continue
                        df_chunk = _bars_to_intraday_df(
                            bars, expiry="20261120", strike=k, right=right, rth_only=True
                        )
                        df_chunk = df_chunk[df_chunk["trade_date"].isin(target_set)]
                        if not df_chunk.empty:
                            all_opt_frames.append(df_chunk)
                        print(
                            f"  20261120 {k:g}{right} [{','.join(sorted(target_set))}]: "
                            f"{len(df_chunk)} RTH bars"
                        )

            if not all_opt_frames:
                raise RuntimeError("No 20261120 option bars fetched.")
            df_opt_20 = (
                pd.concat(all_opt_frames, ignore_index=True)
                .drop_duplicates(subset=["trade_date", "datetime", "strike", "right"])
                .sort_values(["trade_date", "right", "datetime"])
            )
            df_opt_20.to_csv(opt_20261120_path, index=False)
            print(f"Saved {len(df_opt_20)} rows -> {opt_20261120_path.name}")
        else:
            df_opt_20 = pd.read_csv(opt_20261120_path)
            print(f"Loaded cached {opt_20261120_path.name}: {len(df_opt_20)} rows")

        # Coverage audit on 20261120
        missing_pairs: list[str] = []
        for td in all_trading_dates:
            k = daily_atm[td]
            sub = df_opt_20[(df_opt_20["trade_date"] == td) & (df_opt_20["strike"] == k)]
            c_cnt = int((sub["right"] == "C").sum())
            p_cnt = int((sub["right"] == "P").sum())
            if c_cnt < 78 or p_cnt < 78:
                missing_pairs.append(f"{td} (K={k:g}: C={c_cnt}, P={p_cnt})")
        if missing_pairs:
            print(f"  [coverage warning] incomplete 20261120 days: {missing_pairs}")
        else:
            print(f"  [coverage OK] All {len(all_trading_dates)}/30 days have 78 Call + 78 Put RTH bars.")

        # 5. Fetch 2026-11-19 real 0DTE MIDPOINT
        last_day = all_trading_dates[-1]
        k_last = daily_atm[last_day]
        if force or not opt_20261119_0dte_path.exists():
            print(f"Fetching real 0DTE (20261119) K={k_last:g} MIDPOINT bars...")
            frames_0dte: list[pd.DataFrame] = []
            for right in ("C", "P"):
                opt_0dte = Option(
                    "QQQ",
                    "20261119",
                    k_last,
                    right,
                    "SMART",
                    currency="USD",
                    tradingClass="QQQ",
                    includeExpired=True,
                )
                q = ib.qualifyContracts(opt_0dte)
                if not q:
                    print(f"  [warn] Could not qualify 20261119 {k_last}{right}")
                    continue
                bars = _req_hist_with_retry(
                    ib,
                    opt_0dte,
                    "20261119 16:15:00 US/Eastern",
                    "1 D",
                    "5 mins",
                    "MIDPOINT",
                    use_rth=True,
                )
                df_0 = _bars_to_intraday_df(
                    bars, expiry="20261119", strike=k_last, right=right, rth_only=True
                )
                df_0 = df_0[df_0["trade_date"] == "2026-11-19"]
                frames_0dte.append(df_0)
                print(f"  20261119 {k_last:g}{right} MIDPOINT: {len(df_0)} RTH bars")
            df_0dte = pd.concat(frames_0dte, ignore_index=True) if frames_0dte else pd.DataFrame()
            df_0dte.to_csv(opt_20261119_0dte_path, index=False)
            print(f"Saved {len(df_0dte)} rows -> {opt_20261119_0dte_path.name}")
        else:
            print(f"Loaded cached {opt_20261119_0dte_path.name}")

        # 6. Fetch BID_ASK samples for empirical spread estimation
        if force or not opt_bid_ask_path.exists():
            print("Fetching BID_ASK spread samples (20261119 0DTE & 20261120 short-DTE)...")
            sample_specs = [
                ("20261119", k_last, "2026-11-19", True),
                ("20261120", k_last, "2026-11-19", False),
            ]
            if "2026-11-16" in daily_atm:
                sample_specs.append(("20261120", daily_atm["2026-11-16"], "2026-11-16", False))

            ba_frames: list[pd.DataFrame] = []
            for expiry, k, td, inc_exp in sample_specs:
                end_dt = f"{td.replace('-', '')} 16:15:00 US/Eastern"
                for right in ("C", "P"):
                    opt_s = Option(
                        "QQQ",
                        expiry,
                        k,
                        right,
                        "SMART",
                        currency="USD",
                        tradingClass="QQQ",
                        includeExpired=inc_exp,
                    )
                    if not ib.qualifyContracts(opt_s):
                        print(f"  [warn] Could not qualify BID_ASK {expiry} {k}{right}")
                        continue
                    bars = _req_hist_with_retry(
                        ib, opt_s, end_dt, "1 D", "5 mins", "BID_ASK", use_rth=True
                    )
                    df_ba = _bars_to_intraday_df(
                        bars,
                        expiry=expiry,
                        strike=k,
                        right=right,
                        what_to_show="BID_ASK",
                        rth_only=True,
                    )
                    df_ba = df_ba[df_ba["trade_date"] == td]
                    ba_frames.append(df_ba)
                    print(f"  BID_ASK {expiry} {k:g}{right} ({td}): {len(df_ba)} RTH bars")
            df_ba_all = pd.concat(ba_frames, ignore_index=True) if ba_frames else pd.DataFrame()
            df_ba_all.to_csv(opt_bid_ask_path, index=False)
            print(f"Saved {len(df_ba_all)} rows -> {opt_bid_ask_path.name}")
        else:
            print(f"Loaded cached {opt_bid_ask_path.name}")

    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch QQQ and option intraday history from TWS.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=20)
    parser.add_argument("--force", action="store_true", help="Re-fetch even if cache files exist.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    fetch_all(host=args.host, port=args.port, client_id=args.client_id, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

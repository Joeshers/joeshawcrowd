"""Fetch real TWS 5-min MIDPOINT & BID_ASK data for Open vs Close straddle entry comparison."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
from ib_insync import IB, Option

from connect_tws import connect_tws
from fetch_qqq_options import (
    DATA_DIR,
    _bars_to_intraday_df,
    _split_trade_dates_for_strike,
)


def _req_hist_robust(
    ib: IB,
    contract,
    end_dt: str,
    duration: str,
    bar_size: str,
    what_to_show: str,
    use_rth: bool = True,
    sleep_after: float = 0.25,
    max_attempts: int = 3,
) -> list:
    for attempt in range(max_attempts):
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
                f"  [warn] empty bars for {contract.lastTradeDateOrContractMonth} "
                f"{contract.strike:g}{contract.right} ({what_to_show}, end={end_dt}, dur={duration}), "
                f"attempt={attempt + 1}/{max_attempts}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"  [warn] error fetching {contract.lastTradeDateOrContractMonth} "
                f"{contract.strike:g}{contract.right} ({what_to_show}, end={end_dt}, dur={duration}): {exc}",
                flush=True,
            )
        time.sleep(5.0 * (attempt + 1))
    return []


def _batch_qualify_strikes(
    ib: IB, expiry: str, candidate_strikes: list[float], batch_size: int = 40
) -> dict[tuple[float, str], Option]:
    """Qualify (strike, right) option contracts in batches for an expiry."""
    contracts: list[Option] = []
    for k in sorted(set(candidate_strikes)):
        for right in ("C", "P"):
            contracts.append(
                Option(
                    "QQQ",
                    expiry,
                    float(k),
                    right,
                    "SMART",
                    currency="USD",
                    tradingClass="QQQ",
                )
            )

    qualified_map: dict[tuple[float, str], Option] = {}
    for i in range(0, len(contracts), batch_size):
        batch = contracts[i : i + batch_size]
        res = ib.qualifyContracts(*batch)
        for c in res:
            if c and getattr(c, "conId", 0):
                qualified_map[(float(c.strike), str(c.right))] = c
        time.sleep(0.15)
    return qualified_map


def _resolve_daily_strikes(
    ib: IB,
    expiry: str,
    daily_spots: dict[str, dict[str, float]],
    valid_strikes: list[float],
) -> tuple[dict[str, dict[str, float]], dict[tuple[float, str], Option]]:
    """Resolve open & close ATM strikes for each day, falling back to nearest qualified strike."""
    initial_candidates: set[float] = set()
    for info in daily_spots.values():
        for spot_key in ("s_open", "s_close"):
            spot = info[spot_key]
            nearest = sorted(valid_strikes, key=lambda s: abs(s - spot))[:5]
            initial_candidates.update(nearest)

    qualified_map = _batch_qualify_strikes(ib, expiry, sorted(initial_candidates))

    resolved: dict[str, dict[str, float]] = {}
    for td, info in sorted(daily_spots.items()):
        rec: dict[str, float] = {}
        for spot_key, out_key in (("s_open", "k_open"), ("s_close", "k_close")):
            spot = info[spot_key]
            ranked = sorted(valid_strikes, key=lambda s: abs(s - spot))
            chosen: float | None = None
            for cand in ranked[:12]:
                if (cand, "C") in qualified_map and (cand, "P") in qualified_map:
                    chosen = float(cand)
                    break
            if chosen is None:
                # Extra batch qualify deeper candidates if needed
                extra = _batch_qualify_strikes(ib, expiry, ranked[:20])
                qualified_map.update(extra)
                for cand in ranked[:20]:
                    if (cand, "C") in qualified_map and (cand, "P") in qualified_map:
                        chosen = float(cand)
                        break
            if chosen is None:
                raise RuntimeError(f"Could not qualify any ATM strike near {spot} for {expiry} on {td}")
            rec[out_key] = chosen
        resolved[td] = rec
    return resolved, qualified_map


def _load_existing_cache(cache_path: Path, seed_path: Path | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if cache_path.exists():
        df_c = pd.read_csv(cache_path)
        if not df_c.empty:
            frames.append(df_c)
    elif seed_path is not None and seed_path.exists():
        df_s = pd.read_csv(seed_path)
        if not df_s.empty:
            frames.append(df_s)
    if not frames:
        return pd.DataFrame(
            columns=["trade_date", "datetime", "open", "high", "low", "close", "volume", "expiry", "strike", "right"]
        )
    comb = pd.concat(frames, ignore_index=True)
    comb["expiry"] = comb["expiry"].astype(str)
    comb["strike"] = comb["strike"].astype(float)
    comb = comb.drop_duplicates(subset=["trade_date", "datetime", "strike", "right"]).sort_values(
        ["trade_date", "strike", "right", "datetime"]
    )
    return comb


def _fetch_expiry_midpoint(
    ib: IB,
    expiry: str,
    all_trading_dates: list[str],
    resolved_strikes: dict[str, dict[str, float]],
    qualified_map: dict[tuple[float, str], Option],
    cache_path: Path,
    seed_path: Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch all required (date, strike, right) 5-min MIDPOINT RTH bars for one expiry."""
    existing_df = (
        pd.DataFrame(
            columns=["trade_date", "datetime", "open", "high", "low", "close", "volume", "expiry", "strike", "right"]
        )
        if force
        else _load_existing_cache(cache_path, seed_path=seed_path)
    )

    # Determine already complete (trade_date, strike, right) triples (>= 78 RTH bars)
    complete_triples: set[tuple[str, float, str]] = set()
    if not existing_df.empty:
        counts = existing_df.groupby(["trade_date", "strike", "right"]).size()
        for (td, k, r), cnt in counts.items():
            if int(cnt) >= 78:
                complete_triples.add((str(td), float(k), str(r)))

    # Build needed (strike -> set of trade_dates) covering D and D+1
    needed_by_strike: dict[float, set[str]] = {}
    for i, td in enumerate(all_trading_dates):
        k_open = resolved_strikes[td]["k_open"]
        needed_by_strike.setdefault(k_open, set()).add(td)
        if i + 1 < len(all_trading_dates):
            next_td = all_trading_dates[i + 1]
            needed_by_strike[k_open].add(next_td)
            k_close = resolved_strikes[td]["k_close"]
            needed_by_strike.setdefault(k_close, set()).add(td)
            needed_by_strike[k_close].add(next_td)

    total_needed_pairs = sum(len(v) for v in needed_by_strike.values())
    print(
        f"\n[{expiry}] Needed (date, strike) pairs={total_needed_pairs} across {len(needed_by_strike)} unique strikes "
        f"(already cached complete triples={len(complete_triples)})",
        flush=True,
    )

    new_frames: list[pd.DataFrame] = [existing_df] if not existing_df.empty else []
    fetched_strikes = 0

    for k in sorted(needed_by_strike):
        dates_for_k = sorted(needed_by_strike[k])
        for right in ("C", "P"):
            missing_dates = [d for d in dates_for_k if (d, float(k), right) not in complete_triples]
            if not missing_dates:
                continue
            opt = qualified_map[(float(k), right)]
            chunks = _split_trade_dates_for_strike(missing_dates, all_trading_dates, max_trading_span=10)
            for end_dt, duration, target_set in chunks:
                bars = _req_hist_robust(
                    ib, opt, end_dt, duration, "5 mins", "MIDPOINT", use_rth=True, sleep_after=0.25
                )
                if not bars:
                    print(
                        f"  [ERROR] {expiry} {k:g}{right} empty bars for {sorted(target_set)}",
                        flush=True,
                    )
                    continue
                df_chunk = _bars_to_intraday_df(
                    bars, expiry=expiry, strike=float(k), right=right, rth_only=True
                )
                df_chunk = df_chunk[df_chunk["trade_date"].isin(target_set)]
                if not df_chunk.empty:
                    new_frames.append(df_chunk)
                print(
                    f"  {expiry} {k:g}{right} [{','.join(sorted(target_set))}]: {len(df_chunk)} RTH bars",
                    flush=True,
                )
        fetched_strikes += 1
        if fetched_strikes % 10 == 0 and new_frames:
            tmp_df = (
                pd.concat(new_frames, ignore_index=True)
                .drop_duplicates(subset=["trade_date", "datetime", "strike", "right"])
                .sort_values(["trade_date", "strike", "right", "datetime"])
            )
            tmp_df.to_csv(cache_path, index=False)

    if not new_frames:
        raise RuntimeError(f"No option bars fetched for {expiry}")

    final_df = (
        pd.concat(new_frames, ignore_index=True)
        .drop_duplicates(subset=["trade_date", "datetime", "strike", "right"])
        .sort_values(["trade_date", "strike", "right", "datetime"])
    )
    final_df.to_csv(cache_path, index=False)

    # Coverage audit
    incomplete: list[str] = []
    for k, dset in sorted(needed_by_strike.items()):
        for td in sorted(dset):
            sub = final_df[(final_df["trade_date"] == td) & (final_df["strike"] == k)]
            c_cnt = int((sub["right"] == "C").sum())
            p_cnt = int((sub["right"] == "P").sum())
            if c_cnt < 78 or p_cnt < 78:
                incomplete.append(f"{td} K={k:g} (C={c_cnt}, P={p_cnt})")
    if incomplete:
        print(f"  [{expiry} coverage warning] {len(incomplete)} incomplete pairs: {incomplete[:10]}", flush=True)
    else:
        print(
            f"  [{expiry} coverage OK] All {total_needed_pairs}/{total_needed_pairs} (date, strike) pairs "
            f"have >=78 Call & >=78 Put RTH bars ({len(final_df)} rows).",
            flush=True,
        )
    return final_df


def _fetch_bid_ask_entry_samples(
    ib: IB,
    resolved_map: dict[str, dict[str, dict[str, float]]],
    force: bool = False,
) -> pd.DataFrame:
    """Ensure 3 full RTH days (11-16, 11-18, 11-19) of BID_ASK bars for both 20261120 and 20261218."""
    out_path = DATA_DIR / "opt_bid_ask_entry_samples.csv"
    existing_path = DATA_DIR / "opt_bid_ask_samples.csv"

    frames: list[pd.DataFrame] = []
    if not force and out_path.exists():
        df_out = pd.read_csv(out_path)
        if not df_out.empty:
            frames.append(df_out)
    elif existing_path.exists():
        df_old = pd.read_csv(existing_path)
        if not df_old.empty:
            frames.append(df_old)

    existing_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not existing_df.empty:
        existing_df["expiry"] = existing_df["expiry"].astype(str)
        existing_df["strike"] = existing_df["strike"].astype(float)

    have_keys: set[tuple[str, str, float, str]] = set()
    if not existing_df.empty:
        counts = existing_df.groupby(["expiry", "trade_date", "strike", "right"]).size()
        for (exp, td, k, r), cnt in counts.items():
            if int(cnt) >= 78:
                have_keys.add((str(exp), str(td), float(k), str(r)))

    sample_dates = ["2026-11-16", "2026-11-18", "2026-11-19"]
    added: list[pd.DataFrame] = [existing_df] if not existing_df.empty else []

    print("\nFetching BID_ASK spread samples across 20261120 & 20261218...", flush=True)
    for exp in ("20261120", "20261218"):
        for td in sample_dates:
            if td not in resolved_map[exp]:
                continue
            k = float(resolved_map[exp][td]["k_open"])
            end_dt = f"{td.replace('-', '')} 16:15:00 US/Eastern"
            for right in ("C", "P"):
                if not force and (exp, td, k, right) in have_keys:
                    continue
                opt = Option("QQQ", exp, k, right, "SMART", currency="USD", tradingClass="QQQ")
                if not ib.qualifyContracts(opt):
                    print(f"  [warn] Failed qualify BID_ASK {exp} {k:g}{right}", flush=True)
                    continue
                bars = _req_hist_robust(ib, opt, end_dt, "1 D", "5 mins", "BID_ASK", use_rth=True, sleep_after=0.25)
                df_ba = _bars_to_intraday_df(
                    bars, expiry=exp, strike=k, right=right, what_to_show="BID_ASK", rth_only=True
                )
                df_ba = df_ba[df_ba["trade_date"] == td]
                if not df_ba.empty:
                    added.append(df_ba)
                print(f"  BID_ASK {exp} {k:g}{right} ({td}): {len(df_ba)} RTH bars", flush=True)

    comb = (
        pd.concat(added, ignore_index=True)
        .drop_duplicates(subset=["expiry", "trade_date", "datetime", "strike", "right"])
        .sort_values(["expiry", "trade_date", "strike", "right", "datetime"])
    )
    comb.to_csv(out_path, index=False)
    print(f"Saved {len(comb)} rows -> {out_path.name}", flush=True)
    return comb


def run_fetch(host: str = "127.0.0.1", port: int = 7497, client_id: int = 25, force: bool = False) -> None:
    qqq_5m = pd.read_csv(DATA_DIR / "qqq_5m.csv").sort_values("datetime")
    meta = json.loads((DATA_DIR / "chains_meta.json").read_text(encoding="utf-8"))
    valid_strikes = [float(s) for s in meta["strikes"]]

    all_trading_dates = sorted(qqq_5m["trade_date"].unique().tolist())
    daily_spots: dict[str, dict[str, float]] = {}
    for td, grp in qqq_5m.groupby("trade_date", sort=True):
        grp = grp.sort_values("datetime")
        daily_spots[str(td)] = {
            "s_open": float(grp.iloc[0]["open"]),
            "s_close": float(grp.iloc[-1]["close"]),
        }

    ib: IB | None = None
    try:
        for attempt in range(2):
            cid = client_id + attempt
            try:
                ib = connect_tws(host=host, port=port, client_id=cid, timeout=30.0, readonly=True)
                break
            except TimeoutError:
                print(f"Connect timeout with clientId={cid}, retrying...", flush=True)
                if attempt == 1:
                    raise
        assert ib is not None

        resolved_map: dict[str, dict[str, dict[str, float]]] = {}
        strikes_map_path = DATA_DIR / "entry_strikes_map.json"

        # Fetch 20261120 (seed from existing opt_20261120_5m_midpoint.csv) and 20261218
        specs = [
            ("20261120", DATA_DIR / "opt_20261120_entry_5m.csv", DATA_DIR / "opt_20261120_5m_midpoint.csv"),
            ("20261218", DATA_DIR / "opt_20261218_entry_5m.csv", None),
        ]
        for expiry, cache_path, seed_path in specs:
            resolved, qual_map = _resolve_daily_strikes(ib, expiry, daily_spots, valid_strikes)
            resolved_map[expiry] = resolved
            strikes_map_path.write_text(json.dumps(resolved_map, indent=2), encoding="utf-8")
            _fetch_expiry_midpoint(
                ib,
                expiry,
                all_trading_dates,
                resolved,
                qual_map,
                cache_path,
                seed_path=seed_path,
                force=force,
            )

        _fetch_bid_ask_entry_samples(ib, resolved_map, force=force)
    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch TWS option data for Open vs Close entry comparison.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=25)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_fetch(host=args.host, port=args.port, client_id=args.client_id, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Unified async IBKR TWS + Dry-Run Broker Hub and IBKR BAG order builder."""

from __future__ import annotations

import asyncio
import hashlib
import math
from datetime import datetime
from typing import Any, Awaitable, Callable

from ib_insync import IB, ComboLeg, Contract, LimitOrder, Option, Stock

from option_pricer import bsm_price_and_greeks, compute_time_to_expiry
from trading_sys.config import TradingPolicy
from trading_sys.journal_db import JournalDB
from trading_sys.models import (
    ET,
    ContractLeg,
    InstrumentSpec,
    LegQuote,
    PackageQuote,
    build_package_quote,
    expiry_to_iso_date,
    utc_now_iso,
)
from trading_sys.quant_adapter import load_cached_curve_and_dividend


def _clean_ib_float(val: Any) -> float | None:
    """Parse IBKR numeric strings safely, filtering unset sentinel (~1.8e308) and non-finite values."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or abs(f) >= 1e100:
        return None
    return f


def _usd_fx_from_account_values(rows: list[Any]) -> tuple[str, dict[str, float], float]:
    """Extract account base currency, currency->base FX map, and USD->base rate from accountValues."""
    fx_to_base: dict[str, float] = {"BASE": 1.0}
    net_liq_ccy: str | None = None

    for r in rows:
        tag = str(getattr(r, "tag", "") or "")
        ccy = str(getattr(r, "currency", "") or "").strip().upper()
        val = _clean_ib_float(getattr(r, "value", None))
        if tag == "ExchangeRate" and ccy and val is not None and val > 0.0:
            fx_to_base[ccy] = val
        elif tag == "NetLiquidation" and ccy and ccy != "BASE" and net_liq_ccy is None:
            net_liq_ccy = ccy

    base_ccy: str | None = None
    for ccy, rate in fx_to_base.items():
        if ccy != "BASE" and abs(rate - 1.0) <= 1e-6:
            base_ccy = ccy
            break
    if base_ccy is None:
        base_ccy = net_liq_ccy or "USD"

    usd_to_base = fx_to_base.get("USD", 1.0)
    if usd_to_base <= 0.0:
        usd_to_base = 1.0
    return base_ccy, fx_to_base, usd_to_base


def build_ib_contract_for_leg(leg: ContractLeg) -> Contract:
    if leg.sec_type == "STK":
        c = Stock(leg.symbol, "SMART", "USD")
    else:
        assert leg.expiry is not None and leg.strike is not None and leg.right is not None
        c = Option(leg.symbol, leg.expiry, float(leg.strike), leg.right, "SMART", currency="USD")
    if leg.con_id:
        c.conId = int(leg.con_id)
    return c


def build_ib_bag_order(
    *,
    symbol: str,
    leg_actions: list[tuple[int, str, int]],
    cash_effect: str,
    quantity: int,
    limit_price: float,
    account: str,
    outside_rth: bool = False,
) -> tuple[Contract, LimitOrder]:
    """Build IBKR BAG Contract + LimitOrder honoring IBKR's SELL-flips-legs sign rule.

    - cash_effect == "DEBIT": Order.action = "BUY", ComboLeg.action = effective trade_action (unflipped).
    - cash_effect == "CREDIT": Order.action = "SELL", ComboLeg.action = flipped(trade_action),
      with positive lmtPrice interpreted by IBKR as minimum net credit received.
    """
    effect = cash_effect.strip().upper()
    if effect not in ("DEBIT", "CREDIT"):
        raise ValueError(f"cash_effect must be DEBIT or CREDIT, got {cash_effect!r}")
    if quantity <= 0:
        raise ValueError(f"quantity must be > 0, got {quantity}")
    if not math.isfinite(limit_price) or limit_price <= 0.0:
        raise ValueError(f"limit_price must be > 0, got {limit_price}")

    combo_legs: list[ComboLeg] = []
    for con_id, trade_action, ratio in leg_actions:
        if not con_id or int(con_id) <= 0:
            raise ValueError(f"Every ComboLeg requires positive conId, got {con_id!r}")
        act = str(trade_action).strip().upper()
        if act not in ("BUY", "SELL"):
            raise ValueError(f"Invalid leg trade_action: {trade_action!r}")
        ib_leg_action = act if effect == "DEBIT" else ("BUY" if act == "SELL" else "SELL")
        combo_legs.append(
            ComboLeg(
                conId=int(con_id),
                ratio=int(ratio),
                action=ib_leg_action,
                exchange="SMART",
            )
        )

    combo = Contract(
        symbol=symbol.strip().upper(),
        secType="BAG",
        currency="USD",
        exchange="SMART",
        comboLegs=combo_legs,
    )
    order_action = "BUY" if effect == "DEBIT" else "SELL"
    order = LimitOrder(
        action=order_action,
        totalQuantity=int(quantity),
        lmtPrice=round(float(limit_price), 2),
        tif="DAY",
        outsideRth=outside_rth,
        account=account,
        transmit=True,
    )
    return combo, order


def plan_leg_fallback_order(
    legs_to_close: list[dict[str, Any]],
    *,
    dust_bid_threshold_usd: float = 0.05,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Order remaining legs for emergency fallback liquidation.

    Rule:
    1. Close SHORT legs (close_action == 'BUY') FIRST and NEVER skip dust on short legs.
    2. Close LONG legs (close_action == 'SELL') AFTER shorts, sorted descending by live bid,
       skipping dust longs where bid < dust_bid_threshold_usd.
    """
    short_legs = [item for item in legs_to_close if item["close_action"] == "BUY"]
    long_legs = [item for item in legs_to_close if item["close_action"] == "SELL"]
    long_legs.sort(key=lambda item: float(item.get("bid", 0.0)), reverse=True)

    ordered: list[dict[str, Any]] = list(short_legs)
    skipped_dust: list[str] = []
    for item in long_legs:
        bid = float(item.get("bid", 0.0))
        leg: ContractLeg = item["leg"]
        if leg.sec_type == "OPT" and bid < dust_bid_threshold_usd:
            skipped_dust.append(
                f"{leg.leg_key()} bid=${bid:.2f} < ${dust_bid_threshold_usd:.2f} (dust leg skipped)"
            )
            continue
        ordered.append(item)
    return ordered, skipped_dust


def _synthetic_con_id(leg: ContractLeg) -> int:
    digest = hashlib.sha256(leg.leg_key().encode("utf-8")).hexdigest()
    return 100_000_000 + (int(digest[:8], 16) % 800_000_000)


class DryRunSimulator:
    """In-memory deterministic broker simulator for dry-run mode."""

    def __init__(self, policy: TradingPolicy) -> None:
        self.policy = policy
        self.cash_usd: float = float(policy.daemon.dry_run_starting_cash_usd)
        self.positions: dict[str, int] = {}
        self.avg_costs: dict[str, float] = {}
        self.contracts: dict[str, ContractLeg] = {}
        self.sim_spots: dict[str, float] = {"QQQ": 600.0, "SPY": 580.0, "NVDA": 140.0, "AAPL": 230.0}
        self.sim_quotes: dict[str, tuple[float, float, str]] = {}
        self.open_orders: dict[int, dict[str, Any]] = {}
        self.completed_orders: dict[int, dict[str, Any]] = {}
        self._next_order_id = 5000

    def get_spot(self, symbol: str) -> float:
        sym = symbol.upper()
        if sym in self.sim_spots:
            return self.sim_spots[sym]
        _, _, spot_hint = load_cached_curve_and_dividend(sym, sync_live=False)
        if spot_hint and spot_hint > 0:
            self.sim_spots[sym] = spot_hint
            return spot_hint
        return 200.0

    def set_quote(
        self,
        *,
        leg: ContractLeg | None = None,
        leg_key: str | None = None,
        bid: float,
        ask: float,
        spot: float | None = None,
        symbol: str | None = None,
        ts_utc: str | None = None,
    ) -> str:
        key = leg.leg_key() if leg is not None else str(leg_key)
        if leg is not None:
            self.contracts[key] = leg
            sym = leg.symbol
        else:
            sym = (symbol or key.split("|")[0]).upper()
        if spot is not None and spot > 0:
            self.sim_spots[sym] = float(spot)
        self.sim_quotes[key] = (float(bid), float(ask), ts_utc or utc_now_iso())
        return key

    def has_override(self, instrument: InstrumentSpec) -> bool:
        return any(leg.leg_key() in self.sim_quotes for leg in instrument.legs)

    def get_leg_quote(self, leg: ContractLeg, now_et: datetime | None = None) -> tuple[LegQuote, str]:
        key = leg.leg_key()
        self.contracts[key] = leg
        spot = self.get_spot(leg.symbol)
        if key in self.sim_quotes:
            bid, ask, ts_utc = self.sim_quotes[key]
            mid = round(0.5 * (bid + ask), 4)
            spread = round(ask - bid, 4)
            return LegQuote(leg_key=key, bid=bid, ask=ask, mid=mid, spread=spread, last=mid), ts_utc

        if leg.sec_type == "STK":
            bid = round(max(0.01, spot - 0.02), 2)
            ask = round(spot + 0.02, 2)
            mid = round(0.5 * (bid + ask), 4)
            return LegQuote(leg_key=key, bid=bid, ask=ask, mid=mid, spread=round(ask - bid, 4), last=mid), utc_now_iso()

        assert leg.expiry is not None and leg.strike is not None
        val_dt = now_et or datetime.now(ET)
        _, _, _, t_years = compute_time_to_expiry(f"{expiry_to_iso_date(leg.expiry)} 16:00", val_dt, tz="America/New_York")
        iv = 0.22
        opt_t = "call" if leg.right == "C" else "put"
        res = bsm_price_and_greeks(spot, leg.strike, max(t_years, 1.0 / 8760.0), iv, opt_t, 0.045, 0.0)
        fair = max(0.20, float(res["price"]))
        half_sp = round(max(0.02, min(0.15, fair * 0.02)), 2)
        bid = round(max(0.05, fair - half_sp), 2)
        ask = round(bid + 2.0 * half_sp, 2)
        mid = round(0.5 * (bid + ask), 4)
        return (
            LegQuote(leg_key=key, bid=bid, ask=ask, mid=mid, spread=round(ask - bid, 4), last=mid, iv_hint=iv),
            utc_now_iso(),
        )

    def build_package_quote(self, instrument: InstrumentSpec) -> PackageQuote:
        spot = self.get_spot(instrument.symbol)
        lqs: dict[str, LegQuote] = {}
        oldest_ts: str | None = None
        for leg in instrument.legs:
            lq, ts_str = self.get_leg_quote(leg)
            lqs[leg.leg_key()] = lq
            if oldest_ts is None or ts_str < oldest_ts:
                oldest_ts = ts_str
        ts_final = oldest_ts or utc_now_iso()
        age = max(0.0, (datetime.fromisoformat(utc_now_iso()) - datetime.fromisoformat(ts_final)).total_seconds())
        return build_package_quote(
            instrument,
            spot,
            lqs,
            quote_ts_utc=ts_final,
            age_seconds=age,
            source="DRY_RUN_STANDALONE",
        )

    def estimate_commission(self, leg_actions: list[tuple[ContractLeg, str]], quantity: int) -> float:
        total = 0.0
        for leg, _ in leg_actions:
            qty_leg = leg.ratio * quantity
            if leg.sec_type == "OPT":
                total += qty_leg * self.policy.execution.default_opt_commission_per_contract
            else:
                total += qty_leg * self.policy.execution.default_stk_commission_per_share
        return round(total, 4)

    def place_limit_order(
        self,
        *,
        instrument: InstrumentSpec,
        leg_actions: list[tuple[ContractLeg, str]],
        cash_effect: str,
        quantity: int,
        limit_price: float,
        pkg_quote: PackageQuote,
    ) -> dict[str, Any]:
        order_id = self._next_order_id
        self._next_order_id += 1
        comm = self.estimate_commission(leg_actions, quantity)

        filled = False
        fill_price = 0.0
        if cash_effect == "DEBIT":
            if limit_price >= pkg_quote.ask - 1e-9:
                filled = True
                fill_price = pkg_quote.ask
            elif limit_price >= pkg_quote.mid - 1e-9:
                filled = True
                fill_price = pkg_quote.mid
        else:
            if limit_price <= pkg_quote.bid + 1e-9:
                filled = True
                fill_price = pkg_quote.bid
            elif limit_price <= pkg_quote.mid + 1e-9:
                filled = True
                fill_price = pkg_quote.mid

        if filled:
            self._apply_fill(instrument, leg_actions, cash_effect, quantity, fill_price, comm)
            res = {
                "ok": True,
                "order_id": order_id,
                "status": "SIMULATED_FILLED",
                "filled_qty": int(quantity),
                "remaining_qty": 0,
                "fill_price": round(fill_price, 4),
                "commission_usd": comm,
                "limit_price": round(limit_price, 2),
            }
            self.completed_orders[order_id] = dict(res)
            return res

        self.open_orders[order_id] = {
            "order_id": order_id,
            "symbol": instrument.symbol,
            "instrument": instrument,
            "leg_actions": leg_actions,
            "cash_effect": cash_effect,
            "quantity": quantity,
            "limit_price": round(limit_price, 2),
            "status": "WORKING",
        }
        return {
            "ok": True,
            "order_id": order_id,
            "status": "WORKING",
            "filled_qty": 0,
            "remaining_qty": int(quantity),
            "fill_price": None,
            "commission_usd": 0.0,
            "limit_price": round(limit_price, 2),
        }

    def _apply_fill(
        self,
        instrument: InstrumentSpec,
        leg_actions: list[tuple[ContractLeg, str]],
        cash_effect: str,
        quantity: int,
        fill_price: float,
        commission_usd: float,
    ) -> None:
        mult = instrument.package_multiplier()
        notional = float(fill_price) * float(quantity) * mult
        if cash_effect == "DEBIT":
            self.cash_usd = round(self.cash_usd - notional - commission_usd, 4)
        else:
            self.cash_usd = round(self.cash_usd + notional - commission_usd, 4)

        for leg, act in leg_actions:
            key = leg.leg_key()
            self.contracts[key] = leg
            delta_qty = (leg.ratio * quantity) if act == "BUY" else -(leg.ratio * quantity)
            new_qty = self.positions.get(key, 0) + delta_qty
            if new_qty == 0:
                self.positions.pop(key, None)
                self.avg_costs.pop(key, None)
            else:
                self.positions[key] = new_qty
                self.avg_costs[key] = float(fill_price)

    def modify_limit_order(self, order_id: int, new_limit_price: float) -> dict[str, Any]:
        o = self.open_orders.get(order_id)
        if not o:
            if order_id in self.completed_orders:
                return dict(self.completed_orders[order_id])
            return {
                "ok": False,
                "order_id": order_id,
                "status": "NOT_FOUND",
                "error": f"Order {order_id} not found in working orders",
            }
        o["limit_price"] = round(float(new_limit_price), 2)
        pq = self.build_package_quote(o["instrument"])
        res = self.try_fill_working_order(order_id, pq)
        return res

    def try_fill_working_order(self, order_id: int, pq: PackageQuote) -> dict[str, Any]:
        o = self.open_orders.get(order_id)
        if not o:
            if order_id in self.completed_orders:
                return dict(self.completed_orders[order_id])
            return {"ok": False, "order_id": order_id, "status": "NOT_FOUND"}
        lim = o["limit_price"]
        eff = o["cash_effect"]
        filled = False
        fill_px = 0.0
        if eff == "DEBIT" and lim >= pq.mid - 1e-9:
            filled = True
            fill_px = min(lim, pq.ask) if lim >= pq.ask else pq.mid
        elif eff == "CREDIT" and lim <= pq.mid + 1e-9:
            filled = True
            fill_px = max(lim, pq.bid) if lim <= pq.bid else pq.mid

        if filled:
            self.open_orders.pop(order_id, None)
            comm = self.estimate_commission(o["leg_actions"], o["quantity"])
            self._apply_fill(o["instrument"], o["leg_actions"], eff, o["quantity"], fill_px, comm)
            res = {
                "ok": True,
                "order_id": order_id,
                "status": "SIMULATED_FILLED",
                "filled_qty": int(o["quantity"]),
                "remaining_qty": 0,
                "fill_price": round(fill_px, 4),
                "commission_usd": comm,
                "limit_price": lim,
            }
            self.completed_orders[order_id] = dict(res)
            return res
        return {
            "ok": True,
            "order_id": order_id,
            "status": "WORKING",
            "filled_qty": 0,
            "remaining_qty": int(o["quantity"]),
            "fill_price": None,
            "commission_usd": 0.0,
            "limit_price": lim,
        }

    def get_order_status(self, order_id: int) -> dict[str, Any]:
        o = self.open_orders.get(order_id)
        if o is not None:
            return {
                "ok": True,
                "order_id": order_id,
                "status": "WORKING",
                "filled_qty": 0,
                "remaining_qty": int(o["quantity"]),
                "fill_price": None,
                "commission_usd": 0.0,
                "limit_price": o["limit_price"],
            }
        if order_id in self.completed_orders:
            return dict(self.completed_orders[order_id])
        return {
            "ok": False,
            "order_id": order_id,
            "status": "NOT_FOUND",
            "error": f"Order {order_id} not found",
        }

    def cancel_order(self, order_id: int) -> bool:
        o = self.open_orders.pop(order_id, None)
        if o is None:
            return False
        self.completed_orders[order_id] = {
            "ok": True,
            "order_id": order_id,
            "status": "CANCELLED",
            "filled_qty": 0,
            "remaining_qty": int(o["quantity"]),
            "fill_price": None,
            "commission_usd": 0.0,
            "limit_price": o["limit_price"],
        }
        return True

    def cancel_all(self, symbol: str | None = None) -> int:
        if symbol is None:
            n = len(self.open_orders)
            self.open_orders.clear()
            return n
        sym = symbol.upper()
        to_del = [oid for oid, o in self.open_orders.items() if o["symbol"] == sym]
        for oid in to_del:
            self.open_orders.pop(oid, None)
        return len(to_del)

    def sweep_working_orders(self) -> list[dict[str, Any]]:
        fills: list[dict[str, Any]] = []
        for oid in list(self.open_orders.keys()):
            o = self.open_orders[oid]
            pq = self.build_package_quote(o["instrument"])
            res = self.try_fill_working_order(oid, pq)
            if res.get("status") == "SIMULATED_FILLED":
                fills.append(res)
        return fills

    def account_summary(self) -> dict[str, Any]:
        unrealized = 0.0
        nlv = self.cash_usd
        for key, qty in self.positions.items():
            leg = self.contracts.get(key)
            if leg is None:
                continue
            lq, _ = self.get_leg_quote(leg)
            mkt_val = qty * lq.mid * leg.multiplier
            nlv += mkt_val
            avg_c = self.avg_costs.get(key)
            if avg_c is not None and leg.sec_type == "STK":
                unrealized += (lq.mid - avg_c) * qty
        return {
            "NetLiquidation": round(nlv, 2),
            "TotalCashValue": round(self.cash_usd, 2),
            "AvailableFunds": round(max(0.0, self.cash_usd), 2),
            "BuyingPower": round(max(0.0, self.cash_usd), 2),
            "UnrealizedPnL": round(unrealized, 2),
        }


class BrokerHub:
    """Async broker gateway supporting startup-locked 'dry-run' or 'live' mode."""

    def __init__(
        self,
        *,
        mode: str,
        policy: TradingPolicy,
        db: JournalDB,
        offline: bool = False,
        on_positions_changed: Callable[[dict[str, int]], Awaitable[None]] | None = None,
    ) -> None:
        m = mode.strip().lower()
        if m not in ("dry-run", "live"):
            raise ValueError(f"Mode must be 'dry-run' or 'live', got {mode!r}")
        self._mode = m  # immutable after __init__
        self.policy = policy
        self.db = db
        self.offline = offline
        self.on_positions_changed = on_positions_changed
        self.ib = IB()
        self.sim = DryRunSimulator(policy)
        self._reconnect_task: asyncio.Task[None] | None = None
        self._shutting_down = False
        self._last_disconnect_utc: datetime | None = None
        self._quote_cache: dict[str, tuple[float, float, datetime]] = {}
        self._qualified_cache: dict[str, int] = {}
        self._live_orders: dict[int, dict[str, Any]] = {}
        self._order_poll_interval_sec: float = 0.25

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def account(self) -> str:
        return self.policy.account.allowed_account

    @property
    def tws_connected(self) -> bool:
        return bool(self.ib.isConnected())

    @property
    def quote_source(self) -> str:
        if self.tws_connected:
            return "TWS_LIVE" if self.mode == "live" else "TWS_READONLY"
        return "DRY_RUN_STANDALONE"

    async def start(self) -> None:
        self._shutting_down = False
        if self.mode == "live":
            await self._connect_live_or_raise()
            self.ib.disconnectedEvent += self._handle_disconnect
            self.ib.positionEvent += self._handle_position_event
        else:
            if not self.offline:
                try:
                    await self.ib.connectAsync(
                        host=self.policy.tws.host,
                        port=self.policy.tws.port,
                        clientId=self.policy.tws.client_id,
                        timeout=self.policy.tws.connect_timeout_sec,
                        readonly=True,
                    )
                    self.ib.disconnectedEvent += self._handle_disconnect
                except Exception as exc:
                    self.db.append_audit(
                        "TWS_DRY_RUN_OFFLINE_FALLBACK",
                        "broker_hub",
                        None,
                        {"reason": str(exc)},
                    )

    async def stop(self) -> None:
        self._shutting_down = True
        if self._reconnect_task and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
        if self.ib.isConnected():
            self.ib.disconnect()

    async def _connect_live_or_raise(self) -> None:
        timeout = float(self.policy.tws.connect_timeout_sec)
        last_exc: BaseException | None = None
        for attempt in range(1, 4):
            print(
                f"[BrokerHub] Connecting to live TWS {self.policy.tws.host}:{self.policy.tws.port} "
                f"(clientId={self.policy.tws.client_id}, attempt {attempt}/3, timeout={timeout}s)...",
                flush=True,
            )
            if self.ib.isConnected():
                self.ib.disconnect()
            try:
                await self.ib.connectAsync(
                    host=self.policy.tws.host,
                    port=self.policy.tws.port,
                    clientId=self.policy.tws.client_id,
                    timeout=timeout,
                    readonly=False,
                )
                last_exc = None
                break
            except (TimeoutError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if self.ib.isConnected():
                    self.ib.disconnect()
                if attempt < 3:
                    await asyncio.sleep(2.0)
        if last_exc is not None:
            raise TimeoutError(
                f"Live TWS connectAsync timed out after 3 attempts (timeout={timeout}s each). "
                "Check TWS API responsiveness or increase tws.connect_timeout_sec in trading_policy.toml."
            ) from last_exc

        accounts = [a.strip().upper() for a in self.ib.managedAccounts()]
        if self.account not in accounts:
            self.ib.disconnect()
            raise RuntimeError(
                f"Account whitelist check failed: expected {self.account!r}, TWS returned {accounts!r}"
            )

    def _handle_disconnect(self) -> None:
        if self._shutting_down:
            return
        self._last_disconnect_utc = datetime.now(ET)
        self.db.append_audit("TWS_DISCONNECTED", "broker_hub", None, {"mode": self.mode})
        self.db.push_alert(
            "HIGH",
            "TWS_DISCONNECTED",
            f"TWS connection lost in {self.mode} mode; auto-reconnect active.",
            {"mode": self.mode},
        )
        if self._reconnect_task is None or self._reconnect_task.done():
            self._reconnect_task = asyncio.create_task(self._reconnect_loop())

    def _handle_position_event(self, _pos: Any) -> None:
        if self.on_positions_changed is not None and self.mode == "live":
            asyncio.create_task(self._sync_positions_callback())

    async def _sync_positions_callback(self) -> None:
        if self.on_positions_changed is None:
            return
        try:
            pos_map = await self.get_positions_map()
            await self.on_positions_changed(pos_map)
        except Exception as exc:
            self.db.append_audit("POSITION_SYNC_ERROR", "broker_hub", None, {"error": str(exc)})

    async def _reconnect_loop(self) -> None:
        delay = float(self.policy.tws.reconnect_base_sec)
        while not self._shutting_down and not self.ib.isConnected():
            try:
                if self.mode == "live":
                    await self._connect_live_or_raise()
                else:
                    await self.ib.connectAsync(
                        host=self.policy.tws.host,
                        port=self.policy.tws.port,
                        clientId=self.policy.tws.client_id,
                        timeout=self.policy.tws.connect_timeout_sec,
                        readonly=True,
                    )
                downtime_sec = (
                    (datetime.now(ET) - self._last_disconnect_utc).total_seconds()
                    if self._last_disconnect_utc
                    else 0.0
                )
                self.db.push_alert(
                    "INFO",
                    "TWS_RECONNECTED",
                    f"TWS reconnected after {downtime_sec:.1f}s.",
                    {"downtime_seconds": round(downtime_sec, 1)},
                )
                await self._sync_positions_callback()
                return
            except Exception as exc:
                self.db.append_audit("TWS_RECONNECT_RETRY", "broker_hub", None, {"error": str(exc), "delay": delay})
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, float(self.policy.tws.reconnect_max_sec))

    async def qualify_instrument(self, instrument: InstrumentSpec) -> InstrumentSpec:
        new_legs: list[ContractLeg] = []
        for leg in instrument.legs:
            key = leg.leg_key()
            if leg.con_id and leg.con_id > 0:
                new_legs.append(leg)
                continue
            if key in self._qualified_cache:
                new_legs.append(ContractLeg(**{**leg.to_dict(), "con_id": self._qualified_cache[key]}))
                continue

            if self.tws_connected:
                ib_c = build_ib_contract_for_leg(leg)
                qualified = await self.ib.qualifyContractsAsync(ib_c)
                if not qualified or not qualified[0].conId:
                    raise ValueError(f"Failed to qualify contract via TWS: {key}")
                cid = int(qualified[0].conId)
            else:
                if self.mode == "live":
                    raise RuntimeError("Live mode requires TWS connection to qualify contracts.")
                cid = _synthetic_con_id(leg)

            self._qualified_cache[key] = cid
            new_legs.append(ContractLeg(**{**leg.to_dict(), "con_id": cid}))
        return InstrumentSpec(
            kind=instrument.kind,
            symbol=instrument.symbol,
            legs=tuple(new_legs),
            strategy_tag=instrument.strategy_tag,
        )

    async def fetch_package_quote(self, instrument: InstrumentSpec) -> PackageQuote:
        # In dry-run, explicit /api/sim/quote overrides take precedence
        if self.mode == "dry-run" and (self.sim.has_override(instrument) or not self.tws_connected):
            return self.sim.build_package_quote(instrument)

        if not self.tws_connected:
            raise RuntimeError("TWS is not connected; live quotes unavailable.")

        inst_q = await self.qualify_instrument(instrument)
        contracts: list[Contract] = [build_ib_contract_for_leg(leg) for leg in inst_q.legs]
        has_stock_leg = any(leg.sec_type == "STK" for leg in inst_q.legs)
        spot_contract = Stock(inst_q.symbol, "SMART", "USD") if not has_stock_leg else None
        req_contracts = contracts + ([spot_contract] if spot_contract is not None else [])
        tickers = await self.ib.reqTickersAsync(*req_contracts)

        now_iso = utc_now_iso()
        lqs: dict[str, LegQuote] = {}
        for idx, leg in enumerate(inst_q.legs):
            t = tickers[idx]
            bid = float(getattr(t, "bid", 0.0) or 0.0)
            ask = float(getattr(t, "ask", 0.0) or 0.0)
            last = getattr(t, "last", None)
            mid = round(0.5 * (bid + ask), 4) if (bid > 0 and ask >= bid) else 0.0
            lqs[leg.leg_key()] = LegQuote(
                leg_key=leg.leg_key(),
                bid=bid,
                ask=ask,
                mid=mid,
                spread=round(ask - bid, 4) if (bid > 0 and ask >= bid) else 0.0,
                last=float(last) if (last is not None and math.isfinite(float(last)) and float(last) > 0) else None,
            )

        if spot_contract is not None:
            st = tickers[-1]
            s_bid = float(getattr(st, "bid", 0.0) or 0.0)
            s_ask = float(getattr(st, "ask", 0.0) or 0.0)
            s_last = float(getattr(st, "last", 0.0) or 0.0)
            spot = round(0.5 * (s_bid + s_ask), 4) if (s_bid > 0 and s_ask >= s_bid) else s_last
        else:
            stk_lq = lqs[inst_q.legs[0].leg_key()]
            spot = stk_lq.mid if stk_lq.mid > 0 else float(stk_lq.last or 0.0)

        return build_package_quote(
            inst_q,
            spot=spot,
            leg_quotes=lqs,
            quote_ts_utc=now_iso,
            age_seconds=0.0,
            source=self.quote_source,
        )

    async def what_if(
        self,
        *,
        instrument: InstrumentSpec,
        leg_actions: list[tuple[ContractLeg, str]],
        cash_effect: str,
        quantity: int,
        limit_price: float,
    ) -> dict[str, Any]:
        if self.mode == "dry-run":
            est_comm = self.sim.estimate_commission(leg_actions, quantity)
            mult = instrument.package_multiplier()
            return {
                "source": "DRY_RUN_ESTIMATE",
                "init_margin_change_usd": round(limit_price * quantity * mult, 2),
                "maint_margin_change_usd": round(limit_price * quantity * mult, 2),
                "commission_usd": est_comm,
            }

        if not self.tws_connected:
            raise RuntimeError("TWS not connected for live whatIfOrder.")

        inst_q = await self.qualify_instrument(instrument)
        if inst_q.kind == "BAG":
            eff_tuples = [(int(leg.con_id or 0), act, leg.ratio) for leg, act in leg_actions]
            contract, order = build_ib_bag_order(
                symbol=inst_q.symbol,
                leg_actions=eff_tuples,
                cash_effect=cash_effect,
                quantity=quantity,
                limit_price=limit_price,
                account=self.account,
            )
        else:
            leg, act = leg_actions[0]
            contract = build_ib_contract_for_leg(leg)
            order = LimitOrder(
                action=act,
                totalQuantity=int(quantity),
                lmtPrice=round(float(limit_price), 2),
                tif="DAY",
                outsideRth=False,
                account=self.account,
                transmit=True,
            )

        state = await self.ib.whatIfOrderAsync(contract, order)
        base_ccy, fx_to_base, usd_to_base = _usd_fx_from_account_values(self._account_value_rows())
        init_raw = _clean_ib_float(getattr(state, "initMarginChange", None))
        maint_raw = _clean_ib_float(getattr(state, "maintMarginChange", None))
        comm_raw = _clean_ib_float(getattr(state, "commission", None))
        comm_ccy = str(getattr(state, "commissionCurrency", "USD") or "USD").strip().upper()

        init_usd = round(init_raw / usd_to_base, 2) if init_raw is not None else None
        maint_usd = round(maint_raw / usd_to_base, 2) if maint_raw is not None else None
        if comm_raw is not None:
            if comm_ccy == "USD":
                comm_usd = round(comm_raw, 4)
            elif comm_ccy in fx_to_base:
                comm_usd = round(comm_raw * fx_to_base[comm_ccy] / usd_to_base, 4)
            else:
                comm_usd = round(comm_raw / usd_to_base, 4)
        else:
            comm_usd = None

        return {
            "source": "TWS_WHAT_IF",
            "init_margin_change_usd": init_usd,
            "maint_margin_change_usd": maint_usd,
            "commission_usd": comm_usd,
            "account_currency": base_ccy,
        }

    async def place_limit_order(
        self,
        *,
        instrument: InstrumentSpec,
        leg_actions: list[tuple[ContractLeg, str]],
        cash_effect: str,
        quantity: int,
        limit_price: float,
        pkg_quote: PackageQuote,
    ) -> dict[str, Any]:
        if self.mode == "dry-run":
            return self.sim.place_limit_order(
                instrument=instrument,
                leg_actions=leg_actions,
                cash_effect=cash_effect,
                quantity=quantity,
                limit_price=limit_price,
                pkg_quote=pkg_quote,
            )

        if not self.tws_connected:
            raise RuntimeError("Live TWS is disconnected; cannot place order.")

        inst_q = await self.qualify_instrument(instrument)
        if inst_q.kind == "BAG":
            eff_tuples = [(int(leg.con_id or 0), act, leg.ratio) for leg, act in leg_actions]
            contract, order = build_ib_bag_order(
                symbol=inst_q.symbol,
                leg_actions=eff_tuples,
                cash_effect=cash_effect,
                quantity=quantity,
                limit_price=limit_price,
                account=self.account,
            )
        else:
            leg, act = leg_actions[0]
            contract = build_ib_contract_for_leg(leg)
            order = LimitOrder(
                action=act,
                totalQuantity=int(quantity),
                lmtPrice=round(float(limit_price), 2),
                tif="DAY",
                outsideRth=False,
                account=self.account,
                transmit=True,
            )

        trade = self.ib.placeOrder(contract, order)
        order_id = int(trade.order.orderId)
        self._live_orders[order_id] = {
            "trade": trade,
            "leg_actions": list(leg_actions),
            "quantity": int(quantity),
            "instrument": inst_q,
        }
        for _ in range(8):
            await asyncio.sleep(self._order_poll_interval_sec)
            st_now = str(getattr(trade.orderStatus, "status", "") or "")
            if st_now in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                break

        snap = self._extract_trade_snapshot(order_id, trade)
        snap = await self._await_commission_if_missing(order_id, trade, snap)
        snap["_trade"] = trade
        return snap

    def _find_live_trade(self, order_id: int) -> Any | None:
        oid = int(order_id)
        tracked = self._live_orders.get(oid)
        if tracked is not None and tracked.get("trade") is not None:
            return tracked["trade"]
        trades_fn = getattr(self.ib, "trades", None)
        if callable(trades_fn):
            for tr in trades_fn():
                if int(getattr(getattr(tr, "order", None), "orderId", -1)) == oid:
                    return tr
        open_fn = getattr(self.ib, "openTrades", None)
        if callable(open_fn):
            for tr in open_fn():
                if int(getattr(getattr(tr, "order", None), "orderId", -1)) == oid:
                    return tr
        return None

    def _extract_trade_snapshot(self, order_id: int, trade: Any) -> dict[str, Any]:
        oid = int(order_id)
        os_obj = getattr(trade, "orderStatus", None)
        ord_obj = getattr(trade, "order", None)
        raw_st = str(getattr(os_obj, "status", "") or "")
        total_raw = _clean_ib_float(getattr(ord_obj, "totalQuantity", None))
        total_qty = int(round(total_raw)) if (total_raw is not None and total_raw > 0.0) else 0
        filled_raw = _clean_ib_float(getattr(os_obj, "filled", None))
        filled_qty = int(round(filled_raw)) if (filled_raw is not None and filled_raw > 0.0) else 0
        rem_raw = _clean_ib_float(getattr(os_obj, "remaining", None))
        remaining_qty = int(round(rem_raw)) if (rem_raw is not None and rem_raw >= 0.0) else max(0, total_qty - filled_qty)

        if raw_st == "Filled" or (total_qty > 0 and filled_qty >= total_qty):
            norm_st = "FILLED"
            filled_qty = max(filled_qty, total_qty)
            remaining_qty = 0
        elif raw_st in ("Submitted", "PreSubmitted", "PendingSubmit", "PendingCancel"):
            norm_st = "WORKING"
        else:
            norm_st = raw_st.upper() or "UNKNOWN"

        fill_price: float | None = None
        if norm_st == "FILLED" or filled_qty > 0:
            avg_fill = _clean_ib_float(getattr(os_obj, "avgFillPrice", None))
            if avg_fill is not None and abs(avg_fill) > 0.0:
                fill_price = round(abs(avg_fill), 4)
            else:
                fills_list = list(getattr(trade, "fills", []) or [])
                for f in fills_list:
                    sec = str(getattr(getattr(f, "contract", None), "secType", "") or "").upper()
                    ex = getattr(f, "execution", None)
                    if sec == "BAG" and ex is not None:
                        px = _clean_ib_float(getattr(ex, "avgPrice", None)) or _clean_ib_float(getattr(ex, "price", None))
                        if px is not None and abs(px) > 0.0:
                            fill_price = round(abs(px), 4)
                            break
                if fill_price is None and fills_list:
                    signed_net = 0.0
                    had_leg = False
                    for f in fills_list:
                        sec = str(getattr(getattr(f, "contract", None), "secType", "") or "").upper()
                        if sec == "BAG":
                            continue
                        ex = getattr(f, "execution", None)
                        if ex is None:
                            continue
                        px = _clean_ib_float(getattr(ex, "price", None))
                        sh = _clean_ib_float(getattr(ex, "shares", None))
                        side = str(getattr(ex, "side", "") or "").upper()
                        if px is None or sh is None or sh <= 0.0:
                            continue
                        if side in ("SLD", "SELL"):
                            signed_net += px * sh
                            had_leg = True
                        elif side in ("BOT", "BUY"):
                            signed_net -= px * sh
                            had_leg = True
                    if had_leg:
                        denom = max(1.0, float(filled_qty or total_qty or 1))
                        fill_price = round(abs(signed_net) / denom, 4)

        comm = 0.0
        seen_exec_ids: set[str] = set()
        for f in list(getattr(trade, "fills", []) or []):
            cr = getattr(f, "commissionReport", None)
            if cr is None:
                continue
            c_val = _clean_ib_float(getattr(cr, "commission", None))
            if c_val is None or c_val < 0.0 or c_val >= 1e9:
                continue
            ex_id = str(getattr(cr, "execId", "") or getattr(getattr(f, "execution", None), "execId", "") or "")
            if ex_id:
                if ex_id in seen_exec_ids:
                    continue
                seen_exec_ids.add(ex_id)
            comm += c_val

        commission_estimated = False
        if comm == 0.0 and (norm_st == "FILLED" or filled_qty > 0):
            tracked = self._live_orders.get(oid)
            if tracked and tracked.get("leg_actions"):
                comm = self.sim.estimate_commission(tracked["leg_actions"], filled_qty or int(tracked.get("quantity", 1)))
                commission_estimated = True

        lmt_raw = _clean_ib_float(getattr(ord_obj, "lmtPrice", None))
        return {
            "ok": True,
            "order_id": oid,
            "status": norm_st,
            "raw_status": raw_st,
            "filled_qty": filled_qty,
            "remaining_qty": remaining_qty,
            "fill_price": fill_price,
            "commission_usd": round(comm, 4),
            "commission_estimated": commission_estimated,
            "limit_price": round(lmt_raw, 4) if lmt_raw is not None else 0.0,
        }

    async def _await_commission_if_missing(
        self, order_id: int, trade: Any, snap: dict[str, Any], *, max_polls: int = 3, interval_sec: float = 0.1
    ) -> dict[str, Any]:
        if self.mode != "live":
            return snap
        if snap.get("status") != "FILLED" or not snap.get("commission_estimated"):
            return snap
        for _ in range(max_polls):
            await asyncio.sleep(interval_sec)
            snap = self._extract_trade_snapshot(order_id, trade)
            if not snap.get("commission_estimated"):
                break
        return snap

    async def get_order_status(self, order_id: int) -> dict[str, Any]:
        if self.mode == "dry-run":
            return self.sim.get_order_status(int(order_id))
        tr = self._find_live_trade(order_id)
        if tr is None:
            return {
                "ok": False,
                "order_id": int(order_id),
                "status": "NOT_FOUND",
                "error": f"TWS order {order_id} not found",
            }
        return self._extract_trade_snapshot(order_id, tr)

    async def wait_for_order_fill(
        self, order_id: int, timeout_sec: float, poll_interval_sec: float = 0.25
    ) -> dict[str, Any]:
        terminal = ("FILLED", "SIMULATED_FILLED", "CANCELLED", "APICANCELLED", "INACTIVE", "REJECTED", "NOT_FOUND")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(timeout_sec))
        snap = await self.get_order_status(order_id)
        while snap.get("status") not in terminal:
            rem = deadline - loop.time()
            if rem <= 0.0:
                break
            await asyncio.sleep(min(float(poll_interval_sec), rem))
            snap = await self.get_order_status(order_id)
        if self.mode == "live" and snap.get("status") == "FILLED" and snap.get("commission_estimated"):
            tr = self._find_live_trade(order_id)
            if tr is not None:
                snap = await self._await_commission_if_missing(order_id, tr, snap)
        return snap

    async def modify_limit_order(self, order_id: int, new_limit_price: float) -> dict[str, Any]:
        if self.mode == "dry-run":
            return self.sim.modify_limit_order(order_id, new_limit_price)
        oid = int(order_id)
        tr = self._find_live_trade(oid)
        if tr is None:
            return {
                "ok": False,
                "order_id": oid,
                "status": "NOT_FOUND",
                "error": f"TWS order {oid} not found",
            }
        pre_snap = self._extract_trade_snapshot(oid, tr)
        if pre_snap["status"] in ("FILLED", "CANCELLED", "APICANCELLED", "INACTIVE", "REJECTED"):
            return await self._await_commission_if_missing(oid, tr, pre_snap)

        tr.order.lmtPrice = round(float(new_limit_price), 2)
        mod_tr = self.ib.placeOrder(tr.contract, tr.order)
        if mod_tr is not None:
            tr = mod_tr
            if oid in self._live_orders:
                self._live_orders[oid]["trade"] = tr

        for _ in range(4):
            await asyncio.sleep(self._order_poll_interval_sec)
            st_now = str(getattr(tr.orderStatus, "status", "") or "")
            if st_now in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                break

        snap = self._extract_trade_snapshot(oid, tr)
        return await self._await_commission_if_missing(oid, tr, snap)

    async def cancel_order(self, order_id: int) -> bool:
        if self.mode == "dry-run":
            return self.sim.cancel_order(order_id)
        tr = self._find_live_trade(order_id)
        if tr is None:
            return False
        st_now = str(getattr(tr.orderStatus, "status", "") or "")
        if st_now in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
            return False
        self.ib.cancelOrder(tr.order)
        return True

    async def cancel_order_and_reconcile(self, order_id: int, wait_sec: float = 1.0) -> dict[str, Any]:
        snap = await self.get_order_status(order_id)
        terminal = ("FILLED", "SIMULATED_FILLED", "CANCELLED", "APICANCELLED", "INACTIVE", "REJECTED", "NOT_FOUND")
        if snap.get("status") in terminal:
            if self.mode == "live" and snap.get("status") == "FILLED" and snap.get("commission_estimated"):
                tr = self._find_live_trade(order_id)
                if tr is not None:
                    snap = await self._await_commission_if_missing(order_id, tr, snap)
            return snap
        await self.cancel_order(order_id)
        return await self.wait_for_order_fill(order_id, timeout_sec=wait_sec, poll_interval_sec=0.1)

    async def cancel_all_orders(self, symbol: str | None = None) -> int:
        if self.mode == "dry-run":
            return self.sim.cancel_all(symbol)
        if not self.tws_connected:
            return 0
        count = 0
        for tr in self.ib.openTrades():
            st = tr.orderStatus.status
            if st in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                continue
            if symbol is None or tr.contract.symbol == symbol.upper():
                self.ib.cancelOrder(tr.order)
                count += 1
        return count

    async def get_positions_map(self) -> dict[str, int]:
        if self.mode == "dry-run":
            return dict(self.sim.positions)
        if not self.tws_connected:
            return {}
        out: dict[str, int] = {}
        for pos in self.ib.positions():
            if getattr(pos, "account", "") != self.account:
                continue
            qty = int(round(float(pos.position)))
            if qty == 0:
                continue
            c = pos.contract
            if c.secType == "STK":
                key = f"{c.symbol.upper()}|STK"
            elif c.secType == "OPT":
                exp = str(c.lastTradeDateOrContractMonth).replace("-", "").strip()[:8]
                key = f"{c.symbol.upper()}|OPT|{exp}|{float(c.strike):g}|{c.right.upper()}"
            else:
                continue
            out[key] = out.get(key, 0) + qty
        return out

    def _account_value_rows(self) -> list[Any]:
        if not self.tws_connected:
            return []
        return [
            r
            for r in self.ib.accountValues(self.account)
            if not getattr(r, "account", "") or r.account == self.account
        ]

    async def get_account_summary(self) -> dict[str, Any]:
        if self.mode == "dry-run":
            return self.sim.account_summary()
        if not self.tws_connected:
            return {"NetLiquidation": None, "TotalCashValue": None, "AvailableFunds": None, "BuyingPower": None}

        rows = self._account_value_rows()
        base_ccy, fx_to_base, usd_to_base = _usd_fx_from_account_values(rows)
        grouped: dict[str, dict[str, float]] = {}
        target_tags = ("NetLiquidation", "TotalCashValue", "BuyingPower", "AvailableFunds", "UnrealizedPnL", "RealizedPnL")
        for r in rows:
            tag = str(getattr(r, "tag", "") or "")
            if tag not in target_tags:
                continue
            val = _clean_ib_float(getattr(r, "value", None))
            if val is None:
                continue
            ccy = str(getattr(r, "currency", "") or "").strip().upper() or base_ccy
            grouped.setdefault(tag, {})[ccy] = val

        out: dict[str, Any] = {
            "AccountCurrency": base_ccy,
            "USDExchangeRate": round(usd_to_base, 6),
        }
        for tag in target_tags:
            by_ccy = grouped.get(tag, {})
            if "BASE" in by_ccy:
                usd_val = by_ccy["BASE"] / usd_to_base
            elif base_ccy in by_ccy:
                usd_val = by_ccy[base_ccy] * fx_to_base.get(base_ccy, 1.0) / usd_to_base
            elif "USD" in by_ccy:
                usd_val = by_ccy["USD"]
            else:
                continue
            out[tag] = round(usd_val, 2)
        return out

    async def get_open_orders(self) -> list[dict[str, Any]]:
        if self.mode == "dry-run":
            return [
                {
                    "order_id": oid,
                    "symbol": o["symbol"],
                    "cash_effect": o["cash_effect"],
                    "quantity": o["quantity"],
                    "limit_price": o["limit_price"],
                    "status": o["status"],
                }
                for oid, o in self.sim.open_orders.items()
            ]
        if not self.tws_connected:
            return []
        return [
            {
                "order_id": int(tr.order.orderId),
                "symbol": tr.contract.symbol,
                "action": tr.order.action,
                "quantity": int(tr.order.totalQuantity),
                "limit_price": float(getattr(tr.order, "lmtPrice", 0.0) or 0.0),
                "status": tr.orderStatus.status,
            }
            for tr in self.ib.openTrades()
            if tr.orderStatus.status not in ("Filled", "Cancelled", "ApiCancelled", "Inactive")
        ]

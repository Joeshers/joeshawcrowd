"""Core domain models, package quote builder, and serialization helpers."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
BJT = ZoneInfo("Asia/Shanghai")
UTC = timezone.utc


def utc_now() -> datetime:
    return datetime.now(UTC)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def normalize_expiry_yyyymmdd(expiry: str | None) -> str | None:
    """Normalize 'YYYY-MM-DD' or 'YYYYMMDD' to 'YYYYMMDD'."""
    if expiry is None:
        return None
    cleaned = str(expiry).strip().replace("-", "")
    if not cleaned:
        return None
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"Invalid option expiry '{expiry}'. Expected YYYYMMDD or YYYY-MM-DD.")
    datetime.strptime(cleaned, "%Y%m%d")
    return cleaned


def expiry_to_iso_date(expiry: str) -> str:
    norm = normalize_expiry_yyyymmdd(expiry)
    assert norm is not None
    return f"{norm[0:4]}-{norm[4:6]}-{norm[6:8]}"


def _is_pos(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0.0


@dataclass
class ContractLeg:
    sec_type: str  # "STK" | "OPT"
    symbol: str
    expiry: str | None = None
    strike: float | None = None
    right: str | None = None  # "C" | "P" | None
    side: str = "BUY"  # "BUY" | "SELL" (leg sign inside strategy)
    ratio: int = 1
    con_id: int | None = None
    multiplier: float = 100.0

    def __post_init__(self) -> None:
        self.sec_type = str(self.sec_type).strip().upper()
        if self.sec_type not in ("STK", "OPT"):
            raise ValueError(f"Unsupported sec_type: {self.sec_type!r}")
        self.symbol = str(self.symbol).strip().upper()
        if not self.symbol:
            raise ValueError("Leg symbol cannot be empty.")
        self.side = str(self.side).strip().upper()
        if self.side not in ("BUY", "SELL"):
            raise ValueError(f"Leg side must be BUY or SELL, got {self.side!r}")
        self.ratio = int(self.ratio)
        if self.ratio <= 0:
            raise ValueError(f"Leg ratio must be > 0, got {self.ratio}")

        if self.sec_type == "STK":
            self.expiry = None
            self.strike = None
            self.right = None
            self.multiplier = 1.0
        else:
            self.expiry = normalize_expiry_yyyymmdd(self.expiry)
            if self.expiry is None:
                raise ValueError("Option leg requires expiry.")
            if self.strike is None or not _is_pos(float(self.strike)):
                raise ValueError(f"Option leg requires positive strike, got {self.strike!r}")
            self.strike = float(self.strike)
            right_up = str(self.right or "").strip().upper()
            if right_up in ("CALL", "C"):
                right_up = "C"
            elif right_up in ("PUT", "P"):
                right_up = "P"
            else:
                raise ValueError(f"Option leg right must be C or P, got {self.right!r}")
            self.right = right_up
            self.multiplier = 100.0

    def signed_weight(self) -> int:
        return self.ratio if self.side == "BUY" else -self.ratio

    def leg_key(self) -> str:
        """Unique contract key independent of BUY/SELL side."""
        if self.sec_type == "STK":
            return f"{self.symbol}|STK"
        assert self.strike is not None
        strike_str = f"{self.strike:g}"
        return f"{self.symbol}|OPT|{self.expiry}|{strike_str}|{self.right}"

    def strategy_leg_key(self) -> str:
        return f"{self.side}:{self.ratio}x{self.leg_key()}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContractLeg:
        return cls(
            sec_type=data["sec_type"],
            symbol=data["symbol"],
            expiry=data.get("expiry"),
            strike=data.get("strike"),
            right=data.get("right"),
            side=data.get("side", "BUY"),
            ratio=int(data.get("ratio", 1)),
            con_id=data.get("con_id"),
            multiplier=float(data.get("multiplier", 100.0 if str(data["sec_type"]).upper() == "OPT" else 1.0)),
        )


def _infer_strategy_tag(kind: str, legs: tuple[ContractLeg, ...]) -> str:
    if kind == "STK":
        return "STOCK"
    if kind == "OPT":
        return "SINGLE_OPT"
    if len(legs) == 2 and all(l.sec_type == "OPT" for l in legs):
        l0, l1 = legs[0], legs[1]
        if l0.side == l1.side == "BUY" and l0.right != l1.right and l0.expiry == l1.expiry:
            if abs((l0.strike or 0.0) - (l1.strike or 0.0)) < 1e-6:
                return "STRADDLE"
            return "STRANGLE"
        if l0.right == l1.right and l0.side != l1.side and l0.expiry == l1.expiry:
            buy_leg = l0 if l0.side == "BUY" else l1
            sell_leg = l1 if l0.side == "BUY" else l0
            if l0.right == "C":
                return "VERTICAL_DEBIT" if (buy_leg.strike or 0.0) < (sell_leg.strike or 0.0) else "VERTICAL_CREDIT"
            return "VERTICAL_DEBIT" if (buy_leg.strike or 0.0) > (sell_leg.strike or 0.0) else "VERTICAL_CREDIT"
    return "COMBO"


@dataclass
class InstrumentSpec:
    kind: str  # "STK" | "OPT" | "BAG"
    symbol: str
    legs: tuple[ContractLeg, ...]
    strategy_tag: str = ""

    def __post_init__(self) -> None:
        self.kind = str(self.kind).strip().upper()
        if self.kind not in ("STK", "OPT", "BAG"):
            raise ValueError(f"Unsupported instrument kind: {self.kind!r}")
        self.symbol = str(self.symbol).strip().upper()
        self.legs = tuple(self.legs)
        if self.kind in ("STK", "OPT") and len(self.legs) != 1:
            raise ValueError(f"{self.kind} instrument must have exactly 1 leg.")
        if self.kind == "BAG" and len(self.legs) != 2:
            raise ValueError("BAG instrument in V1 must have exactly 2 legs.")
        for leg in self.legs:
            if leg.symbol != self.symbol:
                raise ValueError(f"Mixed symbols in instrument: {self.symbol} vs {leg.symbol}")
        if not self.strategy_tag:
            self.strategy_tag = _infer_strategy_tag(self.kind, self.legs)

    def package_multiplier(self) -> float:
        return 1.0 if self.kind == "STK" else 100.0

    def canonical_key(self) -> str:
        parts = sorted(leg.strategy_leg_key() for leg in self.legs)
        return f"{self.kind}:{self.symbol}:" + "+".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "symbol": self.symbol,
            "strategy_tag": self.strategy_tag,
            "legs": [leg.to_dict() for leg in self.legs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstrumentSpec:
        legs = tuple(ContractLeg.from_dict(item) for item in data["legs"])
        return cls(
            kind=data["kind"],
            symbol=data["symbol"],
            legs=legs,
            strategy_tag=data.get("strategy_tag", ""),
        )


def build_instrument_from_payload(payload: dict[str, Any]) -> InstrumentSpec:
    """Build InstrumentSpec from flexible MCP/API arguments."""
    if "instrument" in payload and isinstance(payload["instrument"], dict):
        return InstrumentSpec.from_dict(payload["instrument"])

    symbol = str(payload.get("symbol", "")).strip().upper()
    if not symbol:
        raise ValueError("Missing 'symbol' in instrument payload.")

    raw_legs = payload.get("legs")
    if isinstance(raw_legs, list) and raw_legs:
        legs: list[ContractLeg] = []
        for idx, item in enumerate(raw_legs):
            leg_dict = dict(item)
            leg_dict.setdefault("symbol", symbol)
            if "sec_type" not in leg_dict:
                leg_dict["sec_type"] = "OPT" if (leg_dict.get("expiry") or leg_dict.get("strike") or leg_dict.get("right")) else "STK"
            legs.append(ContractLeg.from_dict(leg_dict))
        kind = str(payload.get("kind") or ("BAG" if len(legs) == 2 else legs[0].sec_type)).upper()
        return InstrumentSpec(kind=kind, symbol=symbol, legs=tuple(legs), strategy_tag=str(payload.get("strategy_tag", "")))

    sec_type = str(payload.get("sec_type") or ("OPT" if payload.get("strike") is not None else "STK")).upper()
    leg = ContractLeg(
        sec_type=sec_type,
        symbol=symbol,
        expiry=payload.get("expiry"),
        strike=payload.get("strike"),
        right=payload.get("right"),
        side=str(payload.get("side", "BUY")).upper(),
        ratio=int(payload.get("ratio", 1)),
        con_id=payload.get("con_id"),
    )
    return InstrumentSpec(kind=sec_type, symbol=symbol, legs=(leg,), strategy_tag=str(payload.get("strategy_tag", "")))


@dataclass
class LegQuote:
    leg_key: str
    bid: float
    ask: float
    mid: float
    spread: float
    last: float | None = None
    iv_hint: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LegQuote:
        return cls(**data)


@dataclass
class PackageQuote:
    instrument_key: str
    spot: float
    bid: float
    ask: float
    mid: float
    spread: float
    raw_signed_mid: float
    cash_nature: str  # "DEBIT" | "CREDIT"
    leg_quotes: dict[str, LegQuote]
    quote_ts_utc: str
    age_seconds: float
    source: str  # "TWS_LIVE" | "TWS_READONLY" | "DRY_RUN_STANDALONE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_key": self.instrument_key,
            "spot": self.spot,
            "bid": self.bid,
            "ask": self.ask,
            "mid": self.mid,
            "spread": self.spread,
            "raw_signed_mid": self.raw_signed_mid,
            "cash_nature": self.cash_nature,
            "leg_quotes": {k: v.to_dict() for k, v in self.leg_quotes.items()},
            "quote_ts_utc": self.quote_ts_utc,
            "age_seconds": self.age_seconds,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PackageQuote:
        return cls(
            instrument_key=data["instrument_key"],
            spot=float(data["spot"]),
            bid=float(data["bid"]),
            ask=float(data["ask"]),
            mid=float(data["mid"]),
            spread=float(data["spread"]),
            raw_signed_mid=float(data["raw_signed_mid"]),
            cash_nature=str(data["cash_nature"]),
            leg_quotes={k: LegQuote.from_dict(v) for k, v in data["leg_quotes"].items()},
            quote_ts_utc=str(data["quote_ts_utc"]),
            age_seconds=float(data["age_seconds"]),
            source=str(data["source"]),
        )


def build_package_quote(
    instrument: InstrumentSpec,
    spot: float,
    leg_quotes: dict[str, LegQuote],
    *,
    quote_ts_utc: str | None = None,
    age_seconds: float = 0.0,
    source: str = "DRY_RUN_STANDALONE",
) -> PackageQuote:
    """Aggregate per-leg quotes into positive-magnitude DEBIT or CREDIT PackageQuote."""
    natural_buy = 0.0
    natural_sell = 0.0
    raw_signed_mid = 0.0

    for leg in instrument.legs:
        lq = leg_quotes[leg.leg_key()]
        w = leg.signed_weight()
        raw_signed_mid += w * lq.mid
        if w > 0:
            natural_buy += w * lq.ask
            natural_sell += w * lq.bid
        else:
            natural_buy += w * lq.bid
            natural_sell += w * lq.ask

    if raw_signed_mid >= 0.0:
        cash_nature = "DEBIT"
        bid = round(natural_sell, 4)
        ask = round(natural_buy, 4)
    else:
        cash_nature = "CREDIT"
        bid = round(-natural_buy, 4)
        ask = round(-natural_sell, 4)

    mid = round(0.5 * (bid + ask), 4)
    spread = round(ask - bid, 4)
    return PackageQuote(
        instrument_key=instrument.canonical_key(),
        spot=float(spot),
        bid=bid,
        ask=ask,
        mid=mid,
        spread=spread,
        raw_signed_mid=round(raw_signed_mid, 4),
        cash_nature=cash_nature,
        leg_quotes=dict(leg_quotes),
        quote_ts_utc=quote_ts_utc or utc_now_iso(),
        age_seconds=float(age_seconds),
        source=source,
    )


@dataclass
class LegGreeks:
    leg_key: str
    sec_type: str
    signed_weight: int
    multiplier: float
    iv: float
    fair_value: float
    delta: float
    gamma: float
    theta_per_hour: float
    theta_per_day: float
    vega: float
    hours_to_expiry: float
    iv_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LegGreeks:
        return cls(**data)


@dataclass
class GreeksSnapshot:
    instrument_key: str
    spot: float
    rate: float
    dividend_yield: float
    model: str
    fair_value: float
    delta: float
    gamma: float
    theta_per_hour: float
    theta_per_day: float
    vega: float
    legs: list[LegGreeks]
    captured_at_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_key": self.instrument_key,
            "spot": self.spot,
            "rate": self.rate,
            "dividend_yield": self.dividend_yield,
            "model": self.model,
            "fair_value": self.fair_value,
            "delta": self.delta,
            "gamma": self.gamma,
            "theta_per_hour": self.theta_per_hour,
            "theta_per_day": self.theta_per_day,
            "vega": self.vega,
            "legs": [l.to_dict() for l in self.legs],
            "captured_at_utc": self.captured_at_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GreeksSnapshot:
        return cls(
            instrument_key=data["instrument_key"],
            spot=float(data["spot"]),
            rate=float(data["rate"]),
            dividend_yield=float(data["dividend_yield"]),
            model=str(data.get("model", "bsm")),
            fair_value=float(data["fair_value"]),
            delta=float(data["delta"]),
            gamma=float(data["gamma"]),
            theta_per_hour=float(data["theta_per_hour"]),
            theta_per_day=float(data["theta_per_day"]),
            vega=float(data["vega"]),
            legs=[LegGreeks.from_dict(x) for x in data["legs"]],
            captured_at_utc=str(data["captured_at_utc"]),
        )


@dataclass
class GuardConfig:
    guard_id: str
    trade_id: str
    account: str
    instrument: InstrumentSpec
    direction: str  # "LONG" | "SHORT_CREDIT"
    quantity: int
    stop_loss: float
    tier1_trigger: float | None = None
    tier1_floor: float | None = None
    tier2_trigger: float | None = None
    tier2_trail_pct: float = 0.10
    arm_confirm_ticks: int = 2
    exit_confirm_ticks: int = 3
    max_spread: float = 1.50
    time_stop_et: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "guard_id": self.guard_id,
            "trade_id": self.trade_id,
            "account": self.account,
            "instrument": self.instrument.to_dict(),
            "direction": self.direction,
            "quantity": self.quantity,
            "stop_loss": self.stop_loss,
            "tier1_trigger": self.tier1_trigger,
            "tier1_floor": self.tier1_floor,
            "tier2_trigger": self.tier2_trigger,
            "tier2_trail_pct": self.tier2_trail_pct,
            "arm_confirm_ticks": self.arm_confirm_ticks,
            "exit_confirm_ticks": self.exit_confirm_ticks,
            "max_spread": self.max_spread,
            "time_stop_et": self.time_stop_et,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardConfig:
        return cls(
            guard_id=data["guard_id"],
            trade_id=data["trade_id"],
            account=data["account"],
            instrument=InstrumentSpec.from_dict(data["instrument"]),
            direction=str(data.get("direction", "LONG")).upper(),
            quantity=int(data["quantity"]),
            stop_loss=float(data["stop_loss"]),
            tier1_trigger=float(data["tier1_trigger"]) if data.get("tier1_trigger") is not None else None,
            tier1_floor=float(data["tier1_floor"]) if data.get("tier1_floor") is not None else None,
            tier2_trigger=float(data["tier2_trigger"]) if data.get("tier2_trigger") is not None else None,
            tier2_trail_pct=float(data.get("tier2_trail_pct", 0.10)),
            arm_confirm_ticks=int(data.get("arm_confirm_ticks", 2)),
            exit_confirm_ticks=int(data.get("exit_confirm_ticks", 3)),
            max_spread=float(data.get("max_spread", 1.50)),
            time_stop_et=data.get("time_stop_et"),
        )


@dataclass
class GuardState:
    tier: int = 0
    initial_stop_loss: float = 0.0
    active_stop: float = 0.0
    peak_price: float | None = None
    trough_price: float | None = None
    last_valid_mid: float | None = None
    worst_seen_mid: float | None = None
    best_seen_mid: float | None = None
    tier1_streak: int = 0
    tier2_streak: int = 0
    exit_streak: int = 0
    paused: bool = False
    closed: bool = False
    exit_reason: str | None = None
    last_heartbeat_utc: str | None = None
    last_quote: dict[str, Any] | None = None
    execution_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardState:
        return cls(**data)


@dataclass
class OrderTicket:
    ticket_id: str
    mode: str  # "dry-run" | "live"
    account: str
    order_intent: str  # "OPEN" | "CLOSE"
    cash_effect: str  # "DEBIT" | "CREDIT"
    instrument: InstrumentSpec
    quantity: int
    limit_price: float
    staged_mid: float
    staged_bid: float
    staged_ask: float
    staged_spread: float
    staged_spot: float
    param_hash: str
    status: str  # STAGED | EXPIRED | CANCELLED | SUBMITTED | WORKING | FILLED | SIMULATED_FILLED | REJECTED
    created_at_utc: str
    expires_at_utc: str
    what_if: dict[str, Any] = field(default_factory=dict)
    soft_warnings: list[str] = field(default_factory=list)
    greeks_snapshot: dict[str, Any] | None = None
    guard_spec: dict[str, Any] | None = None
    thesis_note: str | None = None
    broker_order_id: int | None = None
    fill_price: float | None = None
    commission_usd: float | None = None
    slippage_usd: float | None = None
    trade_id: str | None = None
    error_reason: str | None = None

    def compute_hash(self) -> str:
        canonical = json.dumps(
            {
                "account": self.account,
                "mode": self.mode,
                "order_intent": self.order_intent,
                "instrument": self.instrument.canonical_key(),
                "quantity": self.quantity,
                "limit_price": round(self.limit_price, 4),
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "mode": self.mode,
            "account": self.account,
            "order_intent": self.order_intent,
            "cash_effect": self.cash_effect,
            "instrument": self.instrument.to_dict(),
            "quantity": self.quantity,
            "limit_price": self.limit_price,
            "staged_mid": self.staged_mid,
            "staged_bid": self.staged_bid,
            "staged_ask": self.staged_ask,
            "staged_spread": self.staged_spread,
            "staged_spot": self.staged_spot,
            "param_hash": self.param_hash,
            "status": self.status,
            "created_at_utc": self.created_at_utc,
            "expires_at_utc": self.expires_at_utc,
            "what_if": self.what_if,
            "soft_warnings": self.soft_warnings,
            "greeks_snapshot": self.greeks_snapshot,
            "guard_spec": self.guard_spec,
            "thesis_note": self.thesis_note,
            "broker_order_id": self.broker_order_id,
            "fill_price": self.fill_price,
            "commission_usd": self.commission_usd,
            "slippage_usd": self.slippage_usd,
            "trade_id": self.trade_id,
            "error_reason": self.error_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrderTicket:
        return cls(
            ticket_id=data["ticket_id"],
            mode=data["mode"],
            account=data["account"],
            order_intent=data["order_intent"],
            cash_effect=data["cash_effect"],
            instrument=InstrumentSpec.from_dict(data["instrument"]),
            quantity=int(data["quantity"]),
            limit_price=float(data["limit_price"]),
            staged_mid=float(data["staged_mid"]),
            staged_bid=float(data["staged_bid"]),
            staged_ask=float(data["staged_ask"]),
            staged_spread=float(data["staged_spread"]),
            staged_spot=float(data["staged_spot"]),
            param_hash=data["param_hash"],
            status=data["status"],
            created_at_utc=data["created_at_utc"],
            expires_at_utc=data["expires_at_utc"],
            what_if=dict(data.get("what_if") or {}),
            soft_warnings=list(data.get("soft_warnings") or []),
            greeks_snapshot=data.get("greeks_snapshot"),
            guard_spec=data.get("guard_spec"),
            thesis_note=data.get("thesis_note"),
            broker_order_id=data.get("broker_order_id"),
            fill_price=float(data["fill_price"]) if data.get("fill_price") is not None else None,
            commission_usd=float(data["commission_usd"]) if data.get("commission_usd") is not None else None,
            slippage_usd=float(data["slippage_usd"]) if data.get("slippage_usd") is not None else None,
            trade_id=data.get("trade_id"),
            error_reason=data.get("error_reason"),
        )

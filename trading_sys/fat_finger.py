"""Minimal deterministic fat-finger and naked-short gate (cannot be bypassed by MCP args)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from option_pricer import compute_time_to_expiry
from trading_sys.config import TradingPolicy
from trading_sys.models import (
    ET,
    ContractLeg,
    InstrumentSpec,
    PackageQuote,
    expiry_to_iso_date,
    utc_now,
)


@dataclass
class FatFingerResult:
    passed: bool
    hard_blocks: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)
    estimated_risk_usd: float = 0.0
    cash_effect: str = "DEBIT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "hard_blocks": list(self.hard_blocks),
            "soft_warnings": list(self.soft_warnings),
            "estimated_risk_usd": self.estimated_risk_usd,
            "cash_effect": self.cash_effect,
        }


def effective_trade_actions(instrument: InstrumentSpec, order_intent: str) -> list[tuple[ContractLeg, str]]:
    """Return effective (BUY/SELL) trade action per leg for OPEN or CLOSE."""
    intent = order_intent.strip().upper()
    out: list[tuple[ContractLeg, str]] = []
    for leg in instrument.legs:
        if intent == "OPEN":
            act = leg.side
        else:
            act = "SELL" if leg.side == "BUY" else "BUY"
        out.append((leg, act))
    return out


def effective_cash_effect(quote: PackageQuote, order_intent: str) -> str:
    intent = order_intent.strip().upper()
    if intent == "OPEN":
        return quote.cash_nature
    return "CREDIT" if quote.cash_nature == "DEBIT" else "DEBIT"


def _available_shares_for_covered_call(symbol: str, open_positions: dict[str, int]) -> int:
    held_shares = max(0, int(open_positions.get(f"{symbol}|STK", 0)))
    existing_short_call_contracts = 0
    prefix = f"{symbol}|OPT|"
    for k, qty in open_positions.items():
        if k.startswith(prefix) and k.endswith("|C") and qty < 0:
            existing_short_call_contracts += abs(int(qty))
    return max(0, held_shares - existing_short_call_contracts * 100)


def check_order_fat_finger(
    *,
    policy: TradingPolicy,
    account: str,
    instrument: InstrumentSpec,
    quote: PackageQuote,
    order_intent: str,
    quantity: int,
    limit_price: float,
    open_positions: dict[str, int],
    account_nlv: float | None = None,
    now_utc: datetime | None = None,
    require_con_id: bool = False,
) -> FatFingerResult:
    """Run non-overridable deterministic fat-finger and naked-short checks."""
    hard_blocks: list[str] = []
    soft_warnings: list[str] = []

    acct_up = str(account).strip().upper()
    if acct_up != policy.account.allowed_account:
        hard_blocks.append(
            f"ACCOUNT_MISMATCH: account={acct_up!r} != allowed={policy.account.allowed_account!r}"
        )

    intent = str(order_intent).strip().upper()
    if intent not in ("OPEN", "CLOSE"):
        hard_blocks.append(f"INVALID_INTENT: order_intent must be OPEN or CLOSE, got {order_intent!r}")

    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
        hard_blocks.append(f"INVALID_QUANTITY: quantity must be positive int, got {quantity!r}")

    if (
        isinstance(limit_price, bool)
        or not isinstance(limit_price, (int, float))
        or not math.isfinite(limit_price)
        or limit_price <= 0.0
    ):
        hard_blocks.append(f"INVALID_LIMIT_PRICE: limit_price must be finite > 0, got {limit_price!r}")

    if not (1 <= len(instrument.legs) <= 2):
        hard_blocks.append(f"INVALID_LEGS: V1 supports 1 or 2 legs, got {len(instrument.legs)}")
    elif len({leg.symbol for leg in instrument.legs}) != 1:
        hard_blocks.append("MIXED_SYMBOLS: all legs must share the same underlying symbol")

    if require_con_id:
        for leg in instrument.legs:
            if not leg.con_id or int(leg.con_id) <= 0:
                hard_blocks.append(f"MISSING_CON_ID: {leg.leg_key()} is not qualified")

    # Quote freshness SLA
    ref_now = now_utc or utc_now()
    try:
        q_dt = datetime.fromisoformat(quote.quote_ts_utc)
        computed_age = max(0.0, (ref_now - q_dt).total_seconds())
    except Exception:
        computed_age = float("inf")
    eff_age = max(float(quote.age_seconds), computed_age)
    if eff_age > policy.fat_finger.quote_sla_seconds:
        hard_blocks.append(
            f"STALE_QUOTE: quote age {eff_age:.2f}s exceeds SLA {policy.fat_finger.quote_sla_seconds:.2f}s"
        )

    # Quote validity & spread check
    for leg in instrument.legs:
        lq = quote.leg_quotes.get(leg.leg_key())
        if lq is None:
            hard_blocks.append(f"MISSING_LEG_QUOTE: missing quote for {leg.leg_key()}")
            continue
        if (
            not math.isfinite(lq.bid)
            or not math.isfinite(lq.ask)
            or lq.bid <= 0.0
            or lq.ask < lq.bid
        ):
            hard_blocks.append(
                f"INVALID_OR_CROSSED_QUOTE: {leg.leg_key()} bid={lq.bid}, ask={lq.ask}"
            )

    max_spread = (
        policy.fat_finger.max_combo_spread_usd
        if len(instrument.legs) == 2
        else policy.fat_finger.max_single_leg_spread_usd
    )
    if not math.isfinite(quote.spread) or quote.spread < 0.0 or quote.spread > max_spread + 1e-9:
        hard_blocks.append(
            f"SPREAD_TOO_WIDE: spread=${quote.spread:.4f} > limit=${max_spread:.4f}"
        )

    cash_effect = effective_cash_effect(quote, intent) if intent in ("OPEN", "CLOSE") else "DEBIT"
    pkg_mult = instrument.package_multiplier()
    qty_safe = quantity if isinstance(quantity, int) and quantity > 0 else 0
    px_safe = float(limit_price) if isinstance(limit_price, (int, float)) and math.isfinite(limit_price) else 0.0

    # Estimated single-order risk / notional
    if (
        intent == "OPEN"
        and cash_effect == "CREDIT"
        and len(instrument.legs) == 2
        and all(l.sec_type == "OPT" for l in instrument.legs)
        and instrument.legs[0].right == instrument.legs[1].right
        and instrument.legs[0].side != instrument.legs[1].side
    ):
        width = abs((instrument.legs[0].strike or 0.0) - (instrument.legs[1].strike or 0.0))
        risk_usd = max(0.0, width - px_safe) * qty_safe * 100.0
    else:
        risk_usd = px_safe * qty_safe * pkg_mult

    if risk_usd > policy.fat_finger.max_single_order_usd + 1e-9:
        hard_blocks.append(
            f"ORDER_CAP_EXCEEDED: risk=${risk_usd:.2f} > limit=${policy.fat_finger.max_single_order_usd:.2f}"
        )

    # Naked-short option block
    if policy.fat_finger.block_naked_short and intent in ("OPEN", "CLOSE") and qty_safe > 0:
        eff_legs = effective_trade_actions(instrument, intent)
        for idx, (leg, act) in enumerate(eff_legs):
            if leg.sec_type != "OPT" or act != "SELL":
                continue
            sell_qty = leg.ratio * qty_safe
            held_long_qty = max(0, int(open_positions.get(leg.leg_key(), 0)))
            net_new_short = max(0, sell_qty - held_long_qty)
            if net_new_short == 0:
                continue

            # Check 2: paired in 2-leg same-symbol same-right spread with long leg qty >= sell_qty and buy_expiry >= sell_expiry
            covered_by_spread = False
            if len(eff_legs) == 2:
                other_leg, other_act = eff_legs[1 - idx]
                if (
                    other_leg.sec_type == "OPT"
                    and other_leg.symbol == leg.symbol
                    and other_leg.right == leg.right
                    and other_act == "BUY"
                    and (other_leg.ratio * qty_safe) >= sell_qty
                    and (other_leg.expiry or "") >= (leg.expiry or "")
                ):
                    covered_by_spread = True
            if covered_by_spread:
                continue

            # Check 3: covered call on 1-leg short call
            if leg.right == "C" and len(eff_legs) == 1:
                avail_shares = _available_shares_for_covered_call(leg.symbol, open_positions)
                if avail_shares >= net_new_short * 100:
                    continue

            hard_blocks.append(
                f"NAKED_SHORT_BLOCKED: SELL {sell_qty} {leg.leg_key()} lacks closing long, defining spread leg, or covered shares"
            )

    # Soft warnings (non-blocking)
    if quote.mid > 0.0 and quote.spread / quote.mid > 0.10:
        soft_warnings.append(
            f"WIDE_RELATIVE_SPREAD: spread is {quote.spread / quote.mid * 100:.1f}% of package mid (${quote.mid:.2f})"
        )

    now_et = ref_now.astimezone(ET)
    for leg in instrument.legs:
        if leg.sec_type == "OPT" and leg.expiry:
            try:
                _, _, hrs, _ = compute_time_to_expiry(f"{expiry_to_iso_date(leg.expiry)} 16:00", now_et, tz="America/New_York")
                if 0.0 < hrs <= 24.0:
                    soft_warnings.append(f"PIN_GAMMA_RISK: {leg.leg_key()} expires in {hrs:.1f}h")
            except Exception:
                pass

    if account_nlv and account_nlv > 0 and risk_usd / account_nlv > 0.10:
        soft_warnings.append(
            f"HIGH_CONCENTRATION: estimated risk ${risk_usd:.2f} is {risk_usd / account_nlv * 100:.1f}% of NLV"
        )

    return FatFingerResult(
        passed=len(hard_blocks) == 0,
        hard_blocks=hard_blocks,
        soft_warnings=soft_warnings,
        estimated_risk_usd=round(risk_usd, 2),
        cash_effect=cash_effect,
    )

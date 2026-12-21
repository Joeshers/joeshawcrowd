"""ExecutionEngine: L0 inspection, L1 staging, L2 idempotent commit, and emergency liquidation."""

from __future__ import annotations

import asyncio
import math
import uuid
from datetime import datetime, timedelta
from typing import Any

from trading_sys.broker_hub import (
    BrokerHub,
    build_ib_bag_order,
    build_ib_contract_for_leg,
    plan_leg_fallback_order,
)
from trading_sys.config import TradingPolicy
from trading_sys.fat_finger import (
    check_order_fat_finger,
    effective_cash_effect,
    effective_trade_actions,
)
from trading_sys.guardian_manager import (
    GuardTickResult,
    GuardianManager,
    classify_guardian_revision,
)
from trading_sys.journal_db import JournalDB
from trading_sys.models import (
    ET,
    ContractLeg,
    GuardConfig,
    InstrumentSpec,
    OrderTicket,
    PackageQuote,
    build_instrument_from_payload,
    utc_now,
)
from trading_sys.quant_adapter import build_scenario_matrix, snapshot_greeks


class ExecutionEngine:
    """Coordinates L0 analysis, L1 staging, L2 commits, Guardian edits, and emergency exit."""

    def __init__(
        self,
        *,
        policy: TradingPolicy,
        db: JournalDB,
        broker: BrokerHub,
        guardian_manager: GuardianManager,
    ) -> None:
        self.policy = policy
        self.db = db
        self.broker = broker
        self.guardians = guardian_manager
        self._staged_guardians: dict[str, dict[str, Any]] = {}
        self._active_liquidations: set[str] = set()

    def _default_direction_for_stage(self, quote: PackageQuote, order_intent: str) -> str:
        if order_intent == "OPEN" and quote.cash_nature == "CREDIT":
            return "SHORT_CREDIT"
        return "LONG"

    async def inspect_contract(self, payload: dict[str, Any]) -> dict[str, Any]:
        inst = build_instrument_from_payload(payload)
        inst_q = await self.broker.qualify_instrument(inst)
        pq = await self.broker.fetch_package_quote(inst_q)
        sync_live = bool(payload.get("sync_market_data", False))
        model = str(payload.get("model", "bsm")).strip().lower()
        greeks = snapshot_greeks(inst_q, pq, model=model, sync_live=sync_live)
        return {
            "ok": True,
            "instrument": inst_q.to_dict(),
            "quote": pq.to_dict(),
            "greeks": greeks.to_dict(),
        }

    async def run_scenarios(self, payload: dict[str, Any]) -> dict[str, Any]:
        inst = build_instrument_from_payload(payload)
        inst_q = await self.broker.qualify_instrument(inst)
        pq = await self.broker.fetch_package_quote(inst_q)
        model = str(payload.get("model", "bsm")).strip().lower()
        greeks = snapshot_greeks(inst_q, pq, model=model)
        leg_ivs = {lg.leg_key: lg.iv for lg in greeks.legs}
        quantity = int(payload.get("quantity", 1))
        hours_ahead = float(payload.get("hours_ahead", 0.0))
        entry_cost = payload.get("entry_cost_per_pkg")
        if entry_cost is None:
            entry_cost = pq.mid
        direction = str(payload.get("direction") or ("SHORT_CREDIT" if pq.cash_nature == "CREDIT" else "LONG")).upper()
        matrix = build_scenario_matrix(
            inst_q,
            pq.spot,
            leg_ivs,
            hours_ahead=hours_ahead,
            quantity=quantity,
            entry_cost_per_pkg=float(entry_cost),
            direction=direction,
            model=model,
        )
        return {
            "ok": True,
            "instrument": inst_q.to_dict(),
            "quote": pq.to_dict(),
            "greeks": greeks.to_dict(),
            "matrix": matrix,
        }

    async def stage_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        account = str(payload.get("account") or self.broker.account).strip().upper()
        order_intent = str(payload.get("order_intent", "OPEN")).strip().upper()
        quantity = int(payload.get("quantity", 0))
        thesis_note = payload.get("thesis_note")
        guard_spec = payload.get("guard_spec")

        inst = build_instrument_from_payload(payload)
        inst_q = await self.broker.qualify_instrument(inst)
        pq = await self.broker.fetch_package_quote(inst_q)
        greeks = snapshot_greeks(inst_q, pq)

        raw_limit = payload.get("limit_price")
        limit_price = round(float(raw_limit), 2) if raw_limit is not None else round(float(pq.mid), 2)

        open_positions = await self.broker.get_positions_map()
        acct_summary = await self.broker.get_account_summary()
        nlv = acct_summary.get("NetLiquidation")
        nlv_float = float(nlv) if isinstance(nlv, (int, float)) else None

        ff = check_order_fat_finger(
            policy=self.policy,
            account=account,
            instrument=inst_q,
            quote=pq,
            order_intent=order_intent,
            quantity=quantity,
            limit_price=limit_price,
            open_positions=open_positions,
            account_nlv=nlv_float,
            require_con_id=True,
        )
        if not ff.passed:
            self.db.append_audit(
                "STAGE_ORDER_REJECTED",
                "execution_engine",
                None,
                {"hard_blocks": ff.hard_blocks, "instrument": inst_q.canonical_key(), "qty": quantity},
            )
            return {
                "ok": False,
                "error": "FAT_FINGER_BLOCKED",
                "hard_blocks": ff.hard_blocks,
                "soft_warnings": ff.soft_warnings,
                "quote": pq.to_dict(),
            }

        eff_legs = effective_trade_actions(inst_q, order_intent)
        what_if = await self.broker.what_if(
            instrument=inst_q,
            leg_actions=eff_legs,
            cash_effect=ff.cash_effect,
            quantity=quantity,
            limit_price=limit_price,
        )

        now = utc_now()
        expires = now + timedelta(seconds=float(self.policy.fat_finger.ticket_ttl_seconds))
        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        ticket = OrderTicket(
            ticket_id=ticket_id,
            mode=self.broker.mode,
            account=account,
            order_intent=order_intent,
            cash_effect=ff.cash_effect,
            instrument=inst_q,
            quantity=quantity,
            limit_price=limit_price,
            staged_mid=pq.mid,
            staged_bid=pq.bid,
            staged_ask=pq.ask,
            staged_spread=pq.spread,
            staged_spot=pq.spot,
            param_hash="",
            status="STAGED",
            created_at_utc=now.isoformat(),
            expires_at_utc=expires.isoformat(),
            what_if=what_if,
            soft_warnings=ff.soft_warnings,
            greeks_snapshot=greeks.to_dict(),
            guard_spec=dict(guard_spec) if isinstance(guard_spec, dict) else None,
            thesis_note=str(thesis_note) if thesis_note else None,
        )
        ticket.param_hash = ticket.compute_hash()
        self.db.save_ticket(ticket)
        self.db.append_audit(
            "ORDER_STAGED",
            "execution_engine",
            ticket_id,
            {"mode": self.broker.mode, "limit_price": limit_price, "risk_usd": ff.estimated_risk_usd},
        )
        return {
            "ok": True,
            "ticket": ticket.to_dict(),
            "estimated_risk_usd": ff.estimated_risk_usd,
            "pct_nlv": round(ff.estimated_risk_usd / nlv_float * 100.0, 2) if (nlv_float and nlv_float > 0) else None,
            "confirm_instruction": f"Reply with ticket_id '{ticket_id}' to execute via commit_order.",
        }

    def _confirm_matches(self, expected_id: str, confirm_code: str) -> bool:
        code = str(confirm_code or "").strip().upper()
        exp = expected_id.strip().upper()
        suffix = exp.split("-", 1)[-1] if "-" in exp else exp
        return bool(code) and (code == exp or code == suffix)

    async def commit_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        ticket_id = str(payload.get("ticket_id", "")).strip().upper()
        confirm_code = str(payload.get("confirm_code", "")).strip()
        action = str(payload.get("action", "SUBMIT")).strip().upper()

        ticket = self.db.get_ticket(ticket_id)
        if ticket is None:
            return {"ok": False, "error": "TICKET_NOT_FOUND", "ticket_id": ticket_id}

        if not self._confirm_matches(ticket.ticket_id, confirm_code):
            self.db.append_audit("COMMIT_BAD_CONFIRM", "execution_engine", ticket_id, {"confirm_code": confirm_code})
            return {"ok": False, "error": "CONFIRM_CODE_MISMATCH", "ticket_id": ticket_id}

        if action == "CANCEL_ORDER":
            if ticket.broker_order_id is None:
                if ticket.status == "STAGED":
                    ticket.status = "CANCELLED"
                    self.db.save_ticket(ticket)
                    return {"ok": True, "ticket": ticket.to_dict()}
                return {"ok": False, "error": "NO_BROKER_ORDER_ID"}
            cancelled = await self.broker.cancel_order(ticket.broker_order_id)
            if cancelled:
                ticket.status = "CANCELLED"
                self.db.save_ticket(ticket)
                self.db.append_audit("ORDER_CANCELLED", "execution_engine", ticket_id, {})
                return {"ok": True, "ticket": ticket.to_dict()}
            cur_st = await self.broker.get_order_status(ticket.broker_order_id)
            if cur_st.get("status") in ("FILLED", "SIMULATED_FILLED") and cur_st.get("fill_price") is not None:
                pq = await self.broker.fetch_package_quote(ticket.instrument)
                await self._on_ticket_filled(
                    ticket,
                    float(cur_st["fill_price"]),
                    float(cur_st.get("commission_usd", 0.0)),
                    pq,
                )
            return {"ok": False, "error": "CANCEL_FAILED_OR_ALREADY_FILLED", "ticket": ticket.to_dict()}

        if action == "MODIFY_LIMIT":
            if ticket.broker_order_id is None or ticket.status != "WORKING":
                return {"ok": False, "error": "TICKET_NOT_WORKING", "status": ticket.status}
            new_px = float(payload.get("new_limit_price", 0.0))
            if not math.isfinite(new_px) or new_px <= 0:
                return {"ok": False, "error": "INVALID_LIMIT_PRICE"}
            mod_res = await self.broker.modify_limit_order(ticket.broker_order_id, new_px)
            if not mod_res.get("ok"):
                return {"ok": False, "error": mod_res.get("error", "MODIFY_FAILED")}
            ticket.limit_price = round(new_px, 2)
            if mod_res.get("status") in ("FILLED", "SIMULATED_FILLED") and mod_res.get("fill_price") is not None:
                pq = await self.broker.fetch_package_quote(ticket.instrument)
                await self._on_ticket_filled(
                    ticket,
                    float(mod_res["fill_price"]),
                    float(mod_res.get("commission_usd", 0.0)),
                    pq,
                )
            else:
                self.db.save_ticket(ticket)
            return {"ok": True, "ticket": ticket.to_dict()}

        if action != "SUBMIT":
            return {"ok": False, "error": f"UNSUPPORTED_ACTION:{action}"}

        # Single-use idempotency gate
        if ticket.status != "STAGED":
            self.db.append_audit(
                "COMMIT_IDEMPOTENCY_REJECT", "execution_engine", ticket_id, {"status": ticket.status}
            )
            return {
                "ok": False,
                "error": "TICKET_ALREADY_CONSUMED",
                "status": ticket.status,
                "ticket_id": ticket_id,
            }

        # Mode lock check
        if ticket.mode != self.broker.mode:
            return {"ok": False, "error": "MODE_MISMATCH", "ticket_mode": ticket.mode, "daemon_mode": self.broker.mode}

        # TTL check
        now = utc_now()
        if now > datetime.fromisoformat(ticket.expires_at_utc):
            ticket.status = "EXPIRED"
            ticket.error_reason = "TICKET_EXPIRED"
            self.db.save_ticket(ticket)
            self.db.append_audit("COMMIT_EXPIRED", "execution_engine", ticket_id, {})
            return {"ok": False, "error": "TICKET_EXPIRED", "ticket_id": ticket_id}

        # Fresh quote & drift check
        live_pq = await self.broker.fetch_package_quote(ticket.instrument)
        drift = abs(live_pq.mid - ticket.staged_mid) / max(abs(ticket.staged_mid), 0.05)
        if drift > self.policy.fat_finger.max_commit_drift_pct:
            ticket.status = "EXPIRED"
            ticket.error_reason = f"QUOTE_DRIFT_EXCEEDED({drift:.1%})"
            self.db.save_ticket(ticket)
            self.db.append_audit(
                "COMMIT_DRIFT_REJECTED",
                "execution_engine",
                ticket_id,
                {"staged_mid": ticket.staged_mid, "live_mid": live_pq.mid, "drift": drift},
            )
            return {
                "ok": False,
                "error": "QUOTE_DRIFT_EXCEEDED",
                "staged_mid": ticket.staged_mid,
                "live_mid": live_pq.mid,
                "drift_pct": round(drift * 100.0, 2),
            }

        open_positions = await self.broker.get_positions_map()
        ff = check_order_fat_finger(
            policy=self.policy,
            account=ticket.account,
            instrument=ticket.instrument,
            quote=live_pq,
            order_intent=ticket.order_intent,
            quantity=ticket.quantity,
            limit_price=ticket.limit_price,
            open_positions=open_positions,
            require_con_id=True,
        )
        if not ff.passed:
            ticket.status = "REJECTED"
            ticket.error_reason = "; ".join(ff.hard_blocks)
            self.db.save_ticket(ticket)
            return {"ok": False, "error": "COMMIT_FAT_FINGER_BLOCKED", "hard_blocks": ff.hard_blocks}

        eff_legs = effective_trade_actions(ticket.instrument, ticket.order_intent)
        order_res = await self.broker.place_limit_order(
            instrument=ticket.instrument,
            leg_actions=eff_legs,
            cash_effect=ticket.cash_effect,
            quantity=ticket.quantity,
            limit_price=ticket.limit_price,
            pkg_quote=live_pq,
        )

        ticket.broker_order_id = int(order_res["order_id"])
        ticket.status = str(order_res["status"])
        self.db.save_ticket(ticket)
        self.db.append_audit(
            "ORDER_COMMITTED",
            "execution_engine",
            ticket_id,
            {"broker_order_id": ticket.broker_order_id, "status": ticket.status},
        )

        armed_guard: dict[str, Any] | None = None
        if ticket.status in ("FILLED", "SIMULATED_FILLED") and order_res.get("fill_price") is not None:
            armed_guard = await self._on_ticket_filled(
                ticket,
                float(order_res["fill_price"]),
                float(order_res["commission_usd"]),
                live_pq,
            )

        return {
            "ok": True,
            "ticket": ticket.to_dict(),
            "armed_guardian": armed_guard,
        }

    async def _on_ticket_filled(
        self,
        ticket: OrderTicket,
        fill_price: float,
        commission_usd: float,
        live_pq: PackageQuote,
    ) -> dict[str, Any] | None:
        mult = ticket.instrument.package_multiplier()
        if ticket.cash_effect == "DEBIT":
            slip = (ticket.staged_mid - fill_price) * ticket.quantity * mult
        else:
            slip = (fill_price - ticket.staged_mid) * ticket.quantity * mult

        ticket.fill_price = round(fill_price, 4)
        ticket.commission_usd = round(commission_usd, 4)
        ticket.slippage_usd = round(slip, 4)

        greeks_snap = snapshot_greeks(ticket.instrument, live_pq)
        armed_guard_dict: dict[str, Any] | None = None

        if ticket.order_intent == "OPEN":
            direction = "SHORT_CREDIT" if live_pq.cash_nature == "CREDIT" else "LONG"
            trade_id = self.db.open_or_add_trade(
                mode=self.broker.mode,
                account=ticket.account,
                instrument=ticket.instrument,
                direction=direction,
                quantity=ticket.quantity,
                fill_price=fill_price,
                staged_mid=ticket.staged_mid,
                commission_usd=commission_usd,
                entry_snapshot=greeks_snap,
                ticket_id=ticket.ticket_id,
                thesis_note=ticket.thesis_note,
            )
            ticket.trade_id = trade_id
            trade_row = self.db.get_trade(trade_id)
            total_open_qty = int(trade_row["remaining_qty"]) if trade_row else ticket.quantity
            if ticket.guard_spec:
                armed_guard_dict = self._arm_guardian_from_spec(
                    trade_id=trade_id,
                    account=ticket.account,
                    instrument=ticket.instrument,
                    direction=direction,
                    quantity=total_open_qty,
                    guard_spec=ticket.guard_spec,
                )
            else:
                existing_sm = self.guardians.get_by_trade_id(trade_id)
                if existing_sm is not None:
                    existing_sm.config.quantity = total_open_qty
                    self.guardians.register_or_update(existing_sm.config, is_update=True)
        else:
            open_trade = self.db.find_open_trade(
                mode=self.broker.mode,
                account=ticket.account,
                instrument_key=ticket.instrument.canonical_key(),
            )
            if open_trade is not None:
                ticket.trade_id = open_trade["trade_id"]
                updated_trade = self.db.record_partial_or_full_close(
                    trade_id=open_trade["trade_id"],
                    close_qty=min(ticket.quantity, open_trade["remaining_qty"]),
                    exit_fill_price=fill_price,
                    exit_ref_mid=live_pq.mid,
                    exit_commission_usd=commission_usd,
                    exit_snapshot=greeks_snap,
                    ticket_id=ticket.ticket_id,
                )
                sm = self.guardians.get_by_trade_id(open_trade["trade_id"])
                if sm is not None:
                    if updated_trade["remaining_qty"] <= 0:
                        self.guardians.mark_closed(sm.config.guard_id, "MANUAL_CLOSE")
                    else:
                        sm.config.quantity = updated_trade["remaining_qty"]
                        self.guardians.register_or_update(sm.config, is_update=True)

        self.db.save_ticket(ticket)
        self.db.push_alert(
            "INFO",
            "ORDER_FILLED",
            f"{ticket.order_intent} {ticket.quantity}x {ticket.instrument.symbol} ({ticket.instrument.strategy_tag}) filled @ ${fill_price:.2f}",
            {"ticket_id": ticket.ticket_id, "trade_id": ticket.trade_id, "fill_price": fill_price},
        )
        return armed_guard_dict

    def _arm_guardian_from_spec(
        self,
        *,
        trade_id: str,
        account: str,
        instrument: InstrumentSpec,
        direction: str,
        quantity: int,
        guard_spec: dict[str, Any],
    ) -> dict[str, Any]:
        existing = self.guardians.get_by_trade_id(trade_id)
        guard_id = existing.config.guard_id if existing else f"GRD-{uuid.uuid4().hex[:6].upper()}"
        cfg = GuardConfig(
            guard_id=guard_id,
            trade_id=trade_id,
            account=account,
            instrument=instrument,
            direction=direction,
            quantity=quantity,
            stop_loss=float(guard_spec["stop_loss"]),
            tier1_trigger=float(guard_spec["tier1_trigger"]) if guard_spec.get("tier1_trigger") is not None else None,
            tier1_floor=float(guard_spec["tier1_floor"]) if guard_spec.get("tier1_floor") is not None else None,
            tier2_trigger=float(guard_spec["tier2_trigger"]) if guard_spec.get("tier2_trigger") is not None else None,
            tier2_trail_pct=float(guard_spec.get("tier2_trail_pct", 0.10)),
            arm_confirm_ticks=int(guard_spec.get("arm_confirm_ticks", self.policy.guardian.arm_confirm_ticks)),
            exit_confirm_ticks=int(guard_spec.get("exit_confirm_ticks", self.policy.guardian.exit_confirm_ticks)),
            max_spread=float(guard_spec.get("max_spread", self.policy.fat_finger.max_combo_spread_usd)),
            time_stop_et=guard_spec.get("time_stop_et"),
        )
        sm = self.guardians.register_or_update(cfg, is_update=existing is not None)
        return {"guard_id": sm.config.guard_id, "config": sm.config.to_dict(), "state": sm.state.to_dict()}

    def _validate_guard_config(self, cfg: GuardConfig) -> str | None:
        if not math.isfinite(cfg.stop_loss) or cfg.stop_loss <= 0:
            return "stop_loss must be > 0"
        if cfg.direction == "LONG":
            if cfg.tier1_trigger is not None and cfg.tier1_floor is not None:
                if cfg.tier1_floor < cfg.stop_loss - 1e-9 or cfg.tier1_floor > cfg.tier1_trigger + 1e-9:
                    return "For LONG: tier1_floor must satisfy stop_loss <= tier1_floor <= tier1_trigger"
        else:
            if cfg.tier1_trigger is not None and cfg.tier1_floor is not None:
                if cfg.tier1_floor > cfg.stop_loss + 1e-9 or cfg.tier1_floor < cfg.tier1_trigger - 1e-9:
                    return "For SHORT_CREDIT: tier1_floor must satisfy tier1_trigger <= tier1_floor <= stop_loss"
        return None

    async def stage_guardian(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "UPSERT")).strip().upper()
        trade_id = payload.get("trade_id")
        guard_id = payload.get("guard_id")

        existing = None
        if guard_id:
            existing = self.guardians.get(str(guard_id).strip().upper())
        elif trade_id:
            existing = self.guardians.get_by_trade_id(str(trade_id).strip().upper())

        if action in ("PAUSE", "RESUME"):
            if existing is None:
                return {"ok": False, "error": "GUARDIAN_NOT_FOUND"}
            staged_id = f"GTK-{uuid.uuid4().hex[:6].upper()}"
            self._staged_guardians[staged_id] = {
                "guard_ticket_id": staged_id,
                "action": action,
                "guard_id": existing.config.guard_id,
                "trade_id": existing.config.trade_id,
                "expires_at_utc": (utc_now() + timedelta(seconds=60.0)).isoformat(),
                "consumed": False,
            }
            return {"ok": True, "staged_guardian": self._staged_guardians[staged_id]}

        trade = self.db.get_trade(str(trade_id or (existing.config.trade_id if existing else "")).strip().upper())
        if trade is None or trade["status"] != "OPEN":
            return {"ok": False, "error": "OPEN_TRADE_NOT_FOUND"}

        inst = InstrumentSpec.from_dict(trade["instrument"])
        pq = await self.broker.fetch_package_quote(inst)
        mult = inst.package_multiplier()
        if trade["direction"] == "SHORT_CREDIT":
            floating_pnl = round((trade["avg_entry_fill"] - pq.mid) * trade["remaining_qty"] * mult, 2)
        else:
            floating_pnl = round((pq.mid - trade["avg_entry_fill"]) * trade["remaining_qty"] * mult, 2)

        old_cfg = existing.config if existing else None
        gid = old_cfg.guard_id if old_cfg else f"GRD-{uuid.uuid4().hex[:6].upper()}"
        new_cfg = GuardConfig(
            guard_id=gid,
            trade_id=trade["trade_id"],
            account=trade["account"],
            instrument=inst,
            direction=trade["direction"],
            quantity=int(trade["remaining_qty"]),
            stop_loss=float(payload.get("stop_loss", old_cfg.stop_loss if old_cfg else 0.0)),
            tier1_trigger=(
                float(payload["tier1_trigger"])
                if "tier1_trigger" in payload and payload["tier1_trigger"] is not None
                else (None if "tier1_trigger" in payload else (old_cfg.tier1_trigger if old_cfg else None))
            ),
            tier1_floor=(
                float(payload["tier1_floor"])
                if "tier1_floor" in payload and payload["tier1_floor"] is not None
                else (None if "tier1_floor" in payload else (old_cfg.tier1_floor if old_cfg else None))
            ),
            tier2_trigger=(
                float(payload["tier2_trigger"])
                if "tier2_trigger" in payload and payload["tier2_trigger"] is not None
                else (None if "tier2_trigger" in payload else (old_cfg.tier2_trigger if old_cfg else None))
            ),
            tier2_trail_pct=float(payload.get("tier2_trail_pct", old_cfg.tier2_trail_pct if old_cfg else 0.10)),
            arm_confirm_ticks=int(
                payload.get("arm_confirm_ticks", old_cfg.arm_confirm_ticks if old_cfg else self.policy.guardian.arm_confirm_ticks)
            ),
            exit_confirm_ticks=int(
                payload.get("exit_confirm_ticks", old_cfg.exit_confirm_ticks if old_cfg else self.policy.guardian.exit_confirm_ticks)
            ),
            max_spread=float(payload.get("max_spread", old_cfg.max_spread if old_cfg else self.policy.fat_finger.max_combo_spread_usd)),
            time_stop_et=(
                payload["time_stop_et"]
                if "time_stop_et" in payload
                else (old_cfg.time_stop_et if old_cfg else None)
            ),
        )
        err = self._validate_guard_config(new_cfg)
        if err:
            return {"ok": False, "error": f"INVALID_GUARD_CONFIG:{err}"}

        classification = classify_guardian_revision(old_cfg, new_cfg) if old_cfg else "NEW_GUARDIAN"
        staged_id = f"GTK-{uuid.uuid4().hex[:6].upper()}"
        warning = None
        if classification == "DISCIPLINE_LOOSEN":
            warning = (
                f"DISCIPLINE_LOOSEN WARNING: stop moves from {old_cfg.stop_loss} -> {new_cfg.stop_loss} "  # type: ignore[union-attr]
                f"(current_mid={pq.mid:.2f}, floating_pnl=${floating_pnl:+.2f})"
            )

        staged = {
            "guard_ticket_id": staged_id,
            "action": "UPSERT",
            "guard_id": gid,
            "trade_id": trade["trade_id"],
            "classification": classification,
            "discipline_warning": warning,
            "current_mid": pq.mid,
            "floating_pnl_usd": floating_pnl,
            "old_config": old_cfg.to_dict() if old_cfg else None,
            "new_config": new_cfg.to_dict(),
            "note": payload.get("note"),
            "expires_at_utc": (utc_now() + timedelta(seconds=60.0)).isoformat(),
            "consumed": False,
        }
        self._staged_guardians[staged_id] = staged
        return {"ok": True, "staged_guardian": staged}

    async def commit_guardian(self, payload: dict[str, Any]) -> dict[str, Any]:
        gt_id = str(payload.get("guard_ticket_id", "")).strip().upper()
        confirm_code = str(payload.get("confirm_code", "")).strip()
        staged = self._staged_guardians.get(gt_id)
        if not staged:
            return {"ok": False, "error": "GUARD_TICKET_NOT_FOUND"}
        if not self._confirm_matches(gt_id, confirm_code):
            return {"ok": False, "error": "CONFIRM_CODE_MISMATCH"}
        if staged["consumed"]:
            return {"ok": False, "error": "GUARD_TICKET_ALREADY_CONSUMED"}
        if utc_now() > datetime.fromisoformat(staged["expires_at_utc"]):
            return {"ok": False, "error": "GUARD_TICKET_EXPIRED"}

        staged["consumed"] = True
        act = staged["action"]
        if act in ("PAUSE", "RESUME"):
            sm = self.guardians.get(staged["guard_id"])
            if sm is None:
                return {"ok": False, "error": "GUARDIAN_NOT_FOUND"}
            sm.state.paused = (act == "PAUSE")
            self.db.save_guardian(
                sm.config, sm.state, mode=self.broker.mode, status="PAUSED" if sm.state.paused else "ACTIVE"
            )
            return {"ok": True, "guard_id": sm.config.guard_id, "paused": sm.state.paused}

        new_cfg = GuardConfig.from_dict(staged["new_config"])
        is_edit = staged["old_config"] is not None
        sm = self.guardians.register_or_update(new_cfg, is_update=is_edit)
        if is_edit:
            old_cfg = GuardConfig.from_dict(staged["old_config"])
            self.db.record_guardian_revision(
                guard_id=new_cfg.guard_id,
                trade_id=new_cfg.trade_id,
                classification=staged["classification"],
                old_config=old_cfg,
                new_config=new_cfg,
                current_mid=staged["current_mid"],
                floating_pnl_usd=staged["floating_pnl_usd"],
                note=staged.get("note"),
            )
            if staged["classification"] == "DISCIPLINE_LOOSEN":
                self.db.push_alert(
                    "WARN",
                    "DISCIPLINE_LOOSEN",
                    staged["discipline_warning"] or "Guardian stop loosened.",
                    {"guard_id": new_cfg.guard_id, "trade_id": new_cfg.trade_id},
                )
        return {
            "ok": True,
            "classification": staged["classification"],
            "guardian": {"config": sm.config.to_dict(), "state": sm.state.to_dict()},
        }

    async def on_guardian_exit_triggered(self, config: GuardConfig, tick_res: GuardTickResult) -> None:
        await self.execute_emergency_exit(config.trade_id, reason=tick_res.reason or "GUARDIAN_EXIT")

    async def on_external_guardian_close(self, trade_id: str, guard_id: str) -> None:
        trade = self.db.get_trade(trade_id)
        if trade and trade["status"] == "OPEN":
            inst = InstrumentSpec.from_dict(trade["instrument"])
            pq = await self.broker.fetch_package_quote(inst)
            snap = snapshot_greeks(inst, pq)
            self.db.record_partial_or_full_close(
                trade_id=trade_id,
                close_qty=trade["remaining_qty"],
                exit_fill_price=pq.mid,
                exit_ref_mid=pq.mid,
                exit_commission_usd=0.0,
                exit_snapshot=snap,
            )

    async def _run_stepped_limit_order(
        self,
        *,
        instrument: InstrumentSpec,
        leg_actions: list[tuple[ContractLeg, str]],
        cash_effect: str,
        quantity: int,
        steps: list[float],
        pkg_quote: PackageQuote,
        step_wait_sec: float,
    ) -> dict[str, Any]:
        """Submit a stepped limit order, polling after every step and reconciling on cancel."""
        terminal = ("FILLED", "SIMULATED_FILLED", "CANCELLED", "APICANCELLED", "INACTIVE", "REJECTED")
        cur_order_id: int | None = None
        last_res: dict[str, Any] = {
            "status": "UNSUBMITTED",
            "filled_qty": 0,
            "fill_price": None,
            "commission_usd": 0.0,
        }
        for step_idx, lmt in enumerate(steps):
            px = max(0.01, round(float(lmt), 2))
            if step_idx == 0:
                res = await self.broker.place_limit_order(
                    instrument=instrument,
                    leg_actions=leg_actions,
                    cash_effect=cash_effect,
                    quantity=quantity,
                    limit_price=px,
                    pkg_quote=pkg_quote,
                )
                cur_order_id = int(res["order_id"])
            else:
                assert cur_order_id is not None
                res = await self.broker.modify_limit_order(cur_order_id, px)
                if not res.get("ok", True) and res.get("status") == "NOT_FOUND":
                    res = await self.broker.get_order_status(cur_order_id)
                    last_res = res
                    break
            last_res = res
            if res.get("status") in terminal:
                break
            assert cur_order_id is not None
            waited = await self.broker.wait_for_order_fill(cur_order_id, timeout_sec=step_wait_sec)
            last_res = waited
            if waited.get("status") in terminal:
                break

        if cur_order_id is not None and last_res.get("status") not in terminal:
            last_res = await self.broker.cancel_order_and_reconcile(cur_order_id)

        st = str(last_res.get("status", "UNKNOWN"))
        filled_qty = int(last_res.get("filled_qty") or (quantity if st in ("FILLED", "SIMULATED_FILLED") else 0))
        fill_px = float(last_res["fill_price"]) if last_res.get("fill_price") is not None else None
        comm = float(last_res.get("commission_usd") or 0.0)
        return {
            "order_id": cur_order_id,
            "status": st,
            "filled_qty": filled_qty,
            "fill_price": fill_px,
            "commission_usd": comm,
        }

    async def execute_emergency_exit(self, target_id: str, reason: str = "MANUAL_EMERGENCY_FLATTEN") -> dict[str, Any]:
        """Cancel open orders and liquidate position via BAG step-down + short-first leg fallback."""
        sm = self.guardians.get(target_id) or self.guardians.get_by_trade_id(target_id)
        trade = self.db.get_trade(sm.config.trade_id if sm else target_id)
        if trade is None:
            return {"ok": False, "error": f"No trade/guardian found for {target_id}"}
        if trade["status"] == "CLOSED":
            return {"ok": False, "error": "TRADE_ALREADY_CLOSED", "trade_id": trade["trade_id"]}

        trade_id = trade["trade_id"]
        if trade_id in self._active_liquidations:
            return {"ok": False, "error": "EXIT_ALREADY_IN_PROGRESS", "trade_id": trade_id}

        self._active_liquidations.add(trade_id)
        try:
            inst = InstrumentSpec.from_dict(trade["instrument"])
            inst_q = await self.broker.qualify_instrument(inst)
            await self.broker.cancel_all_orders(inst_q.symbol)

            pos_map = await self.broker.get_positions_map()
            pq = await self.broker.fetch_package_quote(inst_q)
            exit_ref_mid = pq.mid

            # Determine actual open qty per leg matching this trade
            eff_close_legs = effective_trade_actions(inst_q, "CLOSE")
            leg_open_counts: list[tuple[ContractLeg, str, int]] = []
            for leg, close_act in eff_close_legs:
                held = int(pos_map.get(leg.leg_key(), 0))
                if close_act == "SELL" and held > 0:
                    leg_open_counts.append((leg, "SELL", min(held, trade["remaining_qty"] * leg.ratio)))
                elif close_act == "BUY" and held < 0:
                    leg_open_counts.append((leg, "BUY", min(abs(held), trade["remaining_qty"] * leg.ratio)))

            if not leg_open_counts:
                return {"ok": False, "error": "NO_MATCHING_LIVE_POSITION", "trade_id": trade_id}

            bag_wait = 0.05 if self.broker.mode == "dry-run" else float(self.policy.execution.bag_step_wait_sec)
            leg_wait = 0.05 if self.broker.mode == "dry-run" else float(self.policy.execution.leg_step_wait_sec)

            total_comm = 0.0
            bag_filled_qty = 0
            bag_fill_price: float | None = None
            target_pkgs = int(trade["remaining_qty"])
            skipped_dust: list[str] = []
            leg_fills: list[dict[str, Any]] = []

            # Path A: Balanced 2-leg BAG liquidation
            if inst_q.kind == "BAG" and len(leg_open_counts) == 2:
                pkg_counts = [qty // leg.ratio for leg, _, qty in leg_open_counts]
                if pkg_counts[0] > 0 and pkg_counts[0] == pkg_counts[1]:
                    long_bids_ok = all(
                        pq.leg_quotes[leg.leg_key()].bid >= 0.30
                        for leg, act, _ in leg_open_counts
                        if act == "SELL"
                    )
                    if long_bids_ok:
                        exit_cash_effect = effective_cash_effect(pq, "CLOSE")
                        pkg_qty = pkg_counts[0]
                        target_pkgs = pkg_qty
                        worst = pq.bid if exit_cash_effect == "CREDIT" else pq.ask
                        steps = [
                            round(pq.mid, 2),
                            round(0.5 * (pq.mid + worst), 2),
                            round(worst, 2),
                            round(max(0.01, worst - 0.05) if exit_cash_effect == "CREDIT" else worst + 0.05, 2),
                        ]
                        bag_out = await self._run_stepped_limit_order(
                            instrument=inst_q,
                            leg_actions=[(leg, act) for leg, act, _ in leg_open_counts],
                            cash_effect=exit_cash_effect,
                            quantity=pkg_qty,
                            steps=steps,
                            pkg_quote=pq,
                            step_wait_sec=bag_wait,
                        )
                        if bag_out["filled_qty"] > 0 and bag_out["fill_price"] is not None:
                            bag_filled_qty = int(bag_out["filled_qty"])
                            bag_fill_price = float(bag_out["fill_price"])
                            total_comm += float(bag_out["commission_usd"])

            # Path B: Leg-by-leg fallback when BAG did not fill completely (SHORT BUY-to-close FIRST; dust skip ONLY on LONG)
            if bag_filled_qty < target_pkgs:
                pos_now = await self.broker.get_positions_map()
                pq_now = await self.broker.fetch_package_quote(inst_q)
                rem_pkgs_allowed = max(0, int(trade["remaining_qty"]) - bag_filled_qty)
                rem_items: list[dict[str, Any]] = []
                for leg, close_act in eff_close_legs:
                    held = int(pos_now.get(leg.leg_key(), 0))
                    qty_to_close = (
                        min(held, rem_pkgs_allowed * leg.ratio)
                        if (close_act == "SELL" and held > 0)
                        else (min(abs(held), rem_pkgs_allowed * leg.ratio) if (close_act == "BUY" and held < 0) else 0)
                    )
                    if qty_to_close <= 0:
                        continue
                    lq = pq_now.leg_quotes[leg.leg_key()]
                    rem_items.append(
                        {
                            "leg": leg,
                            "close_action": close_act,
                            "qty": qty_to_close,
                            "bid": lq.bid,
                            "ask": lq.ask,
                            "mid": lq.mid,
                        }
                    )
                ordered, skipped_dust = plan_leg_fallback_order(
                    rem_items, dust_bid_threshold_usd=self.policy.execution.dust_bid_threshold_usd
                )
                for item in ordered:
                    leg = item["leg"]
                    close_act = item["close_action"]
                    qty_l = item["qty"]
                    single_inst = InstrumentSpec(kind=leg.sec_type, symbol=leg.symbol, legs=(leg,))
                    single_pq = await self.broker.fetch_package_quote(single_inst)
                    single_cash = "CREDIT" if close_act == "SELL" else "DEBIT"
                    worst_l = item["bid"] if close_act == "SELL" else item["ask"]
                    l_steps = [
                        round(item["mid"], 2),
                        round(0.5 * (item["mid"] + worst_l), 2),
                        round(worst_l, 2),
                        round(max(0.01, worst_l - 0.05) if close_act == "SELL" else worst_l + 0.05, 2),
                    ]
                    leg_out = await self._run_stepped_limit_order(
                        instrument=single_inst,
                        leg_actions=[(leg, close_act)],
                        cash_effect=single_cash,
                        quantity=qty_l,
                        steps=l_steps,
                        pkg_quote=single_pq,
                        step_wait_sec=leg_wait,
                    )
                    if leg_out["filled_qty"] > 0 and leg_out["fill_price"] is not None:
                        total_comm += float(leg_out["commission_usd"])
                        leg_fills.append(
                            {
                                "leg_key": leg.leg_key(),
                                "close_action": close_act,
                                "qty": int(leg_out["filled_qty"]),
                                "fill_price": float(leg_out["fill_price"]),
                                "commission_usd": float(leg_out["commission_usd"]),
                            }
                        )

            # Reconcile actual remaining broker position before finalizing trade & guardian accounting
            pos_after = await self.broker.get_positions_map()
            still_open: dict[str, int] = {}
            for leg, close_act in eff_close_legs:
                held = int(pos_after.get(leg.leg_key(), 0))
                if (close_act == "SELL" and held > 0) or (close_act == "BUY" and held < 0):
                    still_open[leg.leg_key()] = held
            skipped_dust_keys = {s.split(" ", 1)[0] for s in skipped_dust}
            unskipped_still_open = {k: v for k, v in still_open.items() if k not in skipped_dust_keys}

            pq_after = await self.broker.fetch_package_quote(inst_q)
            fill_price_estimated = False

            if bag_filled_qty == 0 and not leg_fills and not skipped_dust:
                if unskipped_still_open:
                    fail_summary = {
                        "status": "OPEN",
                        "reason": reason,
                        "bag_filled_qty": 0,
                        "leg_fills": [],
                        "skipped_dust": [],
                        "remaining_positions": unskipped_still_open,
                    }
                    self.db.append_audit("EMERGENCY_EXIT_UNFILLED", "execution_engine", trade_id, fail_summary)
                    self.db.push_alert(
                        "HIGH",
                        "GUARDIAN_EXIT_UNFILLED",
                        f"Emergency exit for {inst_q.symbol} ({reason}) did not fill; position still open: {unskipped_still_open}",
                        fail_summary,
                    )
                    return {
                        "ok": False,
                        "error": "EXIT_UNFILLED_POSITION_STILL_OPEN",
                        "trade_id": trade_id,
                        "summary": fail_summary,
                    }
                # Position is gone at broker (external close or untracked fill): NEVER default to $0.00
                closed_pkgs = int(trade["remaining_qty"])
                eff_exit_fill = float(exit_ref_mid) if exit_ref_mid > 0.0 else float(pq_after.mid)
                fill_price_estimated = True
            elif bag_filled_qty > 0 and bag_fill_price is not None and not leg_fills:
                eff_exit_fill = bag_fill_price
                closed_pkgs = min(bag_filled_qty, int(trade["remaining_qty"]))
            else:
                # Reconstruct combined/leg fill price from BAG fill + leg fills
                signed_leg_net = 0.0
                for lf in leg_fills:
                    sign = 1.0 if lf["close_action"] == "SELL" else -1.0
                    signed_leg_net += sign * float(lf["fill_price"]) * float(lf["qty"])
                if not unskipped_still_open:
                    closed_pkgs = int(trade["remaining_qty"])
                else:
                    # Only close verified filled packages when unskipped open legs remain
                    leg_closed_by_key = {lf["leg_key"]: int(lf["qty"]) for lf in leg_fills}
                    extra_pkgs = min(
                        (
                            (int(trade["remaining_qty"]) - bag_filled_qty)
                            if leg.leg_key() in skipped_dust_keys
                            else (leg_closed_by_key.get(leg.leg_key(), 0) // max(1, leg.ratio))
                            for leg, _ in eff_close_legs
                        ),
                        default=0,
                    )
                    closed_pkgs = min(int(trade["remaining_qty"]), bag_filled_qty + extra_pkgs)
                bag_total = (bag_fill_price * bag_filled_qty) if (bag_filled_qty > 0 and bag_fill_price is not None) else 0.0
                eff_exit_fill = (bag_total + abs(signed_leg_net)) / max(1.0, float(closed_pkgs))

            if closed_pkgs <= 0:
                fail_summary = {
                    "status": "OPEN",
                    "reason": reason,
                    "bag_filled_qty": bag_filled_qty,
                    "leg_fills": leg_fills,
                    "skipped_dust": skipped_dust,
                    "remaining_positions": unskipped_still_open,
                }
                self.db.append_audit("EMERGENCY_EXIT_PARTIAL_UNRECONCILED", "execution_engine", trade_id, fail_summary)
                self.db.push_alert(
                    "HIGH",
                    "GUARDIAN_EXIT_UNFILLED",
                    f"Partial leg fills for {inst_q.symbol} ({reason}) left unbalanced position: {unskipped_still_open}",
                    fail_summary,
                )
                return {
                    "ok": False,
                    "error": "EXIT_PARTIAL_UNBALANCED",
                    "trade_id": trade_id,
                    "summary": fail_summary,
                }

            exit_snap = snapshot_greeks(inst_q, pq_after)
            updated_trade = self.db.record_partial_or_full_close(
                trade_id=trade_id,
                close_qty=min(closed_pkgs, int(trade["remaining_qty"])),
                exit_fill_price=eff_exit_fill,
                exit_ref_mid=exit_ref_mid,
                exit_commission_usd=total_comm,
                exit_snapshot=exit_snap,
            )

            summary = {
                "status": updated_trade["status"],
                "reason": reason,
                "bag_filled_qty": bag_filled_qty,
                "leg_fills": leg_fills,
                "skipped_dust": skipped_dust,
                "effective_exit_fill": round(eff_exit_fill, 4),
                "fill_price_estimated": fill_price_estimated,
                "total_commission_usd": round(total_comm, 4),
                "realized_net_pnl_usd": updated_trade["realized_net_pnl_usd"],
            }
            if sm is not None and updated_trade["status"] == "CLOSED":
                self.guardians.mark_closed(sm.config.guard_id, reason, execution_summary=summary)

            est_tag = " [ESTIMATED - verify IBKR fill]" if fill_price_estimated else ""
            self.db.append_audit("EMERGENCY_EXIT_EXECUTED", "execution_engine", trade_id, summary)
            self.db.push_alert(
                "HIGH",
                "GUARDIAN_EXIT_EXECUTED",
                f"Exited {inst_q.symbol} ({reason}): eff_fill=${eff_exit_fill:.2f}{est_tag}, net_pnl=${updated_trade['realized_net_pnl_usd']:+.2f}",
                summary,
            )
            return {"ok": True, "trade": updated_trade, "summary": summary}
        finally:
            self._active_liquidations.discard(trade_id)

"""Policy configuration loader and validator backed by trading_policy.toml."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = BASE_DIR / "trading_policy.toml"


def _require_pos_float(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Policy field '{name}' must be a number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Policy field '{name}' must be finite and > 0, got {fval}")
    return fval


def _require_nonneg_float(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Policy field '{name}' must be a number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"Policy field '{name}' must be finite and >= 0, got {fval}")
    return fval


def _require_pos_int(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Policy field '{name}' must be a positive int, got {val!r}")
    return val


@dataclass(frozen=True)
class AccountPolicy:
    allowed_account: str
    currency: str = "USD"


@dataclass(frozen=True)
class TwsPolicy:
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 19
    connect_timeout_sec: float = 30.0
    reconnect_base_sec: float = 2.0
    reconnect_max_sec: float = 30.0


@dataclass(frozen=True)
class DaemonPolicy:
    http_host: str = "127.0.0.1"
    http_port: int = 8787
    db_path: Path = BASE_DIR / "data" / "trading_journal.sqlite3"
    default_mode: str = "dry-run"
    dry_run_starting_cash_usd: float = 100000.0


@dataclass(frozen=True)
class FatFingerPolicy:
    max_single_order_usd: float = 25000.0
    quote_sla_seconds: float = 5.0
    max_single_leg_spread_usd: float = 1.00
    max_combo_spread_usd: float = 1.50
    ticket_ttl_seconds: float = 60.0
    max_commit_drift_pct: float = 0.08
    block_naked_short: bool = True


@dataclass(frozen=True)
class ExecutionPolicy:
    bag_step_wait_sec: float = 3.0
    leg_step_wait_sec: float = 2.5
    dust_bid_threshold_usd: float = 0.05
    default_opt_commission_per_contract: float = 0.65
    default_stk_commission_per_share: float = 0.005


@dataclass(frozen=True)
class GuardianPolicy:
    tick_interval_sec: float = 1.0
    arm_confirm_ticks: int = 2
    exit_confirm_ticks: int = 3


@dataclass(frozen=True)
class TradingPolicy:
    account: AccountPolicy
    tws: TwsPolicy
    daemon: DaemonPolicy
    fat_finger: FatFingerPolicy
    execution: ExecutionPolicy
    guardian: GuardianPolicy
    source_path: Path


def load_policy(path: str | Path | None = None) -> TradingPolicy:
    """Load and strictly validate trading_policy.toml."""
    policy_path = Path(path).resolve() if path is not None else DEFAULT_POLICY_PATH
    if not policy_path.exists():
        raise FileNotFoundError(f"Trading policy file not found: {policy_path}")

    with policy_path.open("rb") as f:
        raw = tomllib.load(f)

    acc_raw = raw.get("account", {})
    allowed_account = str(acc_raw.get("allowed_account", "")).strip().upper()
    if not allowed_account or not allowed_account.startswith("U"):
        raise ValueError(
            f"account.allowed_account must be a real account starting with 'U', got {allowed_account!r}"
        )
    currency = str(acc_raw.get("currency", "USD")).strip().upper() or "USD"

    tws_raw = raw.get("tws", {})
    tws_policy = TwsPolicy(
        host=str(tws_raw.get("host", "127.0.0.1")).strip(),
        port=_require_pos_int(tws_raw.get("port", 7497), "tws.port"),
        client_id=_require_pos_int(tws_raw.get("client_id", 19), "tws.client_id"),
        connect_timeout_sec=_require_pos_float(tws_raw.get("connect_timeout_sec", 30.0), "tws.connect_timeout_sec"),
        reconnect_base_sec=_require_pos_float(tws_raw.get("reconnect_base_sec", 2.0), "tws.reconnect_base_sec"),
        reconnect_max_sec=_require_pos_float(tws_raw.get("reconnect_max_sec", 30.0), "tws.reconnect_max_sec"),
    )

    dae_raw = raw.get("daemon", {})
    db_rel = Path(str(dae_raw.get("db_path", "data/trading_journal.sqlite3")))
    db_path = db_rel if db_rel.is_absolute() else (policy_path.parent / db_rel).resolve()
    default_mode = str(dae_raw.get("default_mode", "dry-run")).strip().lower()
    if default_mode not in ("dry-run", "live"):
        raise ValueError(f"daemon.default_mode must be 'dry-run' or 'live', got {default_mode!r}")
    http_port_raw = dae_raw.get("http_port", 8787)
    if isinstance(http_port_raw, bool) or not isinstance(http_port_raw, int) or http_port_raw < 0:
        raise ValueError(f"daemon.http_port must be >= 0 int, got {http_port_raw!r}")
    daemon_policy = DaemonPolicy(
        http_host=str(dae_raw.get("http_host", "127.0.0.1")).strip(),
        http_port=http_port_raw,
        db_path=db_path,
        default_mode=default_mode,
        dry_run_starting_cash_usd=_require_pos_float(
            dae_raw.get("dry_run_starting_cash_usd", 100000.0), "daemon.dry_run_starting_cash_usd"
        ),
    )

    ff_raw = raw.get("fat_finger", {})
    block_naked = ff_raw.get("block_naked_short", True)
    if not isinstance(block_naked, bool):
        raise ValueError(f"fat_finger.block_naked_short must be bool, got {block_naked!r}")
    ff_policy = FatFingerPolicy(
        max_single_order_usd=_require_pos_float(ff_raw.get("max_single_order_usd", 25000.0), "fat_finger.max_single_order_usd"),
        quote_sla_seconds=_require_pos_float(ff_raw.get("quote_sla_seconds", 5.0), "fat_finger.quote_sla_seconds"),
        max_single_leg_spread_usd=_require_pos_float(
            ff_raw.get("max_single_leg_spread_usd", 1.00), "fat_finger.max_single_leg_spread_usd"
        ),
        max_combo_spread_usd=_require_pos_float(
            ff_raw.get("max_combo_spread_usd", 1.50), "fat_finger.max_combo_spread_usd"
        ),
        ticket_ttl_seconds=_require_pos_float(ff_raw.get("ticket_ttl_seconds", 60.0), "fat_finger.ticket_ttl_seconds"),
        max_commit_drift_pct=_require_pos_float(ff_raw.get("max_commit_drift_pct", 0.08), "fat_finger.max_commit_drift_pct"),
        block_naked_short=block_naked,
    )

    ex_raw = raw.get("execution", {})
    ex_policy = ExecutionPolicy(
        bag_step_wait_sec=_require_pos_float(ex_raw.get("bag_step_wait_sec", 3.0), "execution.bag_step_wait_sec"),
        leg_step_wait_sec=_require_pos_float(ex_raw.get("leg_step_wait_sec", 2.5), "execution.leg_step_wait_sec"),
        dust_bid_threshold_usd=_require_nonneg_float(
            ex_raw.get("dust_bid_threshold_usd", 0.05), "execution.dust_bid_threshold_usd"
        ),
        default_opt_commission_per_contract=_require_nonneg_float(
            ex_raw.get("default_opt_commission_per_contract", 0.65), "execution.default_opt_commission_per_contract"
        ),
        default_stk_commission_per_share=_require_nonneg_float(
            ex_raw.get("default_stk_commission_per_share", 0.005), "execution.default_stk_commission_per_share"
        ),
    )

    gd_raw = raw.get("guardian", {})
    gd_policy = GuardianPolicy(
        tick_interval_sec=_require_pos_float(gd_raw.get("tick_interval_sec", 1.0), "guardian.tick_interval_sec"),
        arm_confirm_ticks=_require_pos_int(gd_raw.get("arm_confirm_ticks", 2), "guardian.arm_confirm_ticks"),
        exit_confirm_ticks=_require_pos_int(gd_raw.get("exit_confirm_ticks", 3), "guardian.exit_confirm_ticks"),
    )

    return TradingPolicy(
        account=AccountPolicy(allowed_account=allowed_account, currency=currency),
        tws=tws_policy,
        daemon=daemon_policy,
        fat_finger=ff_policy,
        execution=ex_policy,
        guardian=gd_policy,
        source_path=policy_path,
    )

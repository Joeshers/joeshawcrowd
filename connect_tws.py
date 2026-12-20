"""Reusable Interactive Brokers TWS connection utility and snapshot script."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

from ib_insync import IB

SUMMARY_TAGS = (
    "NetLiquidation",
    "TotalCashValue",
    "BuyingPower",
    "AvailableFunds",
    "UnrealizedPnL",
    "RealizedPnL",
)


def connect_tws(
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 1,
    timeout: float = 10.0,
    readonly: bool = False,
) -> IB:
    """Connect to a local or remote IBKR TWS instance and return the IB client."""
    ib = IB()
    ib.connect(
        host=host,
        port=port,
        clientId=client_id,
        timeout=timeout,
        readonly=readonly,
    )
    return ib


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Connect to Interactive Brokers TWS and print an account snapshot."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("TWS_HOST", "127.0.0.1"),
        help="TWS host address (default: TWS_HOST or 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_env_int("TWS_PORT", 7497),
        help="TWS socket port (default: TWS_PORT or 7497)",
    )
    parser.add_argument(
        "--client-id",
        type=int,
        default=_env_int("TWS_CLIENT_ID", 1),
        help="API client ID (default: TWS_CLIENT_ID or 1)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Connection timeout in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--readonly",
        action="store_true",
        help="Connect in read-only mode",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _print_snapshot(ib: IB, host: str, port: int, client_id: int) -> None:
    server_version = ib.client.serverVersion()
    server_time = ib.reqCurrentTime()
    accounts = ib.managedAccounts()

    print(f"Connected: {host}:{port} (clientId={client_id}, serverVersion={server_version})")
    print(f"ServerTime: {server_time}")
    print(f"ManagedAccounts: {', '.join(accounts) if accounts else '(none)'}")

    summary_rows = [
        row for row in ib.accountSummary() if row.tag in SUMMARY_TAGS
    ]
    tag_order = {tag: idx for idx, tag in enumerate(SUMMARY_TAGS)}
    summary_rows.sort(key=lambda r: (r.account, tag_order.get(r.tag, len(SUMMARY_TAGS))))

    print("\nAccountSummary:")
    if summary_rows:
        for row in summary_rows:
            currency = f" {row.currency}" if row.currency else ""
            print(f"  [{row.account}] {row.tag}: {row.value}{currency}")
    else:
        print("  (none)")

    positions = ib.positions()
    print(f"\nPositions ({len(positions)}):")
    if positions:
        for pos in positions:
            c = pos.contract
            print(
                f"  [{pos.account}] {c.symbol} ({c.secType}): "
                f"position={pos.position}, avgCost={pos.avgCost}"
            )
    else:
        print("  (none)")

    open_orders = ib.openOrders()
    print(f"\nOpenOrders ({len(open_orders)}):")
    if open_orders:
        for order in open_orders:
            print(
                f"  orderId={order.orderId}, action={order.action}, "
                f"totalQuantity={order.totalQuantity}, orderType={order.orderType}, "
                f"lmtPrice={order.lmtPrice}"
            )
    else:
        print("  (none)")


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    ib: IB | None = None
    try:
        ib = connect_tws(
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            timeout=args.timeout,
            readonly=args.readonly,
        )
        _print_snapshot(ib, args.host, args.port, args.client_id)
        return 0
    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()


if __name__ == "__main__":
    sys.exit(main())

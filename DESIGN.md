# Conversational AI-Assisted Trading System (V1) — Architecture & Design

## 1. Design Philosophy & Core Red Line

> **LLM handles intent parsing, research reasoning, plan presentation, and post-trade review; deterministic code handles market data, pricing, fat-finger validation, order routing, and live exit guarding.**

Never ask an LLM to do mental PnL/margin math, invent contract strikes/expiries, or poll market ticks inside a chat loop. Every executable order and risk guard flows through typed state machines backed by deterministic Python code and an append-only audit database.

---

## 2. Six-Layer Architecture

```text
Antigravity Chat (Trading Copilot & Postmortem Skills + Rules)
   │  stdio JSON-RPC 2.0 (trading_sys/mcp_bridge.py)
   ▼
Trading Daemon (Single asyncio event loop — trading_sys/daemon.py)
   ├── HTTP / SSE Control Plane (127.0.0.1:8787 — console.html + kill_switch.py)
   ├── Fat-Finger Gate (trading_sys/fat_finger.py + trading_policy.toml)
   ├── Quant Adapter (trading_sys/quant_adapter.py -> option_pricer.py + market_data.py)
   ├── Order & Ticket FSM (trading_sys/execution.py)
   ├── Multi-Position Guardian (trading_sys/guardian_manager.py)
   ├── SQLite Journal & Immutable Audit Log (trading_sys/journal_db.py)
   └── Broker Hub (trading_sys/broker_hub.py -> IBKR TWS async or Dry-Run Simulator)
```

### Single `asyncio` Process Topology
`ib_insync` binds tightly to the `asyncio` event loop on which it is instantiated. `trading_sys.daemon` runs the HTTP/SSE server (`asyncio.start_server`), `ib_insync` async calls (`connectAsync`, `qualifyContractsAsync`, `whatIfOrderAsync`, `reqTickersAsync`), and the 1-second Guardian tick loop inside one unified event loop. Antigravity restarts do not interrupt active Guardians.

---

## 3. Environment & Account Isolation (Dry-Run vs Live)

- **Single Real Account Whitelist**: `trading_policy.toml` binds `[account].allowed_account = "U12786852"`.
- **Startup-Locked Mode**: `--mode dry-run` (default) or `--mode live`. Mode cannot be switched dynamically over MCP or HTTP at runtime.
- **No Port Guessing**:
  - In `live` mode, the daemon connects to TWS (`readonly=False`) and verifies `allowed_account in ib.managedAccounts()` before accepting any order actions.
  - In `dry-run` mode, the daemon optionally connects to TWS with `readonly=True` for live quotes (or runs with `--offline` using BSM synthetic + `/api/sim/quote` quotes) and routes 100% of orders to the in-process Dry-Run Simulator.

---

## 4. MCP Tool Contracts (L0 / L1 / L2)

Every MCP response attaches a `meta` envelope:
```json
{
  "mode": "dry-run",
  "account": "U12786852",
  "tws_connected": false,
  "quote_source": "DRY_RUN_STANDALONE",
  "guardians_paused": false,
  "as_of_et": "...",
  "as_of_bjt": "...",
  "pending_alerts": []
}
```

| Level | Tool | Purpose & Constraints |
| :--- | :--- | :--- |
| **L0** | `get_portfolio_snapshot` | Account cash/NLV, open positions, open orders, active Guardians |
| **L0** | `inspect_contract_quote` | Qualify contract (`conId`), live Bid/Ask/Mid/Spread, freshness SLA, IV & Greeks |
| **L0** | `run_scenario_matrix` | Deep-track Spot × IV price and dollar PnL sensitivity grid |
| **L0** | `query_trade_journal` | Historical trades, slippage, Taylor Greeks PnL attribution, discipline counterfactuals |
| **L1** | `stage_order` | Qualify legs, run `FatFingerGate` + `whatIfOrder`, persist `STAGED` ticket (`60s` TTL) |
| **L1** | `stage_guardian` | Preview new or updated Guardian config; classifies tightening vs `DISCIPLINE_LOOSEN` |
| **L2** | `commit_order` | Single-use idempotent submit/modify/cancel; requires `confirm_code == ticket_id` + Antigravity approval |
| **L2** | `commit_guardian` | Requires `confirm_code == guard_ticket_id`; arms/updates Guardian & writes `guardian_revisions` |
| **L2** | `ack_alerts` | Marks `pending_alerts` as acknowledged |
| **L2** | `add_trade_note` | Attaches pre-trade thesis or post-trade review notes |

> **Approval Safety Rule**: Never click "Always Allow" for `commit_order` or `commit_guardian` in Antigravity tool prompts.

---

## 5. Order Ticket FSM & IBKR `BAG` Combo Rules

### Ticket Lifecycle
```text
STAGED (TTL 60s + staged_mid snapshot + param_hash)
  ├── TTL exceeded ────────▶ EXPIRED (must re-stage fresh quote)
  ├── User abandoned ──────▶ CANCELLED
  └── commit_order ────────▶ verifies confirm_code + single-use + live drift <= 8%
        ├── dry-run ───────▶ SIMULATED_FILLED / WORKING (resting limit)
        └── live ──────────▶ SUBMITTED -> WORKING -> FILLED / PARTIAL / CANCELLED
```

### Fat-Finger Gate (`trading_policy.toml`)
Hard blocks (cannot be overridden by tool arguments):
1. Account mismatch (`account != allowed_account`).
2. Invalid instrument structure (>2 legs, mixed symbols, non-positive qty/price).
3. Stale or invalid quotes (`age_seconds > quote_sla_seconds`, non-positive bid, crossed bid/ask, spread > limit).
4. Single-order notional / max risk > `max_single_order_usd`.
5. Naked-short options (`block_naked_short = true`): SELL option legs are allowed only when closing existing longs, paired in a defined-risk 2-leg same-right spread (`buy_qty >= sell_qty` and `buy_expiry >= sell_expiry`), or covered by sufficient long stock shares (Covered Call).

### IBKR `BAG` Combo Sign Convention
Let each leg carry its effective economic trade action (`BUY` or `SELL`).
- **`DEBIT` package** (net cash outflow, e.g., opening a Long Strangle or buying back a Credit Spread):
  `ComboLeg.action = trade_action` (unflipped) with `LimitOrder(action="BUY", lmtPrice=round(limit_price, 2))`.
- **`CREDIT` package** (net cash inflow, e.g., closing a Long Strangle or opening a Short Credit Vertical):
  IBKR flips leg signs when `Order.action == "SELL"`. Therefore set `ComboLeg.action = flipped(trade_action)` with `LimitOrder(action="SELL", lmtPrice=round(limit_price, 2))`, where positive `lmtPrice` is minimum net credit received.

### Emergency Liquidation (`execute_emergency_exit`)
1. Cancel open orders on the target symbol/account.
2. If balanced 2-leg position (and for long legs, both bids >= `$0.30`): step a `BAG` limit order across 4 levels (`Mid -> 0.5*(Mid+Worst) -> Worst -> Worst ± $0.05`).
3. Fallback leg-by-leg liquidation:
   - **Close SHORT legs (`BUY` to close) FIRST** and never skip dust on short legs, preventing transient naked short exposure.
   - Close remaining LONG legs (`SELL` to close) descending by live bid, skipping dust bids `< $0.05`.

---

## 6. Generalized Position Guardian (`LONG` & `SHORT_CREDIT`)

Generalizes `strangle_exit_guard.py` for `STK`, `OPT`, and 2-leg `BAG`:
- **`LONG` direction**: profits as package `Mid` rises.
  - `Mid >= tier1_trigger` (`arm_confirm_ticks` consecutive valid ticks) -> Tier 1, `active_stop = max(active_stop, tier1_floor)`.
  - `Mid >= tier2_trigger` (`arm_confirm_ticks` consecutive ticks) -> Tier 2, tracks 2-tick spike-resistant `peak_price = max(peak, min(prev_mid, mid))`, ratchets `active_stop = max(active_stop, round(peak_price * (1 - tier2_trail_pct), 2))`.
  - `Mid <= active_stop` for `exit_confirm_ticks` -> `EXIT_TRIGGERED`.
- **`SHORT_CREDIT` direction**: tracks positive `cost_to_close` `Mid`; profits as `Mid` falls toward `0`.
  - `Mid <= tier1_trigger` -> Tier 1, `active_stop = min(active_stop, tier1_floor)`.
  - `Mid <= tier2_trigger` -> Tier 2, tracks 2-tick spike-resistant `trough_price = min(trough, max(prev_mid, mid))`, ratchets `active_stop = min(active_stop, round(trough_price * (1 + tier2_trail_pct), 2))`.
  - `Mid >= active_stop` for `exit_confirm_ticks` -> `EXIT_TRIGGERED`.
- **Optional ET Time Stop**: during US RTH (`09:30–16:00 ET`, Mon–Fri), triggers `TIME_STOP` at or after `time_stop_et`.
- **External TWS Position Sync**: reconciles against broker holdings—automatically scales `guarded_qty` down if reduced externally, or closes Guardian & records exit when holdings reach `0`.

---

## 7. SQLite Schema, Greeks Taylor Attribution & Discipline Tracking

Database: `data/trading_journal.sqlite3` (`WAL` mode):
1. `audit_events` (append-only immutable log)
2. `order_tickets` (staged snapshot, params hash, fill price, slippage, commission)
3. `trades` (FIFO position lifecycle, gross/net PnL, attribution JSON, thesis & postmortem notes)
4. `greeks_snapshots` (per-leg `iv`, `delta`, `gamma`, `theta_per_hour`, `vega`, `spot`, `rate`, `dividend_yield` at entry and exit)
5. `guardian_revisions` (`DISCIPLINE_TIGHTEN` / `DISCIPLINE_LOOSEN` / `NEUTRAL_EDIT` + floating PnL snapshot)
6. `guardians` (live & historical serialized Guardian config/state)
7. `alerts` (`pending_alerts` surfaced in MCP `meta`)

### Second-Order Taylor Attribution Identity
In `option_pricer.py`, `vega` is quoted in dollars per share per **1 IV percentage point (`0.01`)**, so `d_iv_pts = (iv_1 - iv_0) * 100.0`. Over elapsed hours `dt_hours` and underlying move `d_spot = S_1 - S_0`, with signed leg quantity `q_i` and multiplier `M_i`:
- `delta_pnl_usd = sum(q_i * M_i * delta_0_i * d_spot)`
- `gamma_pnl_usd = sum(q_i * M_i * 0.5 * gamma_0_i * d_spot^2)`
- `theta_pnl_usd = sum(q_i * M_i * theta_hour_0_i * dt_hours)`
- `vega_pnl_usd  = sum(q_i * M_i * vega_0_i * d_iv_pts_i)`
- `higher_order_residual_usd = gross_mid_pnl_usd - (delta + gamma + theta + vega)`
- `total_slippage_usd = entry_slippage_usd + exit_slippage_usd = gross_fill_pnl_usd - gross_mid_pnl_usd`
- `net_realized_pnl_usd = gross_fill_pnl_usd - commission_usd`

Accounting identity verified to floating-point precision:
`delta + gamma + theta + vega + higher_order_residual + total_slippage - commission == net_realized_pnl_usd`.

### Discipline Drift Counterfactual
Every Guardian keeps `initial_stop_loss` plus `worst_seen_mid`. Whenever a trader loosens stops (`DISCIPLINE_LOOSEN`), post-trade reports evaluate `would_original_stop_have_triggered` and estimate counterfactual PnL had the original stop held.

---

## 8. AI-Free Kill Switch & Local Web Console Runbook

Even if Antigravity freezes or loses connectivity, control remains available directly on localhost:
- **Start Dry-Run Daemon (Offline Simulation)**: `python -m trading_sys.daemon --mode dry-run --offline`
- **Start Dry-Run Daemon (Live TWS Quotes, Simulated Orders)**: `python -m trading_sys.daemon --mode dry-run`
- **Start Live Daemon**: `python -m trading_sys.daemon --mode live`
- **Web Console**: open `http://127.0.0.1:8787/` (embeds Option Pricer at `/pricer`)
- **Terminal Kill Switch**:
  - `python -m trading_sys.kill_switch status`
  - `python -m trading_sys.kill_switch cancel-all`
  - `python -m trading_sys.kill_switch pause` / `resume`
  - `python -m trading_sys.kill_switch flatten --id <trade_or_guard_id>`

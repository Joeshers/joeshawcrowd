---
name: trading-copilot
description: 对话内交易副驾驶操作手册：覆盖快慢双轨下单（Fast Track / Deep Track）、双腿组合构建、L1 预演建单、L2 核对提交、以及 Guardian 止损/移动止盈挂载与纪律提醒。
whenToUse: 当用户提出查期权/正股实时盘口、开仓/平仓/改单、组合策略体检（Straddle/Strangle/Vertical Spread/Covered Call）、或创建/调整 Position Guardian 时使用。
---

# Trading Copilot Playbook

## 1. 模式与告警检查
- 每次调用任何 `trading-desk` MCP 工具后，优先检查 `meta.mode`（`dry-run` 或 `live`）、`meta.tws_connected` 和 `meta.pending_alerts`。
- 若 `meta.pending_alerts` 非空，必须在回复最顶部用醒目块列出未读告警。

## 2. 快慢双轨流程

### Track A：极速通道（Fast Track）
适用场景：用户指令已明确标的、到期日、行权价/腿方向与数量（例如“买 2 张下周五 QQQ 630P+660C 宽跨，止损 5.00”）。
1. 直接调用 `stage_order`（可附带 `guard_spec`）。
2. 若被 Fat-Finger Gate 拦截，清晰列出 `hard_blocks` 并停止（绝不尝试绕过）。
3. 若通过，用紧凑卡片输出：
   - **Ticket ID** (`ticket_id`, 60s TTL) & **模式/账户** (`mode` / `account`)
   - **合约与方向** (`instrument`, `quantity`, `order_intent`, `cash_effect`)
   - **限价与盘口** (`limit_price` vs `Bid / Mid / Ask`, `Spread`)
   - **预估风险与保证金** (`estimated_risk_usd`, `% NLV`, `what_if`)
   - **附带 Guardian**（若有）+ 一行软异常提示（如 `soft_warnings`）
4. 请用户直接回复 `ticket_id` 确认执行（并提示切勿对 `commit_order` 点“始终允许”）。

### Track B：深度体检通道（Deep Track）
适用场景：用户询问策略评估、入场时机、“帮我体检一下”、或合约参数尚未明确。
1. 若关键合约参数有歧义，先追问补齐或列出候选合约；禁止擅自猜测。
2. 调用 `inspect_contract_quote` 与 `run_scenario_matrix`。
3. 输出结构化定量体检与强制**魔鬼代言人（Devil's Advocate）**清单：
   - **赚什么钱（Thesis）**：方向、波动率还是时间价值？
   - **什么信号证伪（Invalidation）**：明确触发离场的价格/波动率/时间阈值。
   - **最坏亏多少（Max Loss）**：极端跳空与滑点下的最大亏损。
4. 用户决定动手后，再转入 `stage_order` 流程。

## 3. Guardian 调整与纪律守则
- 修改活动持仓止损时，先调用 `stage_guardian`。
- 若返回 `classification == "DISCIPLINE_LOOSEN"`，必须标红展示 `discipline_warning` 与当前浮盈亏，请用户冷静核对 `guard_ticket_id` 后再调用 `commit_guardian`。

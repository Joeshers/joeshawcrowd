---
name: trade-postmortem
description: 交易台账与盘后复盘技能：基于 SQLite 台账的二阶泰勒 Greeks 归因拆解（Delta/Gamma/Theta/Vega/Residual）、执行滑点评估与纪律偏离反事实复盘。
whenToUse: 当用户要求复盘某笔或近期交易、分析盈亏来源、查看滑点或止损纪律偏离成本时使用。
---

# Trade Postmortem & Attribution Playbook

## 1. 数据拉取
- 调用 `query_trade_journal`（按需传 `symbol`、`status`、`include_audit=True`）。
- 若需补充复盘心得或开仓依据，经用户确认后调用 `add_trade_note`。

## 2. 二阶泰勒归因解读
针对每笔已平仓交易 `attribution` 字段按以下结构呈现：
1. **实际结果**：毛盈亏 (`gross_fill_pnl_usd`) − 佣金 (`commission_usd`) = **净盈亏 (`net_realized_pnl_usd`)**。
2. **理论归因拆解**：
   - **Delta 方向贡献** (`delta_pnl_usd`)
   - **Gamma 凸性贡献** (`gamma_pnl_usd`)
   - **Theta 时间损耗** (`theta_pnl_usd`)
   - **Vega 波动率变化** (`vega_pnl_usd`)
   - **高阶交叉残差** (`higher_order_residual_usd`)
3. **微观结构摩擦**：入场滑点 (`entry_slippage_usd`) + 离场滑点 (`exit_slippage_usd`) = **总滑点 (`total_slippage_usd`)**。

## 3. 纪律偏离反事实分析
- 检查 `discipline_report.revisions` 中所有 `DISCIPLINE_LOOSEN` 记录：
  - 展示调参时刻的 `current_mid` 与 `floating_pnl_usd`。
  - 结合 `counterfactual.would_original_stop_have_triggered` 与 `discipline_impact_usd`，客观量化“放宽止损”究竟是额外亏损了还是侥幸挽回。
- 给出 1–3 条可落地的下一次参数/规则改进建议（例如调整 `tier1_floor` 或开仓前收紧默认价差阈值）。

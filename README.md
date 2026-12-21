# `joeshawcrowd` — 全套量化期权交易策略、风控工作台与拥挤度研究

本仓库整合了 `nasdq` 工作区的全套美股/期权量化交易与研究基础设施，涵盖：

1. **AI 辅助交易工作台 (`trading_sys/`)**：六层确定性执行引擎、L0/L1/L2 MCP 双阶段下单、多持仓 Guardian、二阶泰勒 Greeks 归因台账与无 AI 依赖 Kill Switch。
2. **独立期权退出守护策略**：QQQ 宽跨分级移动止盈/硬止损（`strangle_exit_guard.py`）与 SOXX 窄翼 Iron Condor 双因子硬止损/防毛刺/单边清扫/利润锁定（`iron_condor_exit_guard.py`）。
3. **QQQ 期权策略回测与实证研究**：开盘双买（ATM Straddle）与非 0DTE 开盘 vs 收盘入场时机对比（脚本、历史数据与图表）。
4. **期权理论价值定价器与市场参数同步**：BSM / CRR 双模型、小时级精度与美股无风险利率/股息率自动同步（`option_pricer.py`、`option_pricer.html`、`market_data.py`）。
5. **NVDA 多维与高阶张量交易拥挤度研究**：截面全景报告、过去两周三阶段演化分析与零依赖交互图表。
6. **Agent 插件与量化估值技能 (`.agents/`)**：`trading-desk`（Trading Copilot / Trade Postmortem / 风控规则）与 `reverse-dcf` 反推 DCF 技能套件。

---

## 1. AI 辅助交易工作台 (`trading_sys/`)

基于「LLM 负责意图解析、研究推理与复盘，确定性 Python 代码负责行情、定价、风控、路由与实时退出守护」原则构建的个人本地受控对话交易系统。

- **架构设计**：[DESIGN.md](DESIGN.md)（六层架构、`asyncio` 单事件循环拓扑、Order Ticket 状态机、IBKR `BAG` 符号约定、二阶泰勒 Greeks 归因恒等式）
- **风控策略配置**：[trading_policy.toml](trading_policy.toml)（账户白名单、报价 SLA、价差与单笔风控上限、裸卖期权拦截、票据 TTL 与漂移容忍度）
- **本地 Web 控制台**：[web/console.html](web/console.html)（启动后访问 `http://127.0.0.1:8787/`，内嵌 `/pricer` 期权定价器）

### 启动与紧急控制命令

```bash
# Dry-Run 离线仿真模式（默认推荐演练）
python -m trading_sys.daemon --mode dry-run --offline

# Dry-Run 连接本地 TWS 只读实时行情（订单全走仿真撮合）
python -m trading_sys.daemon --mode dry-run

# 实盘模式（绑定 trading_policy.toml 中配置的账户白名单）
python -m trading_sys.daemon --mode live

# 无 AI 依赖终端紧急 Kill Switch
python -m trading_sys.kill_switch status
python -m trading_sys.kill_switch cancel-all
python -m trading_sys.kill_switch pause
python -m trading_sys.kill_switch resume
python -m trading_sys.kill_switch flatten --id <TRD-ID|GRD-ID>
```

### MCP 工具分层 (L0 / L1 / L2)

- **L0（只读查询与定价）**：`get_portfolio_snapshot`、`inspect_contract_quote`、`run_scenario_matrix`、`query_trade_journal`
- **L1（预演建单与校验）**：`stage_order`（生成 `60s` TTL 的 `STAGED` 票据）、`stage_guardian`（预览 Guardian 参数与纪律收紧/放松分类）
- **L2（双阶段确认提交）**：`commit_order`、`commit_guardian`、`ack_alerts`、`add_trade_note`

---

## 2. 独立期权退出守护策略

- **`strangle_exit_guard.py`**（QQQ Long Strangle 分级退出守护）
  - 硬止损：组合 Mid ≤ 止损阈值（连续 3 个有效 1s tick）触发整包平仓
  - Tier 1 利润锁定：Mid 达到触发位（连续 2 个 tick）后抬升保护地板
  - Tier 2 移动止盈：Mid 达到高水位后，基于 2-tick 防毛刺确认峰值按回撤比例棘轮上移止损线
- **`iron_condor_exit_guard.py`**（SOXX 窄翼 Iron Condor 退出守护）
  - P1 双因子硬止损与防毛刺：正股 Spot（抗价差噪音）+ 期权理论公允价 ModelCost（抗 IV 虚高）双轨确认
  - 支持普通/紧急确认窗口、单边腿清扫降级（Iron Condor → 单边 Vertical Spread）及利润锁定保护
- **TWS 连接封装**：[connect_tws.py](connect_tws.py)

---

## 3. QQQ 期权策略回测与实证研究

- **开盘双买（Opening Long Straddle）回测**：
  - 数据抓取：[fetch_qqq_options.py](fetch_qqq_options.py)
  - 回测分析：[analyze_straddle.py](analyze_straddle.py)
  - 输出图表与结果：[output/qqq_straddle_analysis.png](output/qqq_straddle_analysis.png)、[output/summary.json](output/summary.json)、[output/straddle_daily_est_0dte.csv](output/straddle_daily_est_0dte.csv)、[output/straddle_daily_real_20261120.csv](output/straddle_daily_real_20261120.csv)
- **非 0DTE 开盘 vs 收盘入场对比**：
  - 数据抓取：[fetch_entry_comparison.py](fetch_entry_comparison.py)
  - 对比分析：[analyze_entry_comparison.py](analyze_entry_comparison.py)
  - 输出图表与结果：[output/entry_open_vs_close.png](output/entry_open_vs_close.png)、[output/entry_comparison_summary.json](output/entry_comparison_summary.json)、[output/entry_daily_20261120.csv](output/entry_daily_20261120.csv)、[output/entry_daily_20261218.csv](output/entry_daily_20261218.csv)

---

## 4. 期权理论价值定价器与市场参数同步

- **核心引擎**：[option_pricer.py](option_pricer.py)（精确到小时的剩余期限、自动处理 EST/EDT 夏令时、BSM 欧式与 CRR 美式二叉树双模型、Greeks、IV 反解与 Spot × IV 情景矩阵）
- **市场参数同步**：[market_data.py](market_data.py)（FRED `SOFR` / 美债 CMT 期限曲线连续复利插值 + Yahoo Finance TTM 真实股息率与防漂移保护）
- **离线单文件 Web UI**：[option_pricer.html](option_pricer.html)（支持离线直接打开或 `python option_pricer.py --serve` 一键实时同步）

```bash
# 同步查看美国无风险利率曲线与 QQQ 股息率
python option_pricer.py --sync-only --symbol QQQ --force-refresh

# 启动本地 Web 定价器服务
python option_pricer.py --serve
```

---

## 5. NVDA 多维与高阶张量交易拥挤度研究

定量分析 **NVDA 交易拥挤度** 与**过去两周三阶段演化**的开源研究模块：将**算术张量几何 / Strassen–CVZ 量子泛函（模-1 约化密度矩阵导线份额）**的高阶多体耦合视角，与经典的**期权微观结构（GEX、Zero-Gamma Flip、25d Skew、Speculative Churn、Dispersion、2x 杠杆 ETF 资金流）**结合起来，识别传统二阶相关性 / PCA 容易遗漏的“表面分散、尾部同源”隐性拥挤。

![NVDA 股价 vs. 多维交易拥挤度演化](output/nvda_price_vs_crowding.png)

### 报告与交互可视化

- **截面全景报告（2026-12-18 基准）**：[docs/nvda_crowding_report.md](docs/nvda_crowding_report.md)
- **过去两周逐日与三阶段演化（2026-12-04 ~ 2026-12-18）**：[docs/nvda_2week_crowding_evolution.md](docs/nvda_2week_crowding_evolution.md)
- **离线交互式图表**：用浏览器直接打开 [output/nvda_crowding_chart.html](output/nvda_crowding_chart.html)（零外部 CDN 依赖，支持「近两周 / 近60日」切换、叠加层切换与十字准星悬停读数）

### 核心发现摘要

- **截面综合拥挤度（`2026-12-18`）**：`61.8 / 100`（`MODERATE_TO_ELEVATED`）
  - 传统二阶 `PCA1 = 73.3%`（60 日 `35.6%` 分位），`W=130` 三阶下行共爆仓张量（严格去对角线 `i ≠ j ≠ k`）中 `NVDA` **模-1 导线份额升至 `18.94%`（60 日 `98.8%` 分位）**，呈现 `+22.1 pp` 隐性高阶拥挤剪刀差。
- **过去两周三阶段演化**：
  1. `Phase 1 (12-04 ~ 12-09)` 破位去杠杆：TWS `IV` 触顶 `68.1%`（`99.2%` 分位），近远月倒挂 `+5.06pp`；
  2. `Phase 2 (12-10 ~ 12-16)` 二阶脱钩与 `$118.25` 出清抄底：合并 `P/C Vol` 砸穿至 `0.18`（近月 `12-31` 低至 `0.14`）；
  3. `Phase 3 (12-17 ~ 12-18)` V 型逼空与导线翻多：`W=65` 窗口中三阶上行逼空强度两天暴涨 `5.2x`（`7.63 → 39.32`），`NVDA` 上行导线份额升至 `17.09%`，但 `2027-01-15` `25d RR` 反而走负至 `-9.25%`（上方 Call IV 降温与谨慎对冲回归）。

### 复现方式

```bash
# 1. 拉取截面数据（需本地启动 IBKR TWS 7497 只读端口；TWS 不可用时部分模块可自动回退 yfinance）
python analyze_nvda_crowding.py

# 2. 拉取过去两周逐日演化数据（依赖 TWS 1h 期权历史 MIDPOINT/TRADES）
python analyze_nvda_2week_evolution.py

# 3. 仅基于本地 CSV 重绘高清静态图与 JSON Payload（无需连接 TWS）
python plot_nvda_crowding.py
```

---

## 6. Agent 插件与量化估值技能 (`.agents/`)

- **`trading-desk` 插件**（`.agents/plugins/trading-desk/`）：
  - `rules/AGENTS.md`：强制告警置顶、零心算/零伪造报价、快慢双轨交互、双阶段提交与模式隔离规则
  - `skills/trading-copilot/SKILL.md`：对话内交易副驾驶操作手册
  - `skills/trade-postmortem/SKILL.md`：基于 SQLite 台账的二阶泰勒 Greeks 归因与纪律反事实复盘
- **`reverse-dcf` 技能套件**（`.agents/skills/reverse-dcf*`）：
  - 总控流程、取数口径手册（`inputs`）、零依赖反推引擎 `reverse_dcf.py`（`engine`）与可证伪命题翻译框架（`thesis`）

---

## 目录结构

```text
.
├── trading_sys/                       # AI 辅助交易工作台核心引擎（Daemon / Execution / Guardian / Journal / MCP）
├── web/console.html                   # 本地 Web 控制台 UI
├── DESIGN.md                          # 交易系统架构与风控设计文档
├── trading_policy.toml                # 交易风控与运行策略配置
├── strangle_exit_guard.py             # QQQ 宽跨分级移动止盈/硬止损守护
├── iron_condor_exit_guard.py          # SOXX 窄翼 Iron Condor 双因子退出守护
├── option_pricer.py                   # BSM / CRR 期权定价、Greeks 与隐波反解引擎
├── option_pricer.html                 # 零外部依赖单文件期权定价器 Web UI
├── market_data.py                     # 无风险利率曲线与股息率同步工具
├── connect_tws.py                     # IBKR TWS 只读连接封装
├── fetch_qqq_options.py               # QQQ 期权历史行情抓取
├── analyze_straddle.py                # QQQ 开盘双买回测分析
├── fetch_entry_comparison.py          # QQQ 开盘 vs 收盘入场数据抓取
├── analyze_entry_comparison.py        # QQQ 开盘 vs 收盘入场对比分析
├── analyze_nvda_crowding.py           # NVDA 截面拥挤度主管道
├── analyze_nvda_2week_evolution.py    # NVDA 过去两周逐日演化分析
├── plot_nvda_crowding.py              # NVDA 拥挤度静态图与 JSON Payload 生成
├── test_option_pricer.py              # 期权定价器单元测试
├── test_strangle_exit_guard.py        # 宽跨退出守护单元测试
├── test_iron_condor_exit_guard.py     # Iron Condor 退出守护单元测试
├── test_trading_sys.py                # 交易系统集成与状态机单元测试
├── data/
│   ├── us_market_rates.json
│   ├── chains_meta.json / entry_strikes_map.json / qqq_*.csv / opt_*.csv
│   └── nvda_crowding/                 # NVDA 拥挤度原始与滚动 CSV
├── output/
│   ├── qqq_straddle_analysis.png / straddle_daily_*.csv / summary.json
│   ├── entry_open_vs_close.png / entry_daily_*.csv / entry_comparison_summary.json
│   ├── nvda_price_vs_crowding.png / nvda_crowding_chart.html / nvda_*.json
├── docs/
│   ├── nvda_crowding_report.md
│   └── nvda_2week_crowding_evolution.md
├── .agents/                           # Antigravity trading-desk 插件与 reverse-dcf 技能套件
└── requirements.txt                   # Python 第三方依赖清单
```

## 环境要求与单元测试

- **Python 3.11+**（`trading_sys/config.py` 依赖标准库 `tomllib`）
- 安装依赖：

```bash
pip install -r requirements.txt
```

- 运行全套单元测试：

```bash
python -m unittest test_option_pricer.py test_strangle_exit_guard.py test_iron_condor_exit_guard.py test_trading_sys.py -v
```

> **说明**：仓库已通过 `.gitignore` 排除运行期 SQLite 台账、守护进程日志、实时状态快照、私人交割单与本地复盘文档。所有研究数据与图表仅用于量化研究与工程探讨，不构成投资建议。

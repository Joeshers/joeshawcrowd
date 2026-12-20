# NVDA Multi-Dimensional & Higher-Order Tensor Trade Crowding (`joeshawcrowd`)

定量分析 **NVDA 交易拥挤度** 与**过去两周三阶段演化**的开源研究仓库：将**算术张量几何 / Strassen–CVZ 量子泛函（模-1 约化密度矩阵导线份额）**的高阶多体耦合视角，与经典的**期权微观结构（GEX、Zero-Gamma Flip、25d Skew、Speculative Churn、Dispersion、2x 杠杆 ETF 资金流）**结合起来，识别传统二阶相关性 / PCA 容易遗漏的“表面分散、尾部同源”隐性拥挤。

![NVDA 股价 vs. 多维交易拥挤度演化](output/nvda_price_vs_crowding.png)

## 报告与交互可视化

- **截面全景报告（2026-12-18 基准）**：[docs/nvda_crowding_report.md](docs/nvda_crowding_report.md)
- **过去两周逐日与三阶段演化（2026-12-04 ~ 2026-12-18）**：[docs/nvda_2week_crowding_evolution.md](docs/nvda_2week_crowding_evolution.md)
- **离线交互式图表**：用浏览器直接打开 [output/nvda_crowding_chart.html](output/nvda_crowding_chart.html)（零外部 CDN 依赖，支持「近两周 / 近60日」切换、叠加层切换与十字准星悬停读数）

## 核心发现摘要

- **截面综合拥挤度（`2026-12-18`）**：`61.8 / 100`（`MODERATE_TO_ELEVATED`）
  - 传统二阶 `PCA1 = 73.3%`（60 日 `35.6%` 分位），`W=130` 三阶下行共爆仓张量（严格去对角线 `i ≠ j ≠ k`）中 `NVDA` **模-1 导线份额升至 `18.94%`（60 日 `98.8%` 分位）**，呈现 `+22.1 pp` 隐性高阶拥挤剪刀差。
- **过去两周三阶段演化**：
  1. `Phase 1 (12-04 ~ 12-09)` 破位去杠杆：TWS `IV` 触顶 `68.1%`（`99.2%` 分位），近远月倒挂 `+5.06pp`；
  2. `Phase 2 (12-10 ~ 12-16)` 二阶脱钩与 `$118.25` 出清抄底：合并 `P/C Vol` 砸穿至 `0.18`（近月 `12-31` 低至 `0.14`）；
  3. `Phase 3 (12-17 ~ 12-18)` V 型逼空与导线翻多：`W=65` 窗口中三阶上行逼空强度两天暴涨 `5.2x`（`7.63 → 39.32`），`NVDA` 上行导线份额升至 `17.09%`，但 `2027-01-15` `25d RR` 反而走负至 `-9.25%`（上方 Call IV 降温与谨慎对冲回归）。

## 目录结构

```text
.
├── analyze_nvda_crowding.py          # 截面拥挤度主管道（期权链 GEX/Skew + 波动率/ETF + 7标的张量）
├── analyze_nvda_2week_evolution.py   # 过去两周逐日演化（TWS 1h 期权曲面 100% IV 反解 + W=130/W=65 归因）
├── plot_nvda_crowding.py             # 生成 220 DPI 静态三联图 PNG 与图表 JSON Payload
├── option_pricer.py                  # BSM / CRR 期权定价、Greeks 与隐波反解引擎
├── market_data.py                    # 无风险利率曲线与股息率同步工具
├── connect_tws.py                    # IBKR TWS 只读连接封装
├── data/
│   ├── us_market_rates.json
│   └── nvda_crowding/                # 原始与滚动计算 CSV（期权链、30m 收益、60日/两周时序）
├── output/
│   ├── nvda_crowding_summary.json
│   ├── nvda_2week_evolution.json
│   ├── nvda_plot_payload.json
│   ├── nvda_price_vs_crowding.png
│   └── nvda_crowding_chart.html
└── docs/
    ├── nvda_crowding_report.md
    └── nvda_2week_crowding_evolution.md
```

## 复现方式

```bash
pip install -r requirements.txt

# 1. 拉取截面数据（需本地启动 IBKR TWS 7497 只读端口；TWS 不可用时部分模块可自动回退 yfinance）
python analyze_nvda_crowding.py

# 2. 拉取过去两周逐日演化数据（依赖 TWS 1h 期权历史 MIDPOINT/TRADES）
python analyze_nvda_2week_evolution.py

# 3. 仅基于本地 CSV 重绘高清静态图与 JSON Payload（无需连接 TWS）
python plot_nvda_crowding.py
```

> **说明**：所有数据与图表仅用于量化研究与方法学探讨，不构成投资建议。

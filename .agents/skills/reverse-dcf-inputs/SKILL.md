---
name: reverse-dcf-inputs
description: 反推 DCF 的取数与口径手册：EV 桥的每一项怎么取、FCFF 双路公式与逐科目定义、TTM 三季拼装法、有效税率反算、周期股的重置基年（稳态 ≈ NOPAT）、收入口径反推、stub 双路法、cross-bar 天花板拆解，以及每项常见的偷懒做法和它会造成的偏差方向。
whenToUse: 在 `reverse-dcf` 流程的 Step 1–3 卡住时；需要判断某个科目该不该计入 EV / FCFF；财年滞后需要拼 TTM；标的处在周期顶部、FCF 口径明显失真；只有部分业务对应主题需要 stub 拆解；或要验证一个隐含增速是否会顶破 TAM 天花板。
---

# 取数与口径手册

本技能只管"把数字取对、口径配对"。公式与流程见 `reverse-dcf`。

---

## 1. EV 桥

$$EV = \underbrace{市值}_{收盘价 \times 流通股} + \underbrace{有息负债}_{短期借款+长期借款+债券+租赁负债} - \underbrace{现金}_{现金及等价物+可售债券证券}$$

| 项目 | 计入 EV？ | 说明 |
|---|---|---|
| 现金及等价物 | **减** | |
| 短期投资 / 可售债券证券 | **减** | 准现金 |
| 可售**权益**证券 | 通常 **不减** | 非经营性（对外股权投资），减了会低估 EV |
| 非流通/长期股权投资 | **不减** | 同上 |
| 有息负债（含租赁） | **加** | |
| 应付账款 / 预收款 | 不加 | 无息 |
| **客户预付存款（长期、可退）** | **加** | "伪装成现金的负债"，走融资性现金流；不加会低估 EV |

> **偷懒做法**：直接用财经网站的"企业价值"。它常把权益证券算进现金，且不处理类债务项。**自己算一遍。**

方向性偏差：
- 用市值代替 EV（净现金公司）→ 隐含增速**偏高**
- 忘加类债务项 → EV **偏低** → 隐含增速**偏低**

---

## 2. FCFF 双路

### 方法 A（首选）
$$FCFF \approx CFO - Capex + 税后利息支出$$
净现金公司税后利息可忽略；重债公司要加回。

**注意 Capex 的完整口径**：现金流量表"购置固定资产"之外，融资活动里"固定资产本金支付"（分期付款尾款）也要扣。

### 方法 B（教科书）
$$FCFF = NOPAT + D\&A - Capex - \Delta WC$$

| 科目 | 定义 | 常见坑 |
|---|---|---|
| **NOPAT** | $EBIT \times (1-\text{有效税率})$ | 用法定税率而非有效税率 |
| **EBIT** | 营业利润，**不含**利息、投资收益、汇兑 | 用"税前利润"当 EBIT |
| **D\&A** | 折旧+摊销（非现金，加回） | 漏掉摊销；或直接拿 EBITDA 当现金流 |
| **Capex** | 购置固定资产+无形资产的现金支出 | 只算 PP&E，漏无形资产 |
| **ΔWC** | $(\Delta AR + \Delta 存货 + \Delta 预付) - (\Delta AP + \Delta 应计 + \Delta 其他)$，正数=占用现金 | **最容易漏的一项**，见下 |

**有效税率反算**：$\text{有效税率} = \dfrac{\text{所得税费用}}{\text{税前利润}}$（用 TTM 或最新年度）。税收抵免多的公司（半导体、跨国）远低于法定税率，套法定税率会**严重低估** NOPAT。

### ΔWC 是两法分歧的元凶

两法差 < 5%：正常。差 > 20%：**一定是 ΔWC**。

诊断信号：

| 信号 | 含义 |
|---|---|
| 应收账款增速 >> 收入增速 | 账期拉长 or 渠道压货 → 现金流失 |
| DSO 天数上升（$AR/Revenue \times 365$） | 同上 |
| 存货增速 >> 收入增速 | 备货 or 滞销 |
| 应付账款几乎不涨 | 对供应商没有议价权 |
| CFO / 净利润 下降 | 利润没变成现金 |

**给出结论时必须说清**：这笔 ΔWC 是"永久流失"还是"账期时点"？前者要扣，后者会回补。这两者的差别能让隐含增速摆动 ±4pt。

---

## 3. TTM 拼装

$$\text{TTM} = \text{FY 全年} - \text{上年同期累计} + \text{本年累计}$$

**触发条件**：财年结束距今 > 1 个季度，或最新季报已出但年报未出。

| 数据源 | 用法 |
|---|---|
| SEC XBRL `companyconcept` API | 美股最干净：`https://data.sec.gov/api/xbrl/companyconcept/CIK##########/us-gaap/<Tag>.json` |
| 公司 IR 的 8-K / supplemental | 资产负债表、营运资本变动明细只有这里全 |
| Yahoo `fundamentals-timeseries` | 非美股常用：`trailingTotalRevenue` / `trailingFreeCashFlow` 等直接给 TTM |
| 公司季报 | 兜底 |

**坑**：
- `10-K` 里的 9 个月数字会被标成 `fp: FY`，要按 `start`/`end` 去重
- 财年不是自然年（NVIDIA 1 月底、美光 8 月底）时，别拿自然年数据混
- 单季 = 本年累计 − 上季累计，不要直接抄"季度数据"

---

## 4. 周期股：FCF 口径失效怎么办

**症状**：隐含 CAGR 变成负数；终值占比突然跌到 40% 以下；EV/EBITDA 掉到行业区间下沿。

**因为**：$FCFF_0$ 站在周期顶部，把顶部的现金流当永续起点。

### 解法一：重置到稳态（最干净）

$$稳态下\ Capex \approx D\&A,\ \Delta WC \approx 0 \Rightarrow \boxed{FCFF \approx NOPAT}$$

$$FCFF_{\text{重置}} = \text{TTM 收入} \times \text{重置营业利润率} \times (1-\text{有效税率})$$

扫一遍利润率，找出**隐含增速由正转负的那个点**——那就是市场隐含的"中周期利润率"。这个数有具体含义，可以被辩驳，是周期股分析里最值钱的输出。

### 解法二：反解可持续 FCF

固定 $g_1 = 0$，二分反解让 $EV$ 成立的 $FCFF$：

$$\text{可持续 } FCFF = f^{-1}(EV,\, g_1=0)$$

再换算成营业利润率，和 TTM 实际比。

### 解法三：收入口径

见下节。

> **周期股必报**：TTM 实际利润率 vs 历史区间 vs 隐含中周期利润率三者并列。只剩一个 CAGR 数字是没有信息量的。

---

## 5. 收入口径反推

**用于**：FCF 为负、或 capex 大幅波动导致 FCF 失去代表性（如 capex 一年翻倍）。

$$EV = \sum_{t=1}^{10}\frac{Rev_0(1+g)^t \cdot m_t}{(1+WACC)^t} + \frac{m \cdot Rev_0(1+g)^{10} \cdot m_{10}}{(1+WACC)^{10}}$$

其中 $m_t = m_0 + (m_{\text{target}} - m_0)\cdot t/10$（线性收敛）。

**为什么有用**：FCFF 口径默认"今天的现金流是正常起点"；收入口径把"现金流什么时候恢复正常"单独拎出来当一个变量。capex 剧烈波动期，后者更接近市场真实在想的事。

**坑**：$m_{\text{target}}$ 是你选的，不是市场告诉你的。必须做敏感性。

---

## 6. stub 双路法

**用于**：公司里只有一部分业务是主题（Google Cloud、Salesforce Agentforce、信越硅片、Marvell 的定制 ASIC）。

$$\text{主题业务的隐含 } EV = \text{总市值} - \underbrace{\text{非主题业务按成熟倍数估的价值}}_{\text{倍数} \times \text{非主题收入或利润}}$$

再拿这个 stub 反推主题业务的 CAGR。

**优雅之处**：锚定的是市场给的 stub 估值（硬数），主题业务的收入基数只决定增速怎么分配，不决定终值。所以基数估错 50% 对结论影响很小（< 0.1pt）。

**命门**：非主题业务倍数没有客观答案。**必须做倍数敏感性**。

**副产品**：如果 stub 算出来是**负的**，说明市场不但没给主题业务溢价，反而在打折——这本身就是重要信号（例：按席位收费的 SaaS 被 agent 反噬）。

---

## 7. cross-bar 天花板校验

$$(1+\text{收入 CAGR}) = (1+\text{TAM 增速}) \times (1+\text{Mix 溢价}) \times (1+\text{净份额变化})$$

因为 bar 是从 FCF 反推的，还要加回 margin 扩张：
$$\text{可达 FCF CAGR} \approx \text{可达收入 CAGR} + \text{margin 年化扩张}$$

三项分别是：
- **TAM 增速**：所在细分市场整个盘子的长期增速（查第三方上限）
- **Mix 溢价**：重仓在增长更快的细分（先进封装、键合）额外拿到的
- **净份额变化**：在每个格子里抢到或丢掉的份额，年化

**为什么相乘不相加**：复利叠加，增速大时相加会低估。

**把 bar 和天花板并排**，看要跨过 bar 需不需要某个变量冲出历史区间。

**两个警告**：
1. 工具只能告诉你**有缺口**，不能告诉你缺口该往哪边补（bar 太高？份额能超预期？margin 能超预期？TAM 保守？四个都自洽）。
2. **用公司自己的 TAM 论证它自己的估值 = 循环论证**。第三方口径和公司口径之间那十几个百分点的差，本身就是该被讨论的对象。

---

## 8. 数据源速查

| 需要 | 源 |
|---|---|
| 美股财报原始科目 | `data.sec.gov/api/xbrl/companyconcept/CIK##########/us-gaap/<Tag>.json` |
| 美股公告原文（8-K 附件、supplemental） | `sec.gov/Archives/edgar/data/<CIK>/<accession>/` |
| 全球股价 / 52 周区间 | `query1.finance.yahoo.com/v8/finance/chart/<TICKER>?range=1y&interval=1d` |
| 年报/季报/TTM 汇总（含非美股） | `query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/<TICKER>?type=<type>` |
| 港股/韩股/日股代码 | `.HK` / `.KS` / `.T` 后缀 |
| 汇率 | `KRW=X`、`JPY=X`、`HKD=X` |
| ERP / 行业 β / 国别风险溢价 | Damodaran 官网数据集 |

**Yahoo 注意**：`v7/quote` 与 `quoteSummary` 需要 crumb，常 401；`v8/chart` 和 `fundamentals-timeseries` 免鉴权可用。取不到时改走 chart + fundamentals-timeseries。

**取数必记**：价格日期、报表期间、汇率日期。三者缺一，结论就不可复现。

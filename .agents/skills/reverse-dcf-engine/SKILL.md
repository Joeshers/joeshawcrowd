---
name: reverse-dcf-engine
description: 反推 DCF 的计算引擎：附带零依赖脚本 reverse_dcf.py 的六个子命令（solve / ev / table / base / wacc / mult），用于反解隐含 CAGR、正推 EV、出 CAGR×WACC 敏感性矩阵、扫基年口径、自下而上搭 WACC、以及倍数与 DCF 互译。也包含复算他人分析结果的标准动作与读数判读规则。
whenToUse: 手上有 EV 与基年 FCFF 需要反解隐含增速时；需要出敏感性矩阵做横向/纵向敏感度对比时；要一次性对比多个基年口径的读数极差时；要判断"这个倍数隐含多少永续增长"或"这个 WACC 是怎么搭出来的"时；或要复现某篇分析文章的结论并定位差异来源时。
---

# 计算引擎

脚本：`scripts/reverse_dcf.py`（纯标准库，无第三方依赖）。

```bash
python scripts/reverse_dcf.py <子命令> [参数...]
```

**单位自洽**：`--fcf` 与 `--ev` 必须是同一单位（都填「十亿」或都填「万亿」）。脚本只做比值运算，单位不影响结果，但**报告里必须写明单位**。

---

## 六个子命令

### `solve` — 已知 EV，反解隐含 CAGR

```bash
python scripts/reverse_dcf.py solve --fcf 147.1 --ev 3004 --wacc 0.1347 --exit 15
```

```
口径            : Exit 15x 终值倍数，显性期 10 年
基年 FCFF       : 147.10
目标 EV         : 3,004.00   WACC = 13.47%
→ 隐含显性期 CAGR : 10.67%
  ├ 第10年 FCFF      : 405.41（2.8x 基年）
  ├ 未折现终值        : 6,081.13
  └ 终值现值占 EV     : 57.2%
```

`--g2 0.025` 换 Gordon 口径；`--years` 改显性期（默认 10）。

### `ev` — 已知 g，正推 EV（做正向校验）

```bash
python scripts/reverse_dcf.py ev --fcf 147.1 --g1 0.1067 --ev 3004 --wacc 0.1347 --exit 15
```

### `table` — 敏感性矩阵 + 反解

```bash
python scripts/reverse_dcf.py table --fcf 100.2 --ev 765 --wacc 0.1073 --exit 15
```

纵轴显性期 CAGR，横轴终值参数。`*` 标记落在实际 EV ±2% 的格子。

**读法（关键）**：

| 方向 | 含义 | 典型结论 |
|---|---|---|
| **同一行**（同一 CAGR，扫终值参数） | 终值假设的杠杆 | 通常差异温和（±40%） |
| **同一列**（同一终值参数，扫 CAGR） | 显性期增长的杠杆 | 通常差异巨大（2–6 倍） |

⇒ **显性期 CAGR 的敏感度远大于永续 g。**所以"质疑永续 3% 太激进"往往打偏了，该质疑的是"未来十年真能稳 X% 吗"。

⚠ 允许纵轴为负：周期股/高位标的会出现负 CAGR 才是价格的正确读数，**不要**为了好看把范围截掉。

### `base` — 基年敏感性（最容易被偷懒的一步）

```bash
python scripts/reverse_dcf.py base --ev 3004 --wacc 0.1347 --exit 15 \
  --cands "FY26实际:96.7" "TTM主口径:147.1" "ΔWC中性:192.2" "FY27E:190.7"
```

输出每个口径的读数 + **极差**。极差是这个方法的诚实度指标：

| 极差 | 判读 |
|---|---|
| < 5pt | 结论稳健，可放心报单一数 |
| 5–15pt | 常见。必须并列报，并说明为什么选主口径 |
| > 15pt | 基年选择比模型本身重要。改走收入口径或重置基年 |

### `wacc` — 两种模式

**模式 A：build（给 `--beta`）**
```bash
python scripts/reverse_dcf.py wacc --fcf 1 --ev 1 --rf 0.035 --erp 0.06 \
  --beta 1.232 --rd 0.05 --tax 0.22 --mktcap 784.9 --debt 18.1
```
```
Re = Rf 3.50% + β 1.23 × ERP 6.00% = 10.89%
Rd(税后) = 5.00% × (1-22.0%) = 3.90%
权重：We 97.75% / Wd 2.25%
→ WACC = 10.73%
```

**模式 B：反解（给 `--g1`，不给 `--beta`）** — 求"要让 EV 成立，需要多高的 WACC"。

### `mult` — 倍数 ↔ DCF 互译

```bash
python scripts/reverse_dcf.py mult --mult 15 --wacc 0.1073
```

输出三样东西：
1. $EV/NOPAT = (1-g/ROIC)/(WACC-g)$ 的 g×ROIC 矩阵
2. **反解**：15x 需要多高的永续 g（各 ROIC 假设下）
3. 两个锚：**零增长锚 $1/WACC$**、**ROIC→∞ 极限 $WACC - 1/倍数$**

**这张表的两个常被忽略的事实**：
- ROIC = WACC 那一列，**不管 g 是多少，倍数恒为 $1/WACC$**——增长完全不创造价值
- g 从 6% 到 8% 只差 2pt，但 ROIC=30% 那列倍数能从 20 倍跳到 36.7 倍

---

## 复算他人分析的标准动作

**这是本技能最高频的用法：先复现，再换口径。**

1. **先用他的输入原样跑一遍**，确认模型对得上。对不上说明口径不同（Gordon vs Exit、显性期年数、单位），先统一再谈差异。
2. **逐项替换**，每次只换一个变量：

```python
from reverse_dcf import solve_g1
base = solve_g1(OLD_EV, OLD_FCF, OLD_WACC, 10, exit_mult=15)   # 基准
g_ev   = solve_g1(NEW_EV, OLD_FCF, OLD_WACC, 10, exit_mult=15) # 只换 EV
g_fcf  = solve_g1(OLD_EV, NEW_FCF, OLD_WACC, 10, exit_mult=15) # 只换基年
g_wacc = solve_g1(OLD_EV, OLD_FCF, NEW_WACC, 10, exit_mult=15) # 只换 WACC
```

3. **做成归因表**，标每个变量的贡献 pt。这是全篇最有信息量的表——它说明隐含预期变化是分子、分母还是折现率驱动的。

**注意非线性**：三项单独贡献之和 ≠ 全部替换的结果。**不要做加法凑数**，直接并列呈现。

---

## 作为模块调用

```python
from reverse_dcf import ev_two_stage, solve_g1, solve_wacc, wacc_build, mult_from_dcf, solve_g_from_mult

ev, fcf_end, tv, tv_ratio = ev_two_stage(fcf0=100.2, g1=0.05, wacc=0.1073,
                                          years=10, exit_mult=15)
g = solve_g1(target_ev=765, fcf0=100.2, wacc=0.1073, years=10, g2=0.025)
```

函数签名：

| 函数 | 说明 |
|---|---|
| `ev_two_stage(fcf0, g1, wacc, years=10, g2=None, exit_mult=None)` | 返回 `(EV, 第N年FCFF, 未折现终值, 终值占EV比例)`。`g2` 与 `exit_mult` 二选一 |
| `solve_g1(target_ev, fcf0, wacc, years, g2=..., exit_mult=...)` | 二分反解 `g1` |
| `solve_wacc(target_ev, fcf0, g1, ...)` | 二分反解 WACC |
| `wacc_build(rf, erp, beta, rd, tax, mktcap=, debt=)` | 返回 `(WACC, Re, Rd税后, We, Wd)` |
| `mult_from_dcf(g, roic, wacc)` | `EV/NOPAT` |
| `solve_g_from_mult(mult, roic, wacc)` | 反解永续 g |

**单位**：函数只看比值，`fcf0` 与 `target_ev` 同单位即可。
**边界**：`g2 >= wacc` 会抛 `ValueError`；`fcf0 <= 0` 时 `solve_g1` 抛错（提示改用收入口径）。

---

## 输出前自检

- [ ] `--fcf` 和 `--ev` 同单位
- [ ] WACC 与现金流币种一致（韩国公司用韩国 Rf）
- [ ] 报价日期写进报告
- [ ] 至少跑了六种终值口径，不只一个数
- [ ] 跑了 `base`，报了极差
- [ ] 跑出来的 CAGR 如果是负数，先别怀疑代码——先查基年是不是站在周期顶部

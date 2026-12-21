#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
reverse_dcf.py — 反推 DCF 计算器（复现知乎专栏《美股反向DCF系列》的口径）

核心：正向 DCF 给定 g 求 EV；反推 DCF 给定市场的 EV，反解隐含 g。

用法示例
--------
# 1) SK海力士：Gordon 两阶段，打印他文章里那张敏感性表
python reverse_dcf.py table --fcf 22.4 --ev 1189 --wacc 0.1176 --g2 0.025

# 2) 单点反解（SK海力士口径）
python reverse_dcf.py solve --fcf 22.4 --ev 1189 --wacc 0.1176 --g2 0.025

# 3) Alphabet：Exit Multiple 口径
python reverse_dcf.py solve --fcf 197.5 --ev 32800 --wacc 0.1006 --exit 15 --unit 亿

# 4) 基年敏感性：同一个 EV，换不同基年 FCFF
python reverse_dcf.py base --ev 32800 --wacc 0.1006 --exit 15 \
    --cands "TTM:197.5" "TTM+罚款:249.5" "TTM+罚款+库存:358.5" "Q2的TTM:5330" "FY25:7300"

# 5) 倍数 <-> DCF 互译：25 倍 EV/NOPAT 隐含多少永续 g
python reverse_dcf.py mult --mult 25 --wacc 0.11 --roic 0.20

# 6) 给定 g 正推 EV（做正向校验）
python reverse_dcf.py ev --fcf 197.5 --g1 0.363 --wacc 0.1006 --exit 15
"""
import argparse
import sys

# Windows 控制台默认 GBK，强制 UTF-8 免得中文乱码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def ev_two_stage(fcf0, g1, wacc, years=10, g2=None, exit_mult=None):
    """两阶段 DCF：10 年显性期（FCFF 按 g1 复合），终值用 Gordon 或 Exit Multiple。
    返回 (EV, 第N年FCFF, 未折现终值, 终值现值占EV比例)。
    """
    if exit_mult is None and g2 is None:
        raise ValueError("必须给 g2（Gordon）或 exit_mult（退出倍数）之一")
    if g2 is not None and g2 >= wacc:
        raise ValueError("Gordon 永续增长率必须小于 WACC")

    pv_explicit = 0.0
    for t in range(1, years + 1):
        f = fcf0 * (1 + g1) ** t
        pv_explicit += f / (1 + wacc) ** t

    f_end = fcf0 * (1 + g1) ** years
    if exit_mult is not None:
        tv = exit_mult * f_end
    else:
        tv = f_end * (1 + g2) / (wacc - g2)

    pv_tv = tv / (1 + wacc) ** years
    ev = pv_explicit + pv_tv
    return ev, f_end, tv, (pv_tv / ev if ev else float("nan"))


def solve_g1(target_ev, fcf0, wacc, years=10, g2=None, exit_mult=None,
             lo=-0.95, hi=6.0, iters=400):
    """二分法反解显性期 CAGR。EV 对 g1 单调递增，所以二分一定收敛。"""
    if fcf0 <= 0:
        raise ValueError("基年 FCFF 为负/为零时 FCF 口径反推失效，请改用收入口径")
    for _ in range(iters):
        mid = (lo + hi) / 2
        v = ev_two_stage(fcf0, mid, wacc, years, g2, exit_mult)[0]
        if v < target_ev:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def solve_wacc(target_ev, fcf0, g1, years=10, g2=None, exit_mult=None,
               lo=1e-4, hi=0.99, iters=400):
    """反解隐含 WACC（EV 对 WACC 单调递减）。"""
    for _ in range(iters):
        mid = (lo + hi) / 2
        try:
            v = ev_two_stage(fcf0, g1, mid, years, g2, exit_mult)[0]
        except ValueError:
            lo = mid
            continue
        if v > target_ev:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def wacc_build(rf, erp, beta, rd, tax, we=None, wd=None, mktcap=None, debt=None):
    """自下而上搭 WACC：Re = Rf + β×ERP；Rd 税后；权重用市值法。"""
    re_ = rf + beta * erp
    rd_at = rd * (1 - tax)
    if we is None or wd is None:
        if mktcap is None or debt is None:
            raise ValueError("要么给 we/wd，要么给 mktcap/debt")
        tot = mktcap + debt
        we, wd = mktcap / tot, debt / tot
    return we * re_ + wd * rd_at, re_, rd_at, we, wd


def mult_from_dcf(g, roic, wacc):
    """McKinsey 关键价值驱动式：EV/NOPAT = (1 - g/ROIC) / (WACC - g)"""
    if abs(roic - wacc) < 1e-12:
        return 1.0 / wacc          # ROIC = WACC 时，增长不创造价值，倍数恒为 1/WACC
    return (1 - g / roic) / (wacc - g)


def solve_g_from_mult(mult, roic, wacc, lo=1e-6, hi=None, iters=400):
    """反解：想要 X 倍 EV/NOPAT，需要多少永续 g。"""
    hi = wacc - 1e-6 if hi is None else hi
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mult_from_dcf(mid, roic, wacc) < mult:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# --------------------------------------------------------------------------- #
def _fmt_pct(x):
    return f"{x*100:7.2f}%"


def cmd_solve(a):
    if a.exit is not None:
        mode, kw = f"Exit {a.exit:g}x 终值倍数", {"exit_mult": a.exit}
    else:
        mode, kw = f"Gordon 永续 g={a.g2*100:.2f}%", {"g2": a.g2}
    g = solve_g1(a.ev, a.fcf, a.wacc, a.years, **kw)
    ev, f_end, tv, tv_ratio = ev_two_stage(a.fcf, g, a.wacc, a.years, **kw)
    print(f"口径            : {mode}，显性期 {a.years} 年")
    print(f"基年 FCFF       : {a.fcf:,.2f}")
    print(f"目标 EV         : {a.ev:,.2f}   WACC = {a.wacc*100:.2f}%")
    print(f"→ 隐含显性期 CAGR : {g*100:.2f}%")
    print(f"  ├ 第{a.years}年 FCFF      : {f_end:,.2f}（{f_end/a.fcf:.1f}x 基年）")
    print(f"  ├ 未折现终值      : {tv:,.2f}")
    print(f"  └ 终值现值占 EV   : {tv_ratio*100:.1f}%")


def cmd_ev(a):
    kw = {"exit_mult": a.exit} if a.exit is not None else {"g2": a.g2}
    ev, f_end, tv, tv_ratio = ev_two_stage(a.fcf, a.g1, a.wacc, a.years, **kw)
    print(f"正向 DCF：第{a.years}年 FCFF={f_end:,.2f}  终值={tv:,.2f}")
    print(f"→ EV = {ev:,.2f}   终值占 EV {tv_ratio*100:.1f}%")


def cmd_table(a):
    """敏感性表：纵轴显性期 CAGR，横轴永续 g（或退出倍数）。"""
    if a.exit is not None:
        cols = [a.exit]
        col_name = "Exit"
    else:
        cols = [0.01, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05]
        col_name = "g2"
    rows = [0.00, 0.05, 0.10, 0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.32, 0.40]

    print(f"目标 EV = {a.ev:,.0f}  基年 FCFF = {a.fcf:,.2f}  WACC = {a.wacc*100:.2f}%  "
          f"显性期 {a.years} 年")
    print(f"{'CAGR\\' + col_name:<10}" + "".join(f"{c*100 if col_name=='g2' else c:>9.1f}"
                                                 + ("%" if col_name == "g2" else "x")
                                                 for c in cols))
    for g1 in rows:
        line = f"{g1*100:>7.1f}%  "
        for c in cols:
            kw = {"g2": c} if col_name == "g2" else {"exit_mult": c}
            v = ev_two_stage(a.fcf, g1, a.wacc, a.years, **kw)[0]
            mark = " *" if abs(v - a.ev) / a.ev < 0.02 else "  "
            line += f"{v:>9,.0f}{mark}"
        print(line)
    print("（* = 落在实际 EV 的 ±2% 内，即市场隐含的那条对角线上）")

    kw = {"exit_mult": a.exit} if a.exit is not None else {"g2": a.g2}
    g = solve_g1(a.ev, a.fcf, a.wacc, a.years, **kw)
    ev, f_end, tv, tv_ratio = ev_two_stage(a.fcf, g, a.wacc, a.years, **kw)
    print(f"\n反解结果（{col_name}={kw.get('g2', a.exit)}）: 隐含 CAGR = {g*100:.2f}%  "
          f"终值占 EV {tv_ratio*100:.0f}%  第{a.years}年 FCFF={f_end:,.0f}"
          f"（{f_end/a.fcf:.1f}x）")


def cmd_base(a):
    """同一个 EV / WACC，只换基年 FCFF —— 系列里最致命的那个杠铃。"""
    kw = {"exit_mult": a.exit} if a.exit is not None else {"g2": a.g2}
    print(f"目标 EV = {a.ev:,.0f}  WACC = {a.wacc*100:.2f}%  "
          f"口径 = {'Exit %gx' % a.exit if a.exit is not None else 'Gordon %g%%' % (a.g2*100)}")
    print(f"{'基年口径':<24}{'基年FCFF':>14}{'隐含CAGR':>12}")
    out = []
    for c in a.cands:
        if ":" not in c:
            raise SystemExit(f"格式应为 名称:数值，收到 {c!r}")
        name, val = c.rsplit(":", 1)
        val = float(val)
        try:
            g = solve_g1(a.ev, val, a.wacc, a.years, **kw)
            out.append((name, val, g))
            print(f"{name:<24}{val:>14,.2f}{g*100:>11.2f}%")
        except ValueError as e:
            print(f"{name:<24}{val:>14,.2f}{'不适用':>12}  ({e})")
    if len(out) > 1:
        spread = (max(x[2] for x in out) - min(x[2] for x in out)) * 100
        print(f"\n读数极差：{spread:.1f} 个百分点 —— 基年选错的杀伤力就是这么来的。")


def cmd_wacc(a):
    if a.beta is not None:
        w, re_, rd_at, we, wd = wacc_build(a.rf, a.erp, a.beta, a.rd, a.tax,
                                           mktcap=a.mktcap, debt=a.debt)
        print(f"Re = Rf {a.rf*100:.2f}% + β {a.beta:.2f} × ERP {a.erp*100:.2f}% = {re_*100:.2f}%")
        print(f"Rd(税后) = {a.rd*100:.2f}% × (1-{a.tax*100:.1f}%) = {rd_at*100:.2f}%")
        print(f"权重：We {we*100:.2f}% / Wd {wd*100:.2f}%")
        print(f"→ WACC = {w*100:.2f}%")
        return
    if a.g1 is None:
        raise SystemExit("反解 WACC 需要同时给出 --g1")
    kw = {"exit_mult": a.exit} if a.exit is not None else {"g2": a.g2}
    w = solve_wacc(a.ev, a.fcf, a.g1, a.years, **kw)
    print(f"给定 EV={a.ev:,.0f}、基年FCFF={a.fcf:,.2f}、CAGR={a.g1*100:.2f}%")
    print(f"→ 隐含 WACC = {w*100:.2f}%")


def cmd_mult(a):
    print(f"EV/NOPAT = (1 - g/ROIC) / (WACC - g)   [WACC={a.wacc*100:.1f}%]")
    roics = [0.10, 0.15, 0.20, 0.30, 0.50, 1.00]
    print(f"{'g\\ROIC':<8}" + "".join(f"{r*100:>9.0f}%" for r in roics))
    for g in [0.00, 0.02, 0.04, 0.06, 0.08]:
        print(f"{g*100:>5.1f}%  " + "".join(f"{mult_from_dcf(g, r, a.wacc):>10.1f}" for r in roics))

    print(f"\n反过来：{a.mult:g}x 需要多高的永续 g？")
    for r in roics:
        try:
            g = solve_g_from_mult(a.mult, r, a.wacc)
            print(f"  ROIC={r*100:>5.0f}%  ->  永续 g = {g*100:6.2f}%")
        except Exception:
            print(f"  ROIC={r*100:>5.0f}%  ->  无解")
    print(f"\n零增长锚：g=0 时无论 ROIC 多高，倍数 = 1/WACC = {1/a.wacc:.2f}x")
    print(f"ROIC→∞ 极限：g = WACC - 1/倍数 = {(a.wacc - 1/a.mult)*100:.2f}%")
    print(f"Gordon 暗含退出倍数：1/(WACC-g)，例如 WACC 12% + g 2.5% -> {1/(0.12-0.025):.1f}x")


def build_parser():
    p = argparse.ArgumentParser(description="反推 DCF 计算器", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, need_g=True):
        sp.add_argument("--fcf", type=float, help="基年 FCFF（与 EV 同单位）")
        sp.add_argument("--ev", type=float, help="企业价值 EV（= 市值 + 有息负债 - 现金）")
        sp.add_argument("--wacc", type=float, default=0.10, help="折现率，默认 0.10")
        sp.add_argument("--years", type=int, default=10, help="显性期年数，默认 10")
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--g2", type=float, default=0.025, help="Gordon 永续 g，默认 0.025")
        g.add_argument("--exit", type=float, help="改用 Exit Multiple 终值（如 15 = EV/FCFF 15x）")
        if need_g:
            sp.add_argument("--g1", type=float, help="显性期 CAGR")

    sp = sub.add_parser("solve", help="已知 EV，反解隐含 CAGR")
    common(sp, need_g=False)

    sp = sub.add_parser("ev", help="已知 g，正推 EV")
    common(sp, need_g=True)

    sp = sub.add_parser("table", help="敏感性表 + 反解")
    common(sp, need_g=False)

    sp = sub.add_parser("base", help="基年敏感性")
    common(sp, need_g=False)
    sp.add_argument("--cands", nargs="+", required=True, help='形如 "TTM:197.5"')

    sp = sub.add_parser("wacc", help="搭 WACC 或反解 WACC")
    common(sp, need_g=True)
    sp.add_argument("--rf", type=float, default=0.045, help="无风险利率，默认 0.045")
    sp.add_argument("--erp", type=float, default=0.055, help="股权风险溢价，默认 0.055")
    sp.add_argument("--beta", type=float, help="杠杆后 β（给了就走 build 模式）")
    sp.add_argument("--rd", type=float, default=0.05, help="税前债务成本，默认 0.05")
    sp.add_argument("--tax", type=float, default=0.21, help="有效税率，默认 0.21")
    sp.add_argument("--mktcap", type=float, help="股权市值（权重用）")
    sp.add_argument("--debt", type=float, help="有息负债（权重用）")

    sp = sub.add_parser("mult", help="倍数 ↔ DCF 互译")
    sp.add_argument("--mult", type=float, default=25, help="目标 EV/NOPAT 倍数，默认 25")
    sp.add_argument("--wacc", type=float, default=0.11)
    sp.add_argument("--roic", type=float, help="（保留）")
    return p


def main():
    a = build_parser().parse_args()
    if a.cmd in ("solve", "ev", "table") and (a.fcf is None or a.ev is None):
        raise SystemExit("需要 --fcf 和 --ev")
    if a.cmd == "base" and a.ev is None:
        raise SystemExit("需要 --ev（基年 FCFF 由 --cands 提供）")
    {"solve": cmd_solve, "ev": cmd_ev, "table": cmd_table,
     "base": cmd_base, "wacc": cmd_wacc, "mult": cmd_mult}[a.cmd](a)


if __name__ == "__main__":
    main()

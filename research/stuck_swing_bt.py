"""用户自己的做法（2026-12）：被深套的票"破罐子破摔"——涨了几天就卖，只有跌回卖价以下才买回，卖了绝不追高。
和"一直拿着"比，到底赚还是亏？（2026-12-14 定稿后才跑，分档写死）
范围：A股科技池（证监会 C39/I63/I64/I65；日均成交≥3000万、非ST、上市满250天）；ETF 另算（15只科技类ETF，Yahoo 日线清洗）。
起点：每个月第一个交易日，凡是收盘比一年最高收盘低30%以上（"深套"）的，都当作这天收盘时手里拿着它（资金1）。
做法（收盘出信号 → 下一个能成交的开盘成交；开盘在跌停价卖不出、在涨停价买不进、停牌，都顺延；每次买卖各扣0.15%）：
  卖的条件  U2 连涨2天 / U3 连涨3天 / U4 连涨4天 / P8 3天累计涨≥8%
  卖多少    全卖 / 卖一半
  买回      之后某天收盘低于卖出价 → 下一个能成交的开盘用卖出得到的钱全部买回；一直没跌回卖价以下就一直拿着现金（不追）
  买回之后  规则照旧，可以再卖
对照：一直拿着；起点就只拿"同样平均仓位"（所有起点同一个比例，事前能定）。
看 60 / 120 / 250 个交易日后：净收益（平均/中位/最差一成）、每日净值最大回撤、平均持股、卖出次数、卖了以后一直没买回的比例、
比一直拿着多赚多少（按起点月份的月度序列，Newey-West 和移动块自助取宽的95%区间）、四段（2016-07/2019-01/2021-11/2024-01 起）方向。
数据以前都看过，不称样本外。
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from ashare_swing_bt import world, pct
from ashare_top6_bt import prep, TECH, clean_etf, r3
from ashare_entry_bt import ci_overlap, BLOCKS

COST = 0.0015
HS = (60, 120, 250)
SELLS = {"U2": ("up", 2), "U3": ("up", 3), "U4": ("up", 4), "P8": ("cum", 0.08)}


def sell_sig(c, kind, k):
    r = np.r_[np.nan, c[1:] / c[:-1] - 1]
    if kind == "up":
        up = (r > 0).astype(int); run = np.zeros(len(c), int)
        for t in range(1, len(c)): run[t] = run[t - 1] + 1 if up[t] else 0
        return run >= k
    c3 = np.r_[np.full(3, np.nan), c[3:] / c[:-3] - 1]
    return np.nan_to_num(c3) >= k


def simulate(c, o, cs, cb, sig, i, end, frac):
    sh = 1.0 / c[i]; cash = 0.0; full = True; pend = None; sell_px = None
    eq = np.empty(end - i + 1); eq[0] = 1.0; ex = np.empty(end - i + 1); ex[0] = 1.0; ns = 0
    for k, t in enumerate(range(i + 1, end + 1), start=1):
        if pend == "S" and cs[t]:
            q = sh * frac; cash += q * o[t] * (1 - COST); sh -= q; full = False; sell_px = o[t]; ns += 1; pend = None
        elif pend == "B" and cb[t]:
            sh += cash * (1 - COST) / o[t]; cash = 0.0; full = True; pend = None
        eq[k] = sh * c[t] + cash; ex[k] = sh * c[t] / eq[k] if eq[k] > 0 else np.nan
        if pend is None and t < end:
            if full and sig[t]: pend = "S"
            elif not full and c[t] < sell_px: pend = "B"
    return eq, ex, ns, (not full)


def mdd(e):
    return float(np.min(e / np.maximum.accumulate(e) - 1))


def run(series, lab):
    rows = []
    for name, dates, c, o, cs, cb, elig in series:
        hi = pd.Series(c).rolling(250, min_periods=200).max().to_numpy(); T = len(c)
        first = np.r_[True, dates[1:].month != dates[:-1].month]
        sigs = {k: sell_sig(c, *v) for k, v in SELLS.items()}
        bidx = [(dates.searchsorted(pd.Timestamp(a)), dates.searchsorted(pd.Timestamp(b), side="right")) for a, b in BLOCKS]
        for i in np.where(first & elig)[0]:
            if i < 260 or not np.isfinite(c[i]) or c[i] > 0.70 * hi[i]: continue
            blk = next((kk for kk, (a, b) in enumerate(bidx) if a <= i < b), None)
            if blk is None: continue
            for H in HS:
                end = i + H
                if end >= T or end >= bidx[blk][1] + 0: continue          # 持有期不跨段
                p = c[i:end + 1] / c[i]
                r = dict(name=name, d=dates[i], blk=blk, H=H, hold=p[-1] - 1, hold_mdd=mdd(p))
                for sk in SELLS:
                    for fr, fn in ((1.0, "全卖"), (0.5, "卖一半")):
                        eq, ex, ns, out = simulate(c, o, cs, cb, sigs[sk], i, end, fr)
                        key = f"{sk}{fn}"
                        r[key] = eq[-1] - 1; r[key + "|mdd"] = mdd(eq); r[key + "|w"] = float(np.nanmean(ex[1:])); r[key + "|n"] = ns; r[key + "|out"] = out
                        r[key + "|path"] = p      # 给固定仓位对照用
                rows.append(r)
    D = pd.DataFrame(rows)
    if not len(D):
        print(f"\n######## {lab}：没有起点"); return D
    D["d"] = pd.to_datetime(D.d)
    print(f"\n######## {lab}：深套（比一年高点低30%以上）的'月初手里拿着' {int((D.H == 60).sum()):,} 次（{D[D.H == 60].name.nunique()} 只）")
    for H in HS:
        X = D[D.H == H].copy()
        if len(X) < 30: continue
        print(f"\n—— 看 {H} 个交易日（{len(X):,} 次）：一直拿着 平均 {pct(X.hold.mean())}，中位 {pct(X.hold.median())}，最差一成 {pct(X.hold.quantile(.1))}，最大回撤平均 {pct(X.hold_mdd.mean())}")
        out = []
        for sk in SELLS:
            for fn in ("全卖", "卖一半"):
                k = f"{sk}{fn}"; w = X[k + "|w"].mean()
                st = np.array([((1 - w) + w * pth)[-1] - 1 for pth in X[k + "|path"]])
                X["d1"] = X[k] - X.hold; X["d2"] = X[k] - st
                m1, l1, h1, _ = ci_overlap(X, "d1", L=max(2, H // 21 + 1)); m2, l2, h2, _ = ci_overlap(X, "d2", L=max(2, H // 21 + 1))
                row = {"做法": {"U2": "连涨2天", "U3": "连涨3天", "U4": "连涨4天", "P8": "3天涨8%"}[sk] + fn, "平均": pct(X[k].mean()), "中位": pct(X[k].median()),
                       "最差一成": pct(X[k].quantile(.1)), "回撤平均": pct(X[k + "|mdd"].mean()), "平均持股": f"{w:.0%}", "卖几次": f"{X[k + '|n'].mean():.1f}",
                       "到期还没买回": f"{X[k + '|out'].mean():.0%}", "比拿着": pct(X.d1.mean()), "区间": f"{pct(l1)}~{pct(h1)}" if np.isfinite(l1) else "—",
                       "比同仓位": pct(X.d2.mean()), "区间2": f"{pct(l2)}~{pct(h2)}" if np.isfinite(l2) else "—"}
                for b in range(4):
                    y = X[X.blk == b]; row[f"段{b + 1}"] = pct(y.d1.mean()) if len(y) >= 10 else "—"
                out.append(row)
        print(pd.DataFrame(out).to_string(index=False))
    return D


def stock_series(W, X):
    return [(W["codes"][j], W["dates"], W["adj"][:, j], X["aopen"][:, j], X["can_sell"][:, j], X["can_buy"][:, j], W["U"][:, j])
            for j in np.where(np.isin(W["ind"], list(TECH)))[0]]


def etf_series():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from market_data import load
    tks = ["512760.SS", "512480.SS", "588000.SS", "159995.SZ", "159801.SZ", "515050.SS", "515880.SS", "512720.SS",
           "515000.SS", "159939.SZ", "515980.SS", "159819.SZ", "512330.SS", "159807.SZ", "512980.SS", "159659.SZ"]
    d = load.us_daily(tks, start="2015-01-01"); out = []
    for t, x in d.groupby("ticker"):
        x = clean_etf(x.sort_values("date").set_index("date")); x = x[x.close > 0]
        if len(x) < 300: continue
        c = x.close.to_numpy(float); o = x.open.to_numpy(float); pre = np.r_[np.nan, c[:-1]]; lim = 0.2 if t.startswith("588") else 0.1
        cs = np.isfinite(o) & (o > r3(pre * (1 - lim)) + 0.0005); cb = np.isfinite(o) & (o < r3(pre * (1 + lim)) - 0.0005)
        out.append((t, x.index, c, o, cs, cb, np.ones(len(c), bool)))
    return out


if __name__ == "__main__":
    if os.environ.get("WHICH") == "etf":
        run(etf_series(), "科技类ETF")
    else:
        W = world("2015-01-01"); X = prep(W)
        D = run(stock_series(W, X), "A股科技池")
        D.drop(columns=[c for c in D.columns if c.endswith("|path")]).to_pickle("/tmp/_stuck_swing.pkl")

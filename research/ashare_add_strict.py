"""被套后"加仓规矩"严格重测（2026-12-14 定稿后才跑）。页面现在的规矩（research/holder3_bt.py 等，当时用收盘价成交、2021-11 起、没算涨跌停）：
  一只股票跌到一年高点的70%（被套约30%）之后，只有"全A等权在200日线下方 且 这只股票近60天没比全A多跌20%"时，
  才在一年高点×0.63、×0.56 各加1份（最多3份）；条件不满足就最多拿1份，多出来的在第一波反弹（这轮最低收盘×1.15）卖掉。
这里按严格口径重算：
  事件：同 holder_bt（第一次收盘≤一年高点×0.70，之前60天里有过≥0.75，同一只股票60天内不重复），2016-07 起；
  加仓：收盘第一次跌到价位 → 条件按那天收盘判断 → 第二天开盘买（开盘在涨停价买不进就顺延），每边0.15%；拿到事件后第 H 天收盘（H=250，另看120）；
  每份加仓的结果 = 这份钱的收益；另算"同一段时间买全A等权"的收益，相减 = 比大盘多赚多少（加仓的机会成本）；
  卖多余仓位：第一波反弹那天收盘按条件判断，第二天开盘能卖就卖；结果 = 留着这份到第 H 天的收益（为正说明卖掉吃亏）。
  区间：按事件月份取平均得月度序列，Newey-West(12) 和 12个月块自助取宽；分段按事件日期 2016-07~2018 / 2019~2021-10 / 2021-11~2023 / 2024~（每段末尾留 H 天）。
  股票池：全A、科技池（C39/I63/I64/I65）分开。数据都看过，不称样本外。
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from ashare_swing_bt import world
from ashare_top6_bt import prep, COST, TECH

SEGS = [("2016-07~2018", "2016-07-01", "2019-01-01"), ("2019~2021-10", "2019-01-01", "2021-11-01"), ("2021-11~2023", "2021-11-01", "2024-01-01"), ("2024~", "2024-01-01", "2030-01-01")]
pct = lambda v: "—" if v is None or not np.isfinite(v) else f"{v*100:+.1f}%"


def ci(df, col, L=12, B=2000, seed=5):
    x0 = df.groupby(df.d.dt.to_period("M"))[col].mean(); x = x0.to_numpy(float); n = len(x)
    if n < 2 * L: return np.nan, np.nan
    mu = x.mean(); e = x - mu; s = e @ e / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    se = np.sqrt(max(s, 0) / n); a1, b1 = mu - 1.96 * se, mu + 1.96 * se
    rng = np.random.default_rng(seed); nb = int(np.ceil(n / L)); bs = np.empty(B)
    for k in range(B):
        st = rng.integers(0, n, nb); ii = ((st[:, None] + np.arange(L)[None, :]).ravel() % n)[:n]; bs[k] = x[ii].mean()
    a2, b2 = np.percentile(bs, [2.5, 97.5])
    return (a1, b1) if (b1 - a1) >= (b2 - a2) else (a2, b2)


def events(W, X, H):
    dates = W["dates"]; adj = X["adj"]; U = W["U"]; T, N = adj.shape
    hi = pd.DataFrame(adj).rolling(250, min_periods=200).max().to_numpy()
    ew = np.asarray(W["ref"]["全A等权"], float); ma200 = pd.Series(ew).rolling(200, min_periods=150).mean().to_numpy()
    t0 = max(dates.searchsorted(pd.Timestamp("2016-07-01")), 260)
    adds, sells = [], []
    for j in range(N):
        c = adj[:, j]; ratio = c / hi[:, j]; last = -999; i = t0
        while i < T - H - 1:
            if U[i, j] and ratio[i] <= 0.70 and np.nanmax(ratio[i - 60:i]) >= 0.75 and i - last > 60:
                last = i; end = i + H; h0 = hi[i, j]
                cond = lambda t: bool(ew[t] < ma200[t] and ((c[t] / c[t - 60] - 1) - (ew[t] / ew[t - 60] - 1)) > -0.20)
                base = dict(j=j, d=dates[i], ind=W["ind"][j], cond0=cond(i))
                for lv in (0.63, 0.56):
                    hit = np.where(c[i + 1:end] <= h0 * lv)[0]
                    if not len(hit): continue
                    s = i + 1 + hit[0]; f = s + 1
                    while f < end and not X["can_buy"][f, j]: f += 1
                    if f >= end or not np.isfinite(X["aopen"][f, j]): continue
                    r = c[end] / X["aopen"][f, j] * (1 - COST) ** 2 - 1
                    m = ew[end] / ew[f - 1] - 1
                    adds.append({**base, "lv": lv, "cond": cond(s), "r": r, "mkt": m, "exc": r - m, "wait": s - i})
                L_ = c[i]; e1 = None
                for t in range(i + 1, end):
                    if not np.isfinite(c[t]): continue
                    L_ = min(L_, c[t])
                    if c[t] >= L_ * 1.15: e1 = t; break
                if e1 is not None:
                    f = e1 + 1
                    while f < end and not X["can_sell"][f, j]: f += 1
                    if f < end and np.isfinite(X["aopen"][f, j]):
                        r = c[end] / X["aopen"][f, j] - 1; m = ew[end] / ew[f - 1] - 1
                        sells.append({**base, "cond": cond(e1), "r": r, "mkt": m, "exc": r - m})
                i += 1; continue
            i += 1
    return pd.DataFrame(adds), pd.DataFrame(sells)


def show(df, title, H):
    if df.empty: print(f"\n{title}: 没有样本"); return []
    print(f"\n#### {title}（H={H}）")
    rows = []
    for lab, x in [("条件满足（规矩说加/留）", df[df.cond]), ("条件不满足（规矩说不加/卖）", df[~df.cond]), ("不分条件", df)]:
        if len(x) < 20: rows.append({"情况": lab, "样本": len(x)}); continue
        lo, hi = ci(x, "r"); elo, ehi = ci(x, "exc")
        row = {"情况": lab, "样本": len(x), "这份钱平均": pct(x.r.mean()), "区间": f"{pct(lo)}~{pct(hi)}", "中位": pct(x.r.median()),
               "亏的比例": f"{(x.r < 0).mean():.0%}", "比全A多": pct(x.exc.mean()), "比全A区间": f"{pct(elo)}~{pct(ehi)}"}
        for s, a, b in SEGS:
            y = x[(x.d >= a) & (x.d < b)]; row[s] = f"{pct(y.r.mean())}({len(y)})" if len(y) >= 10 else f"—({len(y)})"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    # 条件满足 − 不满足 的差，用月份配对
    a = df[df.cond].groupby(df.d.dt.to_period("M")).r.mean(); b = df[~df.cond].groupby(df.d.dt.to_period("M")).r.mean()
    both = pd.concat([a, b], axis=1, keys=["y", "n"]).dropna()
    if len(both) >= 24:
        dd = pd.DataFrame({"d": both.index.to_timestamp(), "x": both.y - both.n}); lo, hi = ci(dd, "x")
        print(f"   同一个月里 条件满足 − 不满足：{pct(dd.x.mean())}（{pct(lo)}~{pct(hi)}，{len(dd)} 个月两种都有）")
    return rows


if __name__ == "__main__":
    W = world("2015-01-01"); X = prep(W)
    for H in (250, 120):
        A, S = events(W, X, H)
        pd.to_pickle((A, S), f"/tmp/_add_strict_{H}.pkl")
        for pool, m in [("全A", lambda d: d.ind == d.ind), ("科技池", lambda d: d.ind.isin(TECH))]:
            show(A[m(A)], f"{pool}·加仓那一份", H)
            show(S[m(S)], f"{pool}·第一波反弹时多出来那份 如果留着", H)

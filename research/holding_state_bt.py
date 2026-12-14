"""持仓"从现在起"怎么看（2026-12-14，为沪电/工业富联/国泰半导体ETF定做法）：
科技池（C39/I63/I64/I65）每月第一个交易日抽样，状态按前一天收盘算、当天开盘买（涨停买不进顺延），每边0.15%，看60/120/250个交易日后：
  离一年高点跌多少（-40%以下 = 深跌，现在沪电-50%、富联-54%）× 近60天比全A等权多跌没多跌20% × 利润增速排名（前30%）× 全A等权在不在200日线下
结果 = 这只股票的收益，和同一段时间拿全A等权的差（"继续拿着它 vs 换成大盘"）。
区间：按月度序列 NW(12) 和 12个月块自助取宽；分段 2016-07~2018 / 2019~2021-10 / 2021-11~2023 / 2024~。数据都看过，不称样本外。
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from ashare_swing_bt import world
from ashare_top6_bt import prep, COST, TECH
from ashare_add_strict import ci, SEGS, pct


def build(H):
    W = world("2015-01-01"); X = prep(W); adj = X["adj"]; T, N = adj.shape
    F = pd.read_pickle("/home/claude/bt/_factors.pkl"); z = np.load("/home/claude/bt/_factor_base.npz", allow_pickle=True)
    R, Uf = z["R"], z["U"]; g = F["净利润增速"]
    hi = pd.DataFrame(adj).rolling(250, min_periods=200).max().to_numpy()
    ew = np.asarray(W["ref"]["全A等权"], float); ma200 = pd.Series(ew).rolling(200, min_periods=150).mean().to_numpy()
    tech = np.isin(np.asarray(W["ind"]), list(TECH)); dates = W["dates"]; rows = []
    for k, t in enumerate(R):
        if dates[t] < pd.Timestamp("2016-07-01") or t + H + 5 >= T: continue
        s = t - 1; m = W["U"][s] & tech & Uf[k] & np.isfinite(adj[s]) & np.isfinite(hi[s])
        gr = pd.Series(np.where(Uf[k], g[k], np.nan)).rank(pct=True).to_numpy()     # 全市场里的利润增速排名
        for j in np.where(m)[0]:
            f = t
            while f < t + 5 and not X["can_buy"][f, j]: f += 1
            if not X["can_buy"][f, j] or not np.isfinite(X["aopen"][f, j]): continue
            end = s + H; c = adj[:, j]
            if not np.isfinite(c[end]) or not np.isfinite(c[s - 60]): continue
            r = c[end] / X["aopen"][f, j] * (1 - COST) ** 2 - 1; mk = ew[end] / ew[f - 1] - 1
            rows.append(dict(d=dates[t], j=j, dd=c[s] / hi[s, j] - 1, rel60=(c[s] / c[s - 60] - 1) - (ew[s] / ew[s - 60] - 1),
                             gr=gr[j], down=ew[s] < ma200[s], r=r, exc=r - mk))
    return pd.DataFrame(rows)


def line(x, lab):
    if len(x) < 30: return {"情况": lab, "样本": len(x)}
    lo, hi = ci(x, "exc"); rlo, rhi = ci(x, "r")
    row = {"情况": lab, "样本": len(x), "月数": x.d.dt.to_period("M").nunique(), "这只平均": pct(x.r.mean()), "区间": f"{pct(rlo)}~{pct(rhi)}",
           "比全A等权": pct(x.exc.mean()), "比全A区间": f"{pct(lo)}~{pct(hi)}", "跑输全A的比例": f"{(x.exc < 0).mean():.0%}"}
    for s, a, b in SEGS:
        y = x[(x.d >= a) & (x.d < b)]; row[s] = f"{pct(y.exc.mean())}({len(y)})" if len(y) >= 15 else f"—({len(y)})"
    return row


if __name__ == "__main__":
    for H in (60, 120, 250):
        D = build(H); D.to_pickle(f"/tmp/_holding_state_{H}.pkl")
        deep = D.dd <= -0.40; selfw = D.rel60 <= -0.20; gh = D.gr >= 0.70
        out = [line(D, "科技池全部（基准）"), line(D[deep], "深跌（离一年高点−40%以下）"),
               line(D[deep & D.down], "深跌 + 全A在200日线下"),
               line(D[deep & selfw], "深跌 + 比全A多跌20%以上"), line(D[deep & ~selfw], "深跌 + 没比全A多跌20%"),
               line(D[deep & gh], "深跌 + 利润增速前30%"), line(D[deep & ~gh], "深跌 + 利润增速不在前30%"),
               line(D[deep & selfw & gh], "深跌 + 多跌20% + 增速前30%（沪电/富联现在这样）"),
               line(D[deep & selfw & gh & D.down], "同上 + 全A在200日线下（现在）")]
        print(f"\n#### H = {H} 个交易日")
        print(pd.DataFrame(out).to_string(index=False))

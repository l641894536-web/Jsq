"""小市值30只"全A等权跌破20日线清仓"刹车，严格口径重测（2026-12-14）。
原来（ashare_brake_small.py）：前一天收盘的信号用在当天（等于信号当天收盘成交）。这里：信号再晚一天（第二天全天才换仓，组合没有开盘价，用收盘近似，偏保守），
每次进出扣0.3%；对照"一直只拿同样比例"（= 刹车的平均持仓，事前能定）；分四段；区间按月度序列 NW(6) 和 6个月块自助取宽。数据都看过，不称样本外。"""
import os, sys
import numpy as np, pandas as pd
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ashare_brake_small.py")).read()
exec(src.split("ewi = (1 + ewr).cumprod()")[0])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma_brake_strict import ci_month, SEGS, pct
ewi = (1 + ewr).cumprod()
# 组合每天的 隔夜（前收→开盘）和 日内（开盘→收盘），用来算"第二天开盘换仓"
gap = pd.Series(np.nan, index=dates); intra = pd.Series(np.nan, index=dates)
with np.errstate(invalid="ignore", divide="ignore"):
    G = np.where(traded, P["open"] / P["preclose"] - 1, 0.0); I = np.where(traded, P["close"] / P["open"] - 1, 0.0)
for k in range(len(R)):
    idx = basket(k, 30); i_next = R[k + 1] if k + 1 < len(R) else T
    for t in range(R[k] + 1, min(i_next, T)):
        gap.iloc[t] = np.nanmean(G[t, idx]); intra.iloc[t] = np.nanmean(I[t, idx])
gap = gap.reindex(day.index).fillna(0); intra = intra.reindex(day.index).fillna(day)
def ann(x): return (1 + x).prod() ** (250 / len(x)) - 1
def mdd(x): e = (1 + x).cumprod(); return (e / e.cummax() - 1).min()
for w in (20, 60):
    for lag, lab in ((1, "原口径（信号当天收盘换）"), (1.5, "严格（第二天开盘换）"), (2, "更保守（第二天收盘换）")):
        raw = (ewi > ewi.rolling(w).mean()).astype(float)
        if lag == 1.5:
            new = raw.shift(1).reindex(day.index).fillna(0); old = raw.shift(2).reindex(day.index).fillna(0)
            x = (1 + gap) * 0 + old * gap + new * intra + 0 * day; sig = new
            x = x - (new - old).abs() * 0.003
        else:
            sig = raw.shift(int(lag)).reindex(day.index).fillna(0)
            x = day * sig - (sig - sig.shift(1)).abs().fillna(0) * 0.003
        wt = sig.mean(); fx = day * wt
        mu, lo, hi = ci_month(x - fx)
        segs = "  ".join(f"{s} {pct(ann(x[a:b]) - ann(fx[a:b]))}" for s, a, b in SEGS)
        print(f"{w}日线 {lab}: 平均持仓 {wt:.0%}，年化 {pct(ann(x))} 回撤 {pct(mdd(x))} | 一直拿 {pct(ann(day))} 回撤 {pct(mdd(day))} | 同比例 {pct(ann(fx))} 回撤 {pct(mdd(fx))} | 比同比例每月 {pct(mu)}（{pct(lo)}~{pct(hi)}）| 分段年化差 {segs}")

"""合约怎么避免爆仓（2026-12-15）：只看用户做的6个品种（AMD、美光、戴尔、SPCX 股票合约；黄金、白银），每个单独算。
数据：
  股票合约：币安合约1h（2026年开始上市，24小时交易，最多8个月） + 正股日线（Yahoo，2021-12起，含隔夜和财报跳空）；SPCX 只有合约。
  金银：Dukascopy 现货1h（2021-12起，24小时）+ 币安 XAUUSDT/XAGUSDT 1h 核对。
强平距离（逐仓）≈ 1/杠杆 − 维持保证金率；维持保证金率按 1% 算（偏保守；币安实际按档位，小仓位通常更低）。
  10倍 ≈ 9%，5倍 ≈ 19%，3倍 ≈ 32%，2倍 ≈ 49%。
"最多开几倍"的标准（先写死）：
  ① 95% 的时候，24小时低点（空单高点）外的止损 ≤ 强平距离的一半（止损先到、留出滑点余地）；
  ② 5年里最大的一次"一下子跳过去"（股票隔夜/周末/财报跳空、金银1小时内最大跳动）< 强平距离（跳空穿过止损也不至于直接爆仓）。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from market_data import load

MMR = 0.01
LEVS = [2, 3, 5, 10, 20]
liq = lambda L: 1 / L - MMR
START = "2021-12-15"


def hourly_stats(h, L=24):
    """h: 1h 数据（24小时）。每小时都当一个可能的开仓点。"""
    h = h.sort_values("ts").reset_index(drop=True); c, hi, lo = h.close.to_numpy(), h.high.to_numpy(), h.low.to_numpy(); n = len(h)
    lo24 = pd.Series(lo).rolling(L).min().to_numpy(); hi24 = pd.Series(hi).rolling(L).max().to_numpy()
    stopL = (c - lo24 * 0.999) / c; stopS = (hi24 * 1.001 - c) / c
    fwd = {}
    for k, nm in [(24, "1天"), (72, "3天")]:
        mlo = pd.Series(lo[::-1]).rolling(k, min_periods=1).min().to_numpy()[::-1]; mhi = pd.Series(hi[::-1]).rolling(k, min_periods=1).max().to_numpy()[::-1]
        mlo = np.r_[mlo[1:], np.nan]; mhi = np.r_[mhi[1:], np.nan]                       # 从下一根开始
        fwd[nm] = (np.maximum(0, 1 - mlo / c), np.maximum(0, mhi / c - 1))                 # 多单最大不利、空单最大不利
    rng24 = (pd.Series(hi).rolling(L).max() - pd.Series(lo).rolling(L).min()).to_numpy() / c
    jump = np.abs(np.r_[np.nan, np.maximum(np.abs(hi[1:] / c[:-1] - 1), np.abs(lo[1:] / c[:-1] - 1))])   # 1小时内离上一根收盘最远
    return dict(stopL=stopL, stopS=stopS, fwd=fwd, rng=rng24, jump=jump, ts=h.ts.to_numpy())


def daily_gaps(d):
    d = d.sort_values("date"); g = (d.open / d.close.shift(1) - 1).dropna()
    # 隔夜+第二天盘中最不利：拿过夜的多单从前收到第二天最低
    adv_l = (1 - d.low / d.close.shift(1)).dropna(); adv_s = (d.high / d.close.shift(1) - 1).dropna()
    return g, adv_l, adv_s, d.date.loc[g.index]


def judge(stop, gapmax):
    out = {}
    for L in LEVS:
        dL = liq(L)
        if dL <= 0: continue
        okstop = np.nanmean(stop <= dL / 2); out[L] = dict(okstop=okstop, okgap=gapmax < dL)
    best = max([L for L in out if out[L]["okstop"] >= 0.95 and out[L]["okgap"]], default=None)
    return out, best


def pct(x): return f"{x * 100:.1f}%"


if __name__ == "__main__":
    RES = {}
    yd = load.us_daily(["AMD", "MU", "DELL"], start=START); yd["date"] = pd.to_datetime(yd.date)
    for nm, perp, tk, dk in [("AMD", "AMDUSDT", "AMD", None), ("美光", "MUUSDT", "MU", None), ("戴尔", "DELLUSDT", "DELL", None), ("SPCX", "SPCXUSDT", None, None),
                             ("黄金", "XAUUSDT", None, "XAUUSD"), ("白银", "XAGUSDT", None, "XAGUSD")]:
        hp = load.binance("1h", perp); hp["ts"] = pd.to_datetime(hp.ts, utc=True)
        src = hp
        if dk:
            g = load.dukascopy(dk, start="2021-12"); g["ts"] = pd.to_datetime(g.ts, utc=True); src = g[g.ts >= pd.Timestamp(START, tz="UTC")]
        S = hourly_stats(src)
        r = dict(name=nm, src="Dukascopy 现货1h 2021-12起" if dk else f"币安合约1h {hp.ts.min():%Y-%m}起",
                 rng_med=np.nanmedian(S["rng"]), rng_90=np.nanpercentile(S["rng"], 90), rng_max=np.nanmax(S["rng"]),
                 stopL_med=np.nanmedian(S["stopL"]), stopL_90=np.nanpercentile(S["stopL"], 90), stopL_95=np.nanpercentile(S["stopL"], 95),
                 stopS_95=np.nanpercentile(S["stopS"], 95), jump_max=np.nanmax(S["jump"]), jump_at=str(pd.Timestamp(S["ts"][np.nanargmax(S["jump"])]))[:16])
        for h_, (aL, aS) in S["fwd"].items():
            r[f"adv{h_}_L99"] = np.nanpercentile(aL, 99); r[f"adv{h_}_Lmax"] = np.nanmax(aL); r[f"adv{h_}_S99"] = np.nanpercentile(aS, 99); r[f"adv{h_}_Smax"] = np.nanmax(aS)
            for L in LEVS:
                r[f"hit{h_}_{L}"] = float(np.nanmean(np.maximum(aL, aS) >= liq(L)))      # 多空取更坏的一边（不知道你开哪边）
                r[f"hitL{h_}_{L}"] = float(np.nanmean(aL >= liq(L))); r[f"hitS{h_}_{L}"] = float(np.nanmean(aS >= liq(L)))
        gapmax = r["jump_max"]
        if tk:
            gg, adl, ads, gd = daily_gaps(yd[yd.ticker == tk])
            top = gg.abs().sort_values(ascending=False).head(5)
            r["gap_top"] = [(str(pd.Timestamp(gd.loc[i]).date()), round(float(gg.loc[i]) * 100, 1)) for i in top.index]
            r["gap_max"] = float(gg.abs().max()); r["gap_n10"] = int((gg.abs() >= 0.10).sum()); r["gap_n5"] = int((gg.abs() >= 0.05).sum())
            r["ovn_L99"] = float(np.percentile(adl, 99)); r["ovn_Lmax"] = float(adl.max()); r["ovn_Smax"] = float(ads.max())
            gapmax = max(gapmax, r["gap_max"], r["ovn_Lmax"], r["ovn_Smax"])
            # 用日线算5年里"拿过夜一天"的不利波动去判断强平（股票合约周末/夜里币安照样交易，但大跳动主要在美股开盘）
            for L in LEVS: r[f"ovnhit_{L}"] = float(np.mean(np.maximum(adl.to_numpy(), ads.to_numpy()) >= liq(L)))
        stop_all = np.r_[S["stopL"], S["stopS"]]
        J, best = judge(stop_all, gapmax)
        r["gapmax_used"] = gapmax; r["okstop"] = {L: J[L]["okstop"] for L in J}; r["okgap"] = {L: J[L]["okgap"] for L in J}; r["best"] = best
        RES[nm] = r
        print(f"\n## {nm}（{r['src']}）")
        print(f"  一天（24小时）高低差：平时 {pct(r['rng_med'])}，大的时候（最大的10%）{pct(r['rng_90'])}，最大 {pct(r['rng_max'])}")
        print(f"  止损放24小时低点外：离现价 平时 {pct(r['stopL_med'])}，最远的5% 超过 {pct(r['stopL_95'])}；空单（高点外）最远的5% {pct(r['stopS_95'])}")
        print(f"  开仓后最不利：1天里 1%的情况超过 {pct(max(r['adv1天_L99'], r['adv1天_S99']))}（最坏 {pct(max(r['adv1天_Lmax'], r['adv1天_Smax']))}）；3天里 1%超过 {pct(max(r['adv3天_L99'], r['adv3天_S99']))}（最坏 {pct(max(r['adv3天_Lmax'], r['adv3天_Smax']))}）")
        print(f"  1小时内最大跳动 {pct(r['jump_max'])}（{r['jump_at']} UTC）")
        if tk:
            print(f"  正股隔夜跳空：≥5% 有 {r['gap_n5']} 次，≥10% 有 {r['gap_n10']} 次，最大 {pct(r['gap_max'])}；最大5次 {r['gap_top']}")
            print(f"  拿过夜一天（前收→第二天最低/最高）：多单最坏 {pct(r['ovn_Lmax'])}，空单最坏 {pct(r['ovn_Smax'])}")
        print("  不设止损、碰到强平的比例（拿1天 / 拿3天）：" + "  ".join(f"{L}倍 {r[f'hit1天_{L}']:.1%}/{r[f'hit3天_{L}']:.1%}" for L in LEVS))
        print("  止损在强平距离一半以内的比例：" + "  ".join(f"{L}倍 {r['okstop'][L]:.0%}{'' if r['okgap'][L] else '（跳空会直接穿过强平）'}" for L in r["okstop"]))
        print(f"  → 最多开 {best} 倍")
    # 分批进（30U、30U、最后40U，同一杠杆逐仓）：价格每跌一段加一次，强平价离现价多远
    print("\n## 分批越跌越加（逐仓、同样杠杆）：先30U，跌3%再30U，再跌3%加最后40U")
    for L in (10, 5, 3):
        px = [1.0, 0.97, 0.94]; m = [30, 30, 40]; qty = [mi * L / p for mi, p in zip(m, px)]; avg = sum(mi * L for mi in m) / sum(qty)
        lq = avg * (1 - liq(L)); print(f"  {L}倍：平均成本 {avg:.4f}（比第一笔低 {pct(1 - avg)}），强平价 {lq:.4f} → 离现价（{px[-1]}）只有 {pct(1 - lq / px[-1])}；离第一笔开仓价 {pct(1 - lq)}")
    json.dump(RES, open("/tmp/contract_liq.json", "w"), ensure_ascii=False, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

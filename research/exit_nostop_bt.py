"""不设止损、换止盈止损、加外部行情过滤，会不会更好？（2026-12-15，用户问；判定标准先写死再跑）
进场完全不变：首页规则（币 跌破做空/突破做多/技术面翻多，金银 50日线上突破，AMD/美光/戴尔 牛市突破/技术面翻多），用 pages/ledger.py 同一套信号和牛熊，
2021-11 起（数据和 research/rule_audit.py 一样）。回调企稳有自己的出场，不在这里比。
一、只换出场（同一批进场点；拿得久的会错过后面的信号，这是真实代价）：
  F    现在：止损放24小时低点外，浮盈1倍挪保本后跟着3天低点挪；趋势翻转或满10天走
  W2   止损放宽一倍，其余同F
  TP3  F 再加 3倍止损距离 全部止盈
  NSf  不设止损：只在趋势翻转或满10天走
  NS3  不设止损：拿满3天走        NS10  不设止损：拿满10天走        NSf30 不设止损：趋势翻转或满30天走
  比较口径：每单固定名义（本金×f），按"逐日盯市"（持仓中途的浮亏也算）的一年最大回撤 95% 不超过本金20% 求 f，再比一年平均赚多少。
  也就是"调低杠杆让风险一样，看谁赚得多"。另报：开到这个 f 时同时持仓的名义合计（≈实际杠杆）、单笔最大浮亏、按5倍/3倍/2倍会不会爆仓。
  判定：某个出场比 F 一年多赚 ≥10%（相对），而且分四段（2021-11~2022/2023/2024/2025~）至少三段也更好，才算"更好"。
二、外部行情过滤（只对币的单子，F 出场，预先定三个）：纳指(QQQ)前一天在200日线上/下、VIX 前一天 <25、比特币资金费率（进场前最近一次）<0.03%。
  判定：被过滤掉的那部分单子平均 ≤ 0（周聚合区间上沿 < 0.5U）且四段里至少三段为负，才算"有用"；否则过滤只是少做单。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rule_audit as RA
from rule_audit import load, brk_signals, tech_signals, day_trend, above_ma, session, START, CRYPTO, weekly_ci
COST, BUF, MIN_RISK, MAX_RISK = RA.ns["COST"], RA.ns["BUF"], RA.ns["MIN_RISK"], RA.ns["MAX_RISK"]
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
SEGS = RA.SEGS
VARS = {"F": dict(sm=1, trail=True, tp=None, flip=True, days=10), "W2": dict(sm=2, trail=True, tp=None, flip=True, days=10),
        "TP3": dict(sm=1, trail=True, tp=3, flip=True, days=10), "NSf": dict(sm=None, trail=False, tp=None, flip=True, days=10),
        "NS3": dict(sm=None, trail=False, tp=None, flip=False, days=3), "NS10": dict(sm=None, trail=False, tp=None, flip=False, days=10),
        "NSf30": dict(sm=None, trail=False, tp=None, flip=True, days=30)}
VNAME = {"F": "现在的做法", "W2": "止损放宽一倍", "TP3": "加3倍止盈", "NSf": "不设止损·趋势翻转走", "NS3": "不设止损·拿3天",
         "NS10": "不设止损·拿10天", "NSf30": "不设止损·翻转或30天"}


def sim2(df, L, LS, SS, bpd, sm=1, trail=True, tp=None, flip=True, days=10):
    """和 ledger.simulate 同样的进场；出场按参数。返回每笔 + 每笔逐小时的盯市路径（相对开仓价的收益）"""
    df = df.reset_index(drop=True); c_ = df["close"]; up = ema(c_, 20) > ema(c_, 50)
    CU = (up & ~up.shift(1, fill_value=False)).to_numpy(); CD = (~up & up.shift(1, fill_value=False)).to_numpy()
    o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"]); ts = df["ts"].to_numpy()
    SL_LO, SL_HI = df["low"].rolling(L).min().to_numpy(), df["high"].rolling(L).max().to_numpy()
    LO3, HI3 = df["low"].rolling(3 * L).min().to_numpy(), df["high"].rolling(3 * L).max().to_numpy()
    LS, SS = np.asarray(LS, bool), np.asarray(SS, bool); max_bars = days * bpd; out, paths = [], []; i, n = 60, len(df)
    while i < n - 1:
        side = 1 if LS[i] else (-1 if SS[i] else 0)
        if side == 0: i += 1; continue
        entry = c[i]; stop0 = SL_LO[i] * (1 - BUF) if side == 1 else SL_HI[i] * (1 + BUF); R = (entry - stop0) * side
        if not (MIN_RISK * entry <= R <= MAX_RISK * entry): i += 1; continue
        Rs = R * sm if sm else None
        stop = entry - side * Rs if sm else None; armed, mfe, mae, j = False, 0.0, 0.0, i + 1
        tpp = entry + side * tp * R if tp else None
        while j < n:
            adverse, fav = (l[j], h[j]) if side == 1 else (h[j], l[j])
            mae = min(mae, (adverse - entry) * side / entry)
            if stop is not None and (adverse - stop) * side <= 0:
                px = stop if (o[j] - stop) * side > 0 else o[j]; why = "stop"; break
            if tpp is not None and (fav - tpp) * side >= 0:
                px = tpp if (tpp - o[j]) * side > 0 else o[j]; why = "tp"; break
            if stop is not None and trail:
                mfe = max(mfe, (fav - entry) * side / Rs)
                if mfe >= 1.0: armed = True
                if armed:
                    tr = LO3[j] * (1 - BUF) if side == 1 else HI3[j] * (1 + BUF)
                    new = max(entry, tr) if side == 1 else min(entry, tr); stop = max(stop, new) if side == 1 else min(stop, new)
            fl = (CD[j] if side == 1 else CU[j]) if flip else False
            if fl or (j - i) >= max_bars or j == n - 1:
                px = c[j]; why = "flip" if fl else ("time" if (j - i) >= max_bars else "open"); break
            j += 1
        ret = (px - entry) * side / entry - COST
        mk = np.r_[c[i + 1:j], px] if j > i + 1 else np.array([px])
        paths.append((ts[i + 1:j + 1], (mk - entry) * side / entry))
        out.append(dict(ts=ts[i], exit_ts=ts[j], side=side, entry=entry, R_pct=R / entry, ret=ret, mae=mae, why=why, k=len(paths) - 1))
        i = j + 1
    return pd.DataFrame(out), paths


def build(variant):
    v = VARS[variant]; T, P = [], []

    def add(t, paths, flag, want, tz, rule, sym):
        if t.empty: return
        ts = pd.to_datetime(t.ts, utc=True); d = ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
        b = flag.reindex(d, method="ffill").to_numpy(); ok = (pd.notna(b)) & (b == want) & (ts >= START).to_numpy()
        t = t[ok].assign(ts=ts[ok], exit_ts=pd.to_datetime(t.exit_ts[ok], utc=True), rule=rule, sym=sym)
        for k in t.k: P.append((rule, sym, paths[k]))
        T.append(t.assign(pid=range(len(P) - len(t), len(P))))
    z = lambda R: np.zeros(len(R), bool)
    H = load.binance("1h", CRYPTO, start="2021-06-01").sort_values(["symbol", "ts"]); H["ts"] = pd.to_datetime(H.ts, utc=True)
    D = load.binance("1d", CRYPTO, start="2020-06-01"); D["ts"] = pd.to_datetime(D["ts"] if "ts" in D else D["date"], utc=True); D = D.sort_values(["symbol", "ts"])
    dclose = {s: g.set_index(g.ts.dt.tz_localize(None).dt.normalize()).close for s, g in D.groupby("symbol")}
    btc = above_ma(dclose["BTCUSDT"], 50)
    for sym, g in H.groupby("symbol"):
        R = g.reset_index(drop=True); L = 24
        bl, bs = brk_signals(R, L); tl, _ = tech_signals(R, L, day_trend(D[D.symbol == sym], R.ts, False))
        for nm, ls, ss, want in [("7个币·跌破做空", z(R), bs, False), ("7个币·突破做多", bl, z(R), True), ("7个币·技术面翻多", tl, z(R), True)]:
            t, p = sim2(R, L, ls, ss, L, **v); add(t, p, btc, want, "UTC", nm, sym)
    for nm, dk in [("黄金·50日线上突破做多", "XAUUSD"), ("白银·50日线上突破做多", "XAGUSD")]:
        g = load.dukascopy(dk, start="2021-06").sort_values("ts").reset_index(drop=True); g["ts"] = pd.to_datetime(g.ts, utc=True)
        dc = g.set_index(g.ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()).close.groupby(level=0).last()
        bl, _ = brk_signals(g, 24); t, p = sim2(g, 24, bl, z(g), 24, **v); add(t, p, above_ma(dc, 50), True, "America/New_York", nm, dk)
    us = load.us_daily(["QQQ"]); us["date"] = pd.to_datetime(us.date); qqq = above_ma(us.set_index("date").close, 200)
    for s in ["AMD", "MU", "DELL"]:
        g = load.dukascopy(s + "USUSD", start="2021-06").sort_values("ts").reset_index(drop=True); g["ts"] = pd.to_datetime(g.ts, utc=True)
        R = session(g); L = 7
        dd = R.groupby(R.ts.dt.tz_convert("America/New_York").dt.normalize()).agg(ts=("ts", "first"), close=("close", "last")).reset_index(drop=True); dd["ts"] = dd.ts.dt.floor("D")
        bl, _ = brk_signals(R, L); tl, _ = tech_signals(R, L, day_trend(dd, R.ts, True))
        for nm, ls in [("AMD/美光/戴尔·牛市突破做多", bl), ("AMD/美光/戴尔·牛市技术面翻多", tl)]:
            t, p = sim2(R, L, ls, z(R), L, **v); add(t, p, qqq, True, "America/New_York", nm, s)
    return pd.concat(T, ignore_index=True), P


def daily_mtm(T, P, keep):
    """固定名义1（本金的1倍）时，每天的盯市盈亏（每笔按逐小时收盘算浮动，出场那天扣手续费）"""
    parts = []
    for pid in T.pid[keep]:
        _, _, (tt, vv) = P[pid]
        s = pd.Series(np.diff(np.r_[0.0, vv]), index=pd.to_datetime(tt, utc=True))
        s.iloc[-1] -= COST; parts.append(s)
    x = pd.concat(parts); return x.groupby(x.index.floor("D")).sum().sort_index()


def yr_stats(day, f=1.0, B=20000, seed=7):
    s = day * f; eq = s.cumsum(); m = s.resample("ME").sum(); mv = m.to_numpy(); n = len(mv)
    rng = np.random.default_rng(seed); paths = np.empty((B, 12))
    for b in range(B):
        st = rng.integers(0, n - 2, 4); paths[b] = np.concatenate([mv[k:k + 3] for k in st])
    ce = np.cumsum(paths, 1); ce0 = np.concatenate([np.zeros((B, 1)), ce], 1)
    # 月内盯市回撤：用每月内部的最大回撤放大（按日序列算月内最大回撤，抽到那个月就把它算进去）
    mdd_in = s.groupby(s.index.to_period("M")).apply(lambda x: (x.cumsum() - x.cumsum().cummax()).min()).to_numpy()
    worst_in = np.empty(B)
    for b in range(B): worst_in[b] = 0
    mdd = (ce0 - np.maximum.accumulate(ce0, 1)).min(1)
    yrs = (s.index.max() - s.index.min()).days / 365.25
    return dict(yr=eq.iloc[-1] / yrs, dd95=np.percentile(mdd, 5), dd_hist=(eq - eq.cummax()).min(), worst_m=m.min(), loss_yr=(ce[:, -1] < 0).mean(),
                mdd_in=np.min(mdd_in))


def solve_f(day, target=-0.20):
    lo, hi = 1e-3, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2; (lo, hi) = (mid, hi) if yr_stats(day, mid, B=4000)["dd95"] >= target else (lo, mid)
    return lo


def lev(T, keep, f):
    x = T[keep]; ev = pd.concat([pd.DataFrame({"t": x.ts, "n": f}), pd.DataFrame({"t": x.exit_ts, "n": -f})]).sort_values(["t", "n"])
    return float(ev.n.cumsum().max())


if __name__ == "__main__" and not os.environ.get("PART2"):
    PAUSED = {"白银·50日线上突破做多", "AMD/美光/戴尔·牛市突破做多", "AMD/美光/戴尔·牛市技术面翻多"}
    rows = []; keepT = {}
    for vn in VARS:
        T, P = build(vn); keep = ~T.rule.isin(PAUSED).to_numpy()
        day = daily_mtm(T, P, keep); f = solve_f(day); S = yr_stats(day, f)
        segs = {}
        for s_, a, b in SEGS:
            d_ = day[(day.index >= pd.Timestamp(a, tz="UTC")) & (day.index < pd.Timestamp(b, tz="UTC"))] * f
            segs[s_] = d_.sum() / max((d_.index.max() - d_.index.min()).days / 365.25, 0.25) if len(d_) else np.nan
        x = T[keep]; L_ = lev(T, keep, f)
        rows.append(dict(v=vn, name=VNAME[vn], n=int(keep.sum()), per_trade=x.ret.mean(), win=(x.ret > 0).mean(), f=f, yr=S["yr"], dd95=S["dd95"], dd_hist=S["dd_hist"],
                         worst_m=S["worst_m"], loss_yr=S["loss_yr"], lev=L_, worst_trade=x.ret.min(), mae95=np.percentile(x.mae, 5), mae_min=x.mae.min(),
                         liq5=(x.mae <= -0.19).mean(), liq3=(x.mae <= -0.32).mean(), liq2=(x.mae <= -0.49).mean(), **{f"seg_{k}": v for k, v in segs.items()}))
        keepT[vn] = x
        r = rows[-1]
        print(f"\n## {vn} {VNAME[vn]}：{r['n']} 笔，每笔平均 {r['per_trade']*100:+.2f}%（名义），赚的 {r['win']:.0%}；最差一笔 {r['worst_trade']*100:+.1f}%，中途最深浮亏 {r['mae_min']*100:.1f}%（5%的单子超过 {r['mae95']*100:.1f}%）")
        print(f"   风险拉到一样（一年回撤95%不超过20%）：每单名义 = 本金×{f:.2f}；一年平均 {r['yr']:+.1%}；亏钱的年份 {r['loss_yr']:.0%}；5年实际最大回撤（盯市）{r['dd_hist']:.1%}；最差一个月 {r['worst_m']:.1%}；"
              f"同时持仓名义最多 本金×{L_:.1f}")
        print(f"   分段（一年平均）：" + "  ".join(f"{k} {v:+.1%}" for k, v in segs.items()))
        if vn.startswith("NS"): print(f"   不设止损会爆仓的单子（按中途最深浮亏）：5倍 {r['liq5']:.1%}，3倍 {r['liq3']:.1%}，2倍 {r['liq2']:.1%}")
        if vn == "F": pd.to_pickle(x, "/tmp/_exitF_trades.pkl")
    R = pd.DataFrame(rows); R.to_pickle("/tmp/_exit_nostop.pkl")
    base = R.set_index("v").loc["F"]
    print("\n判定（比 F 一年多赚≥10% 且 四段至少三段更好）：")
    for _, r in R.iterrows():
        if r.v == "F": continue
        better = sum(1 for k in [c for c in R.columns if c.startswith("seg_")] if r[k] > base[k])
        print(f"  {r['name']}: 一年 {r.yr:+.1%} vs {base.yr:+.1%}，四段里更好 {better} 段 → {'更好' if (r.yr >= base.yr * 1.1 and better >= 3) else '不更好'}")


def fixed_risk_compare():
    """带止损的做法按"每单打到止损亏本金q"定仓位（止损近就开大、远就开小），同样按盯市回撤95%≤20%求q；不设止损没有止损距离，只能固定名义"""
    PAUSED = {"白银·50日线上突破做多", "AMD/美光/戴尔·牛市突破做多", "AMD/美光/戴尔·牛市技术面翻多"}
    out = {}
    for vn in ("F", "W2"):
        T, P = build(vn); keep = ~T.rule.isin(PAUSED).to_numpy(); sm = VARS[vn]["sm"]
        parts = []
        for pid, rp in zip(T.pid[keep], T.R_pct[keep]):
            _, _, (tt, vv) = P[pid]; s = pd.Series(np.diff(np.r_[0.0, vv]), index=pd.to_datetime(tt, utc=True)); s.iloc[-1] -= COST
            parts.append(s * min(1.0 / (max(rp, MIN_RISK) * sm), 2.0 / 0.0025))    # 名义 = q/止损距离（q 后面乘），单笔名义不超过 本金×2
        x = pd.concat(parts); day = x.groupby(x.index.floor("D")).sum().sort_index()
        q = solve_f(day); S = yr_stats(day, q)
        segs = {s_: (lambda d_: d_.sum() / max((d_.index.max() - d_.index.min()).days / 365.25, 0.25))(day[(day.index >= pd.Timestamp(a, tz="UTC")) & (day.index < pd.Timestamp(b, tz="UTC"))] * q) for s_, a, b in SEGS}
        out[vn] = dict(q=q, **S, **{f"seg_{k}": v for k, v in segs.items()})
        print(f"## {vn} {VNAME[vn]} 按止损定仓位：每单打到止损亏本金 {q:.2%}；一年平均 {S['yr']:+.1%}；亏钱的年份 {S['loss_yr']:.0%}；5年实际最大回撤（盯市）{S['dd_hist']:.1%}；最差一个月 {S['worst_m']:.1%}")
        print("   分段：" + "  ".join(f"{k} {v:+.1%}" for k, v in segs.items()))
    return out


def external_filters():
    T = pd.read_pickle("/tmp/_exitF_trades.pkl"); T = T[T.rule.str.startswith("7个币")].copy()
    T["u"] = T.ret / T.R_pct                                                  # 每笔赚几倍止损（按止损定仓位时就是盈亏）
    us = load.us_daily(["QQQ", "^VIX"]); us["date"] = pd.to_datetime(us.date); px = us.pivot(index="date", columns="ticker", values="close")
    q200 = above_ma(px["QQQ"], 200); vix = px["^VIX"].shift(1)
    d = T.ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    T["qqq_up"] = q200.reindex(d, method="ffill").to_numpy(); T["vix"] = vix.reindex(d, method="ffill").to_numpy()
    fu = load.binance_funding(["BTCUSDT"]); fu["ts"] = pd.to_datetime(fu.ts, utc=True); fs = fu.set_index("ts").rate.sort_index()
    T["fund"] = fs.reindex(T.ts, method="ffill").to_numpy()
    tests = []
    for nm, rule, cut in [("做多时 纳指在200日线下（风险偏好差）", "多", lambda x: x.qqq_up == 0), ("做空时 纳指在200日线上", "空", lambda x: x.qqq_up == 1),
                          ("做多时 VIX≥25（恐慌）", "多", lambda x: x.vix >= 25), ("做空时 VIX<25", "空", lambda x: x.vix < 25),
                          ("做多时 资金费率≥0.03%（多头太挤）", "多", lambda x: x.fund >= 0.0003), ("做空时 资金费率≤0（空头太挤）", "空", lambda x: x.fund <= 0)]:
        x = T[T.rule.str.contains("做多" if rule == "多" else "做空") | (T.rule.str.contains("翻多") if rule == "多" else False)]
        m = cut(x).fillna(False).to_numpy(bool); a, b = x[m], x[~m]
        if len(a) < 30: print(f"  {nm}: 样本 {len(a)}，太少"); continue
        lo, hi = weekly_ci(a[["ts", "u"]].reset_index(drop=True))
        segneg = sum(1 for s_, s0, s1 in SEGS if len(y := a[(a.ts >= pd.Timestamp(s0, tz="UTC")) & (a.ts < pd.Timestamp(s1, tz="UTC"))]) >= 10 and y.u.mean() < 0)
        ok = (hi < 0.05) and segneg >= 3          # 0.5U/50U ≈ 0.01R… 用 R 口径：区间上沿 < 0.05R
        print(f"  {nm}: 被挡掉 {len(a)} 笔，平均 {a.u.mean():+.2f}R（区间 {lo:+.2f}~{hi:+.2f}），四段为负 {segneg}；留下 {len(b)} 笔 平均 {b.u.mean():+.2f}R → {'有用' if ok else '没用（只是少做单）'}")
        tests.append(dict(name=nm, n_cut=len(a), cut=a.u.mean(), lo=lo, hi=hi, segneg=segneg, keep=b.u.mean(), ok=ok))
    return tests


if __name__ == "__main__" and os.environ.get("PART2"):
    fixed_risk_compare(); print(); external_filters()

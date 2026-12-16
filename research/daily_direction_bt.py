"""每天怎么定方向 + 大行情那天怎么拿住（2026-12-15/16，判定标准先写死再跑）。只测用户做的品种，每个单独算，牛熊分开。
品种/数据：AMD、美光、戴尔 = Dukascopy 正股交易时段小时线（每天7根）2021-12起；黄金、白银 = Dukascopy 现货小时线 2021-12起。
         （SPCX 和币安合约只有半年多，留到以后做核对，这里不下结论。）
下单时间：股票 = 开盘后第一根收盘；金银 = 伦敦开盘（伦敦08:00那根收盘）、纽约开盘（纽约09:00那根收盘）分开算。
方向方法：
  M1 1小时趋势（EMA20在EMA50上、收盘在EMA20上 → 多；反之 → 空；其他不做）
  M2 跟前一天（前一天收盘比再前一天高 → 多，低 → 空）
  M3 突破前一天高低点才做（下单时间以后，股票当天、金银到纽约中午，第一根收盘站上前一天最高 → 多、跌破前一天最低 → 空）
  M4 跟纳指（股票：QQQ 同一根小时线收盘比前一天收盘高 → 多，低 → 空）
  M5 跳空顺着做（股票：开盘比前收高 → 多；金银：从前一天纽约收盘到下单时的涨跌方向）    M5r 跳空反着做
  随机：同样的下单时间随便定方向，抽20次，当对照。
止损：24小时（股票=前7根）最低点外0.1%（空单最高点外）；止损离开仓价 <0.4% 或 >8% 不做。
出场（三种都比）：
  X1 当天收盘走（股票=当天最后一根；金银=纽约17点）
  X2 冲过对面24小时高点（空单低点）以后止损挪保本、跟着3天低点挪，最多3天；当天没冲过就收盘走
  X3 大行情日才拿过夜：收盘时 收在前一天最高点之上（空单在最低点之下）而且当天高低差 ≥ 过去20天平均 → 止损挪保本、跟着3天低点挪，最多10天；否则当天收盘走
手续费来回0.1%。结果单位：每笔赚几倍止损距离（R）。
判定（先写死）：某品种×牛熊×方法×出场，平均 > 0、周聚合区间下沿 > 0、比20次随机方向都好、而且前后两半（2021-12~2024-05 / 2024-06~）都 > 0 → "有用"；
  平均 > 0 但没过 → "候选"；≤ 0 → "不用"。一共比了很多组，"有用"里也可能有碰巧的，所以有用的还要在币安合约数据上看方向对不对。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from market_data import load

COST = float(os.environ.get("COST", "0.001")); BUF, MIN_R, MAX_R = 0.001, 0.004, 0.08
START, HALF = pd.Timestamp("2021-12-15", tz="UTC"), pd.Timestamp("2024-06-01", tz="UTC")
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
RNG = np.random.default_rng(1216)


def prep(g, kind):
    g = g.sort_values("ts").reset_index(drop=True); g["ts"] = pd.to_datetime(g.ts, utc=True)
    ny = g.ts.dt.tz_convert("America/New_York")
    if kind == "stock":
        g["day"] = ny.dt.tz_localize(None).dt.normalize(); L = 7
    else:                                                        # 金银：纽约17点换日
        g["day"] = (ny + pd.Timedelta(hours=7)).dt.tz_localize(None).dt.normalize(); L = 24
    D = g.groupby("day").agg(H=("high", "max"), Lo=("low", "min"), C=("close", "last"), O=("open", "first"))
    D["rng"] = (D.H - D.Lo) / D.C; D["adr20"] = D.rng.rolling(20).mean().shift(1)
    D["pH"], D["pL"], D["pC"], D["ppC"] = D.H.shift(1), D.Lo.shift(1), D.C.shift(1), D.C.shift(2)
    g = g.join(D[["H", "Lo", "rng", "adr20", "pH", "pL", "pC", "ppC"]], on="day")
    g["last_of_day"] = g.day != g.day.shift(-1)
    g["end_idx"] = g.groupby("day").cumcount(ascending=False).to_numpy() + np.arange(len(g))
    return g, L


def sim(g, L, entries, mode):
    o, h, l, c = (g[k].to_numpy(float) for k in ["open", "high", "low", "close"]); n = len(g)
    lo24 = pd.Series(l).rolling(L).min().to_numpy(); hi24 = pd.Series(h).rolling(L).max().to_numpy()
    tL = pd.Series(h).rolling(L).max().shift(1).to_numpy(); tS = pd.Series(l).rolling(L).min().shift(1).to_numpy()
    LO3 = pd.Series(l).rolling(3 * L).min().to_numpy(); HI3 = pd.Series(h).rolling(3 * L).max().to_numpy()
    end = g.end_idx.to_numpy(); pH, pL, rng, adr = g.pH.to_numpy(), g.pL.to_numpy(), g.rng.to_numpy(), g.adr20.to_numpy()
    out = []; busy = -1
    for i, s in entries:
        if i <= busy or i < 3 * L or i >= n - 2 or s == 0: continue
        e = c[i]; stop = lo24[i] * (1 - BUF) if s == 1 else hi24[i] * (1 + BUF); R = (e - stop) * s
        if not (MIN_R * e <= R <= MAX_R * e): continue
        tgt = tL[i] if s == 1 else tS[i]; broken = (tgt - e) * s <= 0; hold = False; ei = end[i]; j = i + 1; px = None
        while j < n:
            adv, fav = (l[j], h[j]) if s == 1 else (h[j], l[j])
            if (adv - stop) * s <= 0: px = stop if (o[j] - stop) * s > 0 else o[j]; break
            if mode == "X1":
                if j >= ei: px = c[j]; break
            elif mode == "X2":
                if not broken and (fav - tgt) * s >= 0: broken = True; stop = max(stop, e) if s == 1 else min(stop, e)
                if broken:
                    tr = LO3[j] * (1 - BUF) if s == 1 else HI3[j] * (1 + BUF); stop = max(stop, tr) if s == 1 else min(stop, tr)
                    if j - i >= 3 * L: px = c[j]; break
                elif j >= ei: px = c[j]; break
            else:
                if not hold and j >= ei:
                    trend = (c[j] > pH[j]) if s == 1 else (c[j] < pL[j])
                    if trend and np.isfinite(adr[j]) and rng[j] >= adr[j]: hold = True; stop = max(stop, e) if s == 1 else min(stop, e)
                    else: px = c[j]; break
                elif hold:
                    tr = LO3[j] * (1 - BUF) if s == 1 else HI3[j] * (1 + BUF); stop = max(stop, tr) if s == 1 else min(stop, tr)
                    if j - i >= 10 * L: px = c[j]; break
            j += 1
        if px is None: break
        out.append(dict(i=i, ts=g.ts.iat[i], side=s, r=(px - e) * s / R - COST * e / R, R_pct=R / e, held=hold, bars=j - i)); busy = j
    return pd.DataFrame(out)


def methods(g, L, kind, dec, qqq_dir=None, win_end=None):
    c = g.close; e20, e50 = ema(c, 20), ema(c, 50)
    m1 = np.where((e20 > e50) & (c > e20), 1, np.where((e20 < e50) & (c < e20), -1, 0))
    m2 = np.sign((g.pC - g.ppC).to_numpy())
    ref = g.pC.to_numpy() if kind == "metal" else g.pC.to_numpy()
    first_open = g.groupby("day").open.transform("first").to_numpy()
    gap = np.sign(first_open - g.pC.to_numpy()) if kind == "stock" else np.sign(c.to_numpy() - ref)
    M = {"M1 1小时趋势": [(i, int(m1[i])) for i in np.where(dec)[0]],
         "M2 跟前一天": [(i, int(m2[i]) if np.isfinite(m2[i]) else 0) for i in np.where(dec)[0]],
         "M5 跳空顺着做": [(i, int(gap[i]) if np.isfinite(gap[i]) else 0) for i in np.where(dec)[0]],
         "M5r 跳空反着做": [(i, -int(gap[i]) if np.isfinite(gap[i]) else 0) for i in np.where(dec)[0]]}
    if qqq_dir is not None: M["M4 跟纳指"] = [(i, int(qqq_dir[i])) for i in np.where(dec)[0]]
    # M3：下单时间以后、窗口内第一根收盘突破前一天高/低
    m3 = []; day = g.day.to_numpy(); cc = c.to_numpy(); pH, pL = g.pH.to_numpy(), g.pL.to_numpy()
    for i in np.where(dec)[0]:
        j = i
        while j < len(g) and day[j] == day[i] and (win_end is None or win_end[j]):
            if cc[j] > pH[j]: m3.append((j, 1)); break
            if cc[j] < pL[j]: m3.append((j, -1)); break
            j += 1
    M["M3 突破前一天高低点"] = m3
    return M


def wci(t, B=2000, Lb=8):
    w = t.set_index("ts").r.resample("W").agg(["sum", "count"]); w = w[w["count"] > 0]; n = len(w)
    if n < 20: return np.nan, np.nan
    ws, wc = w["sum"].to_numpy(), w["count"].to_numpy(); nb = int(np.ceil(n / Lb)); bs = np.empty(B)
    for k in range(B):
        st = RNG.integers(0, n, nb); ii = ((st[:, None] + np.arange(Lb)[None, :]).ravel() % n)[:n]; bs[k] = ws[ii].sum() / wc[ii].sum()
    return tuple(np.percentile(bs, [2.5, 97.5]))


def run_product(name, g, L, kind, dec, regime, qqq_dir=None, win_end=None):
    M = methods(g, L, kind, dec, qqq_dir, win_end)
    day = g.day.to_numpy(); reg = regime.reindex(pd.DatetimeIndex(day)).ffill().to_numpy() if regime is not None else np.ones(len(g))
    rows = []
    for mname, ents in M.items():
        for mode in ("X1", "X2", "X3"):
            t = sim(g, L, ents, mode)
            if not len(t): continue
            t = t[t.ts >= START]; t["bull"] = reg[t.i.to_numpy()] == 1
            rnd = []
            for k in range(20):
                re_ = [(i, int(RNG.choice([-1, 1]))) for i, _ in ents]; tr = sim(g, L, re_, mode)
                if len(tr): tr = tr[tr.ts >= START]; tr["bull"] = reg[tr.i.to_numpy()] == 1; rnd.append(tr)
            for env, flag in (("牛", True), ("熊", False)):
                x = t[t.bull == flag]
                if len(x) < 30: continue
                lo, hi = wci(x); rb = [y[y.bull == flag].r.mean() for y in rnd if (y.bull == flag).sum() > 0]
                beat = np.mean([x.r.mean() > b for b in rb]); a, b2 = x[x.ts < HALF].r.mean(), x[x.ts >= HALF].r.mean()
                v = "不用" if x.r.mean() <= 0 else ("有用" if (lo > 0 and beat >= 1 and a > 0 and b2 > 0) else "候选")
                rows.append(dict(品种=name, 环境=env, 方法=mname, 出场=mode, 笔数=len(x), 每笔R=round(x.r.mean(), 3), 区间=f"{lo:+.2f}~{hi:+.2f}",
                                 赚的=f"{(x.r > 0).mean():.0%}", 比随机=f"{beat:.0%}", 随机平均=round(float(np.mean(rb)), 3), 前半=round(a, 3), 后半=round(b2, 3),
                                 拿过夜=f"{x.held.mean():.0%}" if mode == "X3" else "", U=round(float((x.r * x.R_pct * 500).mean()), 2), 结论=v))
    return rows


if __name__ == "__main__":
    ALL = []
    us = load.us_daily(["QQQ"]); us["date"] = pd.to_datetime(us.date); q = us.set_index("date").close
    q200 = (q > q.rolling(200).mean()).astype(float).shift(1)
    qq, _ = prep(load.dukascopy("QQQUSUSD", start="2021-06"), "stock")
    qdir = pd.Series(np.sign(qq.close.to_numpy() - qq.pC.to_numpy()), index=qq.ts)
    for nm, dk in [("AMD", "AMDUSUSD"), ("美光", "MUUSUSD"), ("戴尔", "DELLUSUSD")]:
        g, L = prep(load.dukascopy(dk, start="2021-06"), "stock")
        dec = (g.day != g.day.shift(1)).to_numpy()
        qd = qdir.reindex(g.ts).to_numpy(); qd = np.where(np.isfinite(qd), qd, 0)
        ALL += run_product(nm, g, L, "stock", dec, q200, qd)
        print("done", nm, flush=True)
    for nm, dk in [("黄金", "XAUUSD"), ("白银", "XAGUSD")]:
        raw = load.dukascopy(dk, start="2021-06")
        g, L = prep(raw, "metal")
        ld, ny = g.ts.dt.tz_convert("Europe/London"), g.ts.dt.tz_convert("America/New_York")
        dc = g.groupby("day").close.last(); r50 = (dc > dc.rolling(50).mean()).astype(float).shift(1)
        win = (ny.dt.hour < 12).to_numpy() | (ld.dt.hour >= 7).to_numpy() & (ny.dt.hour < 12).to_numpy()
        for tag, dec in [("伦敦开盘", ((ld.dt.hour == 8) & (ld.dt.dayofweek < 5)).to_numpy()), ("纽约开盘", ((ny.dt.hour == 9) & (ny.dt.dayofweek < 5)).to_numpy())]:
            ALL += run_product(f"{nm}·{tag}", g, L, "metal", dec, r50, None, (ny.dt.hour < 12).to_numpy())
        print("done", nm, flush=True)
    R = pd.DataFrame(ALL); R.to_pickle(f"/tmp/daily_direction_{COST}.pkl")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    for (p, env), x in R.groupby(["品种", "环境"], sort=False):
        piv = x.pivot_table(index="方法", columns="出场", values="每笔R", aggfunc="first")
        mark = x.set_index(["方法", "出场"]).结论
        print(f"\n## {p}·{env}（每笔R；* = 候选，** = 有用）")
        for m_, row in piv.iterrows():
            print(f"  {m_:<14}" + "  ".join(f"{k}:{row[k]:+.3f}{'**' if mark.get((m_, k)) == '有用' else '*' if mark.get((m_, k)) == '候选' else ''}" for k in piv.columns if pd.notna(row[k])))
    print("\n## 过了标准的（有用）")
    print(R[R.结论 == "有用"].to_string(index=False) if (R.结论 == "有用").any() else "  没有")
    print("\n## 候选里最好的10个")
    print(R[R.结论 == "候选"].sort_values("每笔R", ascending=False).head(10).to_string(index=False))

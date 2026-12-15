"""用户自己的合约做法，原样测（2026-12-15，判定标准先写死）。只测他做的6个品种，每个单独算，牛熊分开。
做法（按他说的写成规则，参数是我定的，跑之前写死）：
  下单时间：股票合约 = 美股开盘后约1.5小时那根1小时线收盘（纽约时间 10:00-11:00 那根；正股数据用开盘后第一根）；
            金银 = 伦敦开盘（伦敦 08:00-09:00 那根收盘）、纽约开盘（纽约 09:00-10:00 那根收盘），手上有单就不再开。
  方向：1小时线 EMA20 在 EMA50 上面、而且收盘在 EMA20 上面 → 做多；反过来 → 做空；其他算震荡，不做。
        变体"看大环境"：最近两天（48根小时线，正股14根）是跌的就不做多、是涨的就不做空。
  开仓：下单那根收盘价。止损：24小时最低点外0.1%（空单最高点外）。止损离开仓价 <0.4% 或 >8% 不做（和记账一样）。
  止盈：目标 = 开仓前24小时的最高点（空单最低点）。
        还没冲过目标：浮盈到过1倍止损距离以后，1小时收盘跌破上一根的最低点（空单涨破最高点）→ 全部走（"冲不过去，反弹时走"）；满1天还没冲过也走。
        冲过了目标：在目标价先走一半，剩下的止损挪到开仓价，之后1小时收盘跌破上一根最低点就走（"冲过了分批走"），最多拿3天。
  手续费：来回0.1%。结果用"每笔赚几倍止损距离（R）"和"100U开5倍每笔赚亏多少U"两种说法。
对照：同一时间点 随机定方向（20次）、只做多、只做空 —— 看"方向判断"本身有没有用。
判定（先写死）：某品种某环境下，方向法平均每笔 > 0、周聚合区间下沿 > 0、而且比随机方向的20次都好 → "有用"；平均 > 0 但没过区间 → "候选"；≤ 0 → "不用"。
数据：AMD/美光/戴尔 用 Dukascopy 正股交易时段小时线 2021-12 起（每天7根，"24小时" = 前7根）；SPCX 和 4只股票合约另用币安合约1h（2026年上市起，24小时）核对；
      金银用 Dukascopy 现货1h 2021-12 起。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from market_data import load

COST, BUF, MIN_R, MAX_R = 0.001, 0.001, 0.004, 0.08
START = pd.Timestamp("2021-12-15", tz="UTC")
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
RNG = np.random.default_rng(1215)


def directions(df, env_bars):
    c = df.close; e20, e50 = ema(c, 20), ema(c, 50)
    d = np.where((e20 > e50) & (c > e20), 1, np.where((e20 < e50) & (c < e20), -1, 0))
    back = (c / c.shift(env_bars) - 1).to_numpy()
    d_env = np.where((d == 1) & (back < 0), 0, np.where((d == -1) & (back > 0), 0, d))
    return d, d_env


def sim(df, dec, side_arr, L, nb_max, b_max):
    df = df.reset_index(drop=True); o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"]); ts = df.ts.to_numpy(); n = len(df)
    lo24 = pd.Series(l).rolling(L).min().to_numpy(); hi24 = pd.Series(h).rolling(L).max().to_numpy()
    tgtL = pd.Series(h).rolling(L).max().shift(1).to_numpy(); tgtS = pd.Series(l).rolling(L).min().shift(1).to_numpy()
    out = []; busy_until = -1
    for i in np.where(dec)[0]:
        if i <= busy_until or i < 60 or i >= n - 2: continue
        s = int(side_arr[i])
        if s == 0: continue
        e = c[i]; stop = lo24[i] * (1 - BUF) if s == 1 else hi24[i] * (1 + BUF); R = (e - stop) * s
        if not (MIN_R * e <= R <= MAX_R * e): continue
        tgt = tgtL[i] if s == 1 else tgtS[i]; broken = (tgt - e) * s <= 0; half = 0.0; mfe = 0.0; j = i + 1; why = ""
        while j < n:
            adv, fav = (l[j], h[j]) if s == 1 else (h[j], l[j])
            if (adv - stop) * s <= 0:
                px = stop if (o[j] - stop) * s > 0 else o[j]; why = "止损" if not broken else "保本/跟踪"; break
            if not broken:
                if (fav - tgt) * s >= 0:
                    half = (tgt if (tgt - o[j]) * s > 0 else o[j]); broken = True; stop = max(stop, e) if s == 1 else min(stop, e)
                    j += 1; continue
                mfe = max(mfe, (fav - e) * s / R)
                if mfe >= 1 and (c[j] - (l[j - 1] if s == 1 else h[j - 1])) * s < 0: px = c[j]; why = "冲不过去走"; break
                if j - i >= nb_max: px = c[j]; why = "满1天"; break
            else:
                if (c[j] - (l[j - 1] if s == 1 else h[j - 1])) * s < 0: px = c[j]; why = "冲过后分批走"; break
                if j - i >= b_max: px = c[j]; why = "满3天"; break
            j += 1
        if j >= n: break
        r_full = (px - e) * s / R
        r = (0.5 * (half - e) * s / R + 0.5 * r_full) if half else r_full
        r -= COST * e / R
        out.append(dict(ts=pd.Timestamp(ts[i]), side=s, R_pct=R / e, r=r, why=why, broke=bool(half) or why.startswith("冲过"), bars=j - i))
        busy_until = j
    return pd.DataFrame(out)


def wci(t, B=2000, Lb=8):
    w = t.set_index("ts").r.resample("W").agg(["sum", "count"]); w = w[w["count"] > 0]; n = len(w)
    if n < 20: return np.nan, np.nan
    ws, wc = w["sum"].to_numpy(), w["count"].to_numpy(); nb = int(np.ceil(n / Lb)); bs = np.empty(B)
    for k in range(B):
        st = RNG.integers(0, n, nb); ii = ((st[:, None] + np.arange(Lb)[None, :]).ravel() % n)[:n]; bs[k] = ws[ii].sum() / wc[ii].sum()
    return tuple(np.percentile(bs, [2.5, 97.5]))


def product_runs(name, df, dec, L, nb_max, b_max, env_bars, regime, tz):
    df = df.sort_values("ts").reset_index(drop=True); d, d_env = directions(df, env_bars)
    day = df.ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize(); reg = regime.reindex(day, method="ffill").to_numpy()
    res = {}
    for lab, arr in [("1小时趋势", d), ("1小时趋势+看两天", d_env), ("只做多", np.ones(len(df))), ("只做空", -np.ones(len(df)))]:
        t = sim(df, dec, arr, L, nb_max, b_max)
        if len(t): t["bull"] = reg[df.ts.searchsorted(t.ts)] == 1
        res[lab] = t[t.ts >= START] if len(t) else t
    rnd = []
    for k in range(20):
        arr = RNG.choice([-1, 1], len(df)); t = sim(df, dec, arr, L, nb_max, b_max)
        if len(t): t["bull"] = reg[df.ts.searchsorted(t.ts)] == 1; rnd.append(t[t.ts >= START])
    return res, rnd


def summarize(name, res, rnd, src, seg=True):
    print(f"\n## {name}（{src}）")
    out = {}
    for env_lab, envf in [("牛（大环境向上）", lambda t: t.bull), ("熊（大环境向下）", lambda t: ~t.bull)]:
        print(f"  {env_lab}")
        rb = [x[envf(x)].r.mean() for x in rnd if len(x) and envf(x).sum() > 0]
        for lab, t in res.items():
            if not len(t): continue
            x = t[envf(t)]
            if len(x) < 15: print(f"    {lab}: {len(x)} 笔，太少"); continue
            lo, hi = wci(x); beat = np.mean([x.r.mean() > b for b in rb]) if rb else np.nan
            u = (x.r * x.R_pct * 500).mean()
            v = "不用" if x.r.mean() <= 0 else ("有用" if (lo > 0 and beat >= 1.0) else "候选")
            segtxt = ""
            if seg:
                ys = x.groupby(x.ts.dt.year).r.mean(); segtxt = " 每年：" + " ".join(f"{y % 100}年{v_:+.2f}" for y, v_ in ys.items())
            why = x.why.value_counts(normalize=True)
            print(f"    {lab}: {len(x)} 笔，每笔 {x.r.mean():+.2f}R（区间 {lo:+.2f}~{hi:+.2f}），100U开5倍 {u:+.1f}U，赚的 {(x.r > 0).mean():.0%}，"
                  f"冲过目标 {x.broke.mean():.0%}；比随机方向好的次数 {beat:.0%}（随机平均 {np.mean(rb):+.2f}R） → {v}{segtxt}")
            if lab == "1小时趋势": print("      怎么走的：" + "、".join(f"{k} {v_:.0%}" for k, v_ in why.items()))
            out[f"{env_lab}|{lab}"] = dict(n=len(x), r=x.r.mean(), lo=lo, hi=hi, u=u, win=(x.r > 0).mean(), beat=beat, v=v)
    return out


if __name__ == "__main__":
    ALL = {}
    us = load.us_daily(["QQQ"]); us["date"] = pd.to_datetime(us.date); q = us.set_index("date").close
    q200 = (q > q.rolling(200).mean()).astype(float).shift(1)
    # 股票：正股交易时段小时线（2021-12起）
    for nm, dk in [("AMD", "AMDUSUSD"), ("美光", "MUUSUSD"), ("戴尔", "DELLUSUSD")]:
        g = load.dukascopy(dk, start="2021-06"); g["ts"] = pd.to_datetime(g.ts, utc=True); g = g.sort_values("ts").reset_index(drop=True)
        ny = g.ts.dt.tz_convert("America/New_York"); first = ny.dt.normalize() != ny.dt.normalize().shift(1)
        res, rnd = product_runs(nm, g, first.to_numpy(), 7, 7, 21, 14, q200, "America/New_York")
        ALL[nm + "·正股时段"] = summarize(nm, res, rnd, "正股交易时段小时线，2021-12起，开盘后第一根收盘下单")
    # 股票合约：币安1h（24小时）
    for nm, sym in [("AMD", "AMDUSDT"), ("美光", "MUUSDT"), ("戴尔", "DELLUSDT"), ("SPCX", "SPCXUSDT")]:
        g = load.binance("1h", sym); g["ts"] = pd.to_datetime(g.ts, utc=True); g = g.sort_values("ts").reset_index(drop=True)
        ny = g.ts.dt.tz_convert("America/New_York"); dec = ((ny.dt.hour == 10) & (ny.dt.dayofweek < 5)).to_numpy()
        res, rnd = product_runs(nm, g, dec, 24, 24, 72, 48, q200, "America/New_York")
        ALL[nm + "·币安合约"] = summarize(nm + "（币安合约）", res, rnd, f"币安合约1h，{g.ts.min():%Y-%m}起，纽约10点那根收盘下单；样本少", seg=False)
    # 金银
    for nm, dk in [("黄金", "XAUUSD"), ("白银", "XAGUSD")]:
        g = load.dukascopy(dk, start="2021-06"); g["ts"] = pd.to_datetime(g.ts, utc=True); g = g.sort_values("ts").reset_index(drop=True)
        ld, ny = g.ts.dt.tz_convert("Europe/London"), g.ts.dt.tz_convert("America/New_York")
        dec = (((ld.dt.hour == 8) | (ny.dt.hour == 9)) & (ld.dt.dayofweek < 5)).to_numpy()
        dc = g.set_index(ny.dt.tz_localize(None).dt.normalize()).close.groupby(level=0).last()
        r50 = (dc > dc.rolling(50).mean()).astype(float).shift(1)
        res, rnd = product_runs(nm, g, dec, 24, 24, 72, 48, r50, "America/New_York")
        ALL[nm] = summarize(nm, res, rnd, "现货1h，2021-12起，伦敦开盘/纽约开盘下单；牛熊 = 自身50日线上/下")
    json.dump(ALL, open("/tmp/user_method_bt.json", "w"), ensure_ascii=False, indent=1, default=float)

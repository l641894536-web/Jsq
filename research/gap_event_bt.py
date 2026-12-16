"""大行情从哪来：股票合约的大跳空日、金银的美国大数据（2026-12-16/17，判定标准先写死再跑）。只测用户做的品种。
一、AMD / 美光 / 戴尔：开盘跳空 ≥5%（开盘价比前一天收盘，Dukascopy 正股交易时段小时线，2021-12 起；另看 ≥3% 当大样本对照）
  进场：
    S1 顺着跳空，开盘后第一根小时线收盘就进；止损放第一小时最低点外（空单最高点外）
    S2 顺着跳空，等收盘突破第一小时最高点（空单最低点）才进，当天有效；止损同上
    S3 反着做：跳空高开但第一小时收阴（低开收阳）→ 第一小时收盘反着进；止损放第一小时另一头外
    S4 第二天顺着：跳空当天收在开盘价同一边（高开收阳/低开收阴）→ 第二天开盘后第一根收盘顺着进；止损放跳空那天最低点外（空单最高点外）
  出场：E1 当天收盘走；E2 浮盈1倍后挪保本、之后跟着3天低点挪，最多10天；E3 拿满3天收盘走；E4 拿满10天收盘走（E3/E4 只有原始止损）
二、黄金 / 白银（Dukascopy 5分钟线，2021-12 起）：CPI、非农（纽约 8:30）、议息（14:00）
    G1 顺着公布后15分钟的方向，15分钟收盘进；止损放这15分钟另一头外
    G2 等收盘突破这15分钟的高/低点才进（当天纽约中午前有效）；止损放另一头外
    G3 反着公布后15分钟的方向进；止损放这15分钟的高/低点外
  出场：E1 纽约17点走；E2 浮盈1倍后挪保本、之后跟着1小时低点挪，最多2天；E3 拿满1天；E4 拿满3天
手续费来回0.1%，结果单位 R（每笔赚几倍止损距离），另折成"100U开5倍"。止损离开仓价 <0.2%（金银5分钟）/<0.4%（股票）或 >10% 不做。
对照：同样的进场时间随便定方向，抽20次。
判定（先写死）：平均 > 0、按事件重抽的区间下沿 > 0、比20次随机都好、前后两半（2021-12~2024-05 / 2024-06~）都 > 0 → 有用；平均 > 0 没过 → 候选；≤ 0 → 不用。
三只股票各自算，另外放在一起算一行（样本更多，结论以这一行为主，但每只的方向要一致才算数）。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from market_data import load
from zoneinfo import ZoneInfo

COST, BUF, MAX_R = 0.001, 0.001, 0.10
START, HALF = pd.Timestamp("2021-12-15", tz="UTC"), pd.Timestamp("2024-06-01", tz="UTC")
RNG = np.random.default_rng(1217)
NYZ = ZoneInfo("America/New_York")


def run(df, entries, mode, bpd, trail_n, min_r, max_days):
    """entries: (i 进场那根, side, stop价)。E1 收盘走（end_idx），E2 跟踪，E3/E4 拿固定根数。"""
    o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"]); n = len(df)
    lowN = pd.Series(l).rolling(trail_n).min().to_numpy(); highN = pd.Series(h).rolling(trail_n).max().to_numpy()
    end = df.end_idx.to_numpy(); out = []
    for i, s, st in entries:
        if i >= n - 2 or s == 0: continue
        e = c[i]; R = (e - st) * s
        if not (min_r * e <= R <= MAX_R * e): continue
        stop = st; armed = False; j = i + 1; px = None
        lim = {"E1": end[i], "E2": i + max_days[0] * bpd, "E3": i + max_days[1] * bpd, "E4": i + max_days[2] * bpd}[mode]
        while j < n:
            adv, fav = (l[j], h[j]) if s == 1 else (h[j], l[j])
            if (adv - stop) * s <= 0: px = stop if (o[j] - stop) * s > 0 else o[j]; break
            if mode == "E2":
                if not armed and (fav - e) * s >= R: armed = True; stop = max(stop, e) if s == 1 else min(stop, e)
                if armed:
                    tr = lowN[j] * (1 - BUF) if s == 1 else highN[j] * (1 + BUF); stop = max(stop, tr) if s == 1 else min(stop, tr)
            if j >= lim: px = c[j]; break
            j += 1
        if px is None: continue
        out.append(dict(ts=df.ts.iat[i], side=s, r=(px - e) * s / R - COST * e / R, R_pct=R / e, bars=j - i))
    return pd.DataFrame(out)


def boot(x, B=4000):
    v = x.to_numpy(); n = len(v)
    if n < 15: return np.nan, np.nan
    m = np.array([v[RNG.integers(0, n, n)].mean() for _ in range(B)]); return tuple(np.percentile(m, [2.5, 97.5]))


def verdict(t, rnd):
    if len(t) < 15: return dict(n=len(t), r=float(t.r.mean()) if len(t) else np.nan, v="太少")
    lo, hi = boot(t.r); beat = np.mean([t.r.mean() > x.r.mean() for x in rnd if len(x)]); a, b = t[t.ts < HALF].r.mean(), t[t.ts >= HALF].r.mean()
    v = "不用" if t.r.mean() <= 0 else ("有用" if (lo > 0 and beat >= 1 and a > 0 and b > 0) else "候选")
    return dict(n=len(t), r=round(float(t.r.mean()), 3), lo=round(lo, 2), hi=round(hi, 2), win=round(float((t.r > 0).mean()), 2), beat=round(float(beat), 2),
                rnd=round(float(np.mean([x.r.mean() for x in rnd if len(x)])), 3), a=round(float(a), 3) if np.isfinite(a) else None, b=round(float(b), 3) if np.isfinite(b) else None,
                u=round(float((t.r * t.R_pct * 500).mean()), 2), v=v)


def stock_entries(g, thr):
    g = g.copy(); ny = g.ts.dt.tz_convert(NYZ); g["day"] = ny.dt.tz_localize(None).dt.normalize()
    first = (g.day != g.day.shift(1)).to_numpy(); g["end_idx"] = g.groupby("day").cumcount(ascending=False).to_numpy() + np.arange(len(g))
    o, h, l, c = (g[k].to_numpy(float) for k in ["open", "high", "low", "close"]); E = {k: [] for k in ["S1", "S2", "S3", "S4"]}
    idx = np.where(first)[0]
    for k, i in enumerate(idx[1:], 1):
        pc = c[i - 1]; gap = o[i] / pc - 1
        if abs(gap) < thr or g.ts.iat[i] < START: continue
        s = 1 if gap > 0 else -1; fh, fl = h[i], l[i]
        E["S1"].append((i, s, fl * (1 - BUF) if s == 1 else fh * (1 + BUF)))
        j = i + 1
        while j < len(g) and g.day.iat[j] == g.day.iat[i]:
            if (s == 1 and c[j] > fh) or (s == -1 and c[j] < fl): E["S2"].append((j, s, fl * (1 - BUF) if s == 1 else fh * (1 + BUF))); break
            j += 1
        if (c[i] - o[i]) * s < 0: E["S3"].append((i, -s, fh * (1 + BUF) if s == 1 else fl * (1 - BUF)))
        dend = g.end_idx.iat[i]
        if (c[dend] - o[i]) * s > 0 and k + 1 < len(idx):
            dl, dh = l[i:dend + 1].min(), h[i:dend + 1].max(); n2 = idx[k + 1]
            E["S4"].append((n2, s, dl * (1 - BUF) if s == 1 else dh * (1 + BUF)))
    return g, E


def metal_entries(g):
    g = g.copy(); ny = g.ts.dt.tz_convert(NYZ)
    g["day"] = (ny + pd.Timedelta(hours=7)).dt.tz_localize(None).dt.normalize()
    g["end_idx"] = g.groupby("day").cumcount(ascending=False).to_numpy() + np.arange(len(g))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "event_bt.py"), encoding="utf-8").read()
    ns = {}; exec(src[src.index("CPI = "):src.index("NY = ZoneInfo")], ns)
    ev = [(d, (8, 30)) for d in ns["CPI"] + ns["NFP"]] + [(d, (14, 0)) for d in ns["FOMC"]]
    ts = g.ts.dt.tz_convert(None).to_numpy(); o, h, l, c = (g[k].to_numpy(float) for k in ["open", "high", "low", "close"]); E = {k: [] for k in ["G1", "G2", "G3"]}
    for d, (hh, mm) in ev:
        t0 = pd.Timestamp(f"{d} {hh:02d}:{mm:02d}", tz=NYZ).tz_convert("UTC")
        if t0 < START: continue
        t0n = t0.tz_localize(None).to_datetime64(); i0 = np.searchsorted(ts, t0n); i1 = i0 + 2      # 3根5分钟 = 公布后15分钟
        if i1 >= len(g) or abs((ts[i0] - t0n) / np.timedelta64(1, "s")) > 60: continue
        hi, lo = h[i0:i1 + 1].max(), l[i0:i1 + 1].min(); mv = c[i1] - o[i0]
        if mv == 0: continue
        s = 1 if mv > 0 else -1
        E["G1"].append((i1, s, lo * (1 - BUF) if s == 1 else hi * (1 + BUF)))
        E["G3"].append((i1, -s, hi * (1 + BUF) if s == 1 else lo * (1 - BUF)))
        noon = pd.Timestamp(f"{d} 12:00", tz=NYZ).tz_convert("UTC").tz_localize(None).to_datetime64(); j = i1 + 1
        while j < len(g) and ts[j] < noon:
            if c[j] > hi: E["G2"].append((j, 1, lo * (1 - BUF))); break
            if c[j] < lo: E["G2"].append((j, -1, hi * (1 + BUF))); break
            j += 1
    return g, E


def evaluate(name, g, E, bpd, trail_n, min_r, max_days, rows, store):
    for m, ents in E.items():
        for mode in ("E1", "E2", "E3", "E4"):
            t = run(g, ents, mode, bpd, trail_n, min_r, max_days)
            rnd = [run(g, [(i, int(RNG.choice([-1, 1])), None) for i, _, _ in ents], mode, bpd, trail_n, min_r, max_days) if False else None for _ in range(0)]
            rnd = []
            for _ in range(20):
                ee = []
                for i, s, st in ents:                                            # 随机方向：止损放同样的距离、相反一边
                    s2 = int(RNG.choice([-1, 1])); dist = abs(g.close.iat[i] - st); ee.append((i, s2, g.close.iat[i] - s2 * dist))
                rnd.append(run(g, ee, mode, bpd, trail_n, min_r, max_days))
            V = verdict(t, rnd); rows.append(dict(品种=name, 方法=m, 出场=mode, **V)); store[(name, m, mode)] = (t, rnd)


if __name__ == "__main__":
    rows, store = [], {}
    for thr in (0.05, 0.03):
        pooled = {}
        for nm, dk in [("AMD", "AMDUSUSD"), ("美光", "MUUSUSD"), ("戴尔", "DELLUSUSD")]:
            g = load.dukascopy(dk, start="2021-06"); g["ts"] = pd.to_datetime(g.ts, utc=True); g = g.sort_values("ts").reset_index(drop=True)
            g, E = stock_entries(g, thr)
            evaluate(f"{nm}·跳空≥{thr:.0%}", g, E, 7, 21, 0.004, (10, 3, 10), rows, store)
        for m in ["S1", "S2", "S3", "S4"]:
            for mode in ("E1", "E2", "E3", "E4"):
                parts = [store[(f"{nm}·跳空≥{thr:.0%}", m, mode)] for nm in ("AMD", "美光", "戴尔")]
                t = pd.concat([p[0] for p in parts], ignore_index=True)
                rnd = [pd.concat([p[1][k] for p in parts], ignore_index=True) for k in range(20)]
                rows.append(dict(品种=f"三只合起来·跳空≥{thr:.0%}", 方法=m, 出场=mode, **verdict(t, rnd)))
        print("done stocks", thr, flush=True)
    for nm, dk in [("黄金", "XAUUSD"), ("白银", "XAGUSD")]:
        try:
            g = load.dukascopy(dk, interval="5m", start="2021-11")
        except Exception as e:
            print(nm, "没有5分钟线：", e); continue
        g["ts"] = pd.to_datetime(g.ts, utc=True); g = g.sort_values("ts").reset_index(drop=True)
        g, E = metal_entries(g)
        evaluate(f"{nm}·大数据", g, E, 288, 12, 0.002, (2, 1, 3), rows, store)
        print("done", nm, flush=True)
    R = pd.DataFrame(rows); R.to_pickle("/tmp/gap_event.pkl")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    NAME = {"S1": "顺跳空·第一小时进", "S2": "顺跳空·突破第一小时才进", "S3": "反跳空·第一小时反着走才进", "S4": "第二天顺着",
            "G1": "顺着公布后15分钟", "G2": "突破15分钟高低点才进", "G3": "反着公布后15分钟"}
    for p, x in R.groupby("品种", sort=False):
        print(f"\n## {p}（每笔R；* 候选，** 有用；括号=笔数）")
        for m, y in x.groupby("方法", sort=False):
            print(f"  {NAME[m]:<16}" + "  ".join(f"{r.出场}:{r.r:+.3f}({r.n}){'**' if r.v == '有用' else '*' if r.v == '候选' else ''}" for r in y.itertuples() if pd.notna(r.r)))
    print("\n## 过了标准的"); y = R[R.v == "有用"]; print(y.to_string(index=False) if len(y) else "  没有")
    print("\n## 候选里最好的12个"); print(R[R.v == "候选"].sort_values("r", ascending=False).head(12).to_string(index=False))

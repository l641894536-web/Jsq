"""首页"现在可以做"的合约规则，按严格口径体检（2026-12-14 定稿后才跑，判定标准先写死）。
信号和出场的代码直接取自 pages/ledger.py（和记账、页面是同一套，ledger 和页面逐笔对过），只是把回放区间拉长到 2021-11 → 现在：
  币（7个）：币安永续小时线；比特币前一天收盘在50日线上 → 突破做多 / 技术面翻多做多；下方 → 跌破做空
  AMD/美光/戴尔：Dukascopy 正股小时线的美股交易时段（每天7根，记账用的是币安合约的交易时段，口径一样）；纳指(QQQ)200日线上方 → 突破 / 技术面翻多做多；
                下方 → 回调企稳做多（且纳指前一天在跌）
  黄金/白银：Dukascopy 现货小时线；前一天收盘在自身50日线上方 → 突破做多
每笔 100U×5倍（名义500U），已扣手续费（和记账一样）。
判定（先写死）：
  可靠 = 平均每笔 > 0 且 95%区间下沿 > 0（按周聚合，Newey-West(4) 和 8周移动块自助取宽）；四段（2021-11~2022、2023、2024、2025~）至少三段为正；
         并且比"随机进场"好：同品种、同一环境里随机挑同样多的进场点，用同样的止损出场，重复20次，真实规则的平均要高于其中至少18次（90%）。
  候选 = 平均 > 0 但上面三条有一条没过；不用 = 平均 ≤ 0。
另外：把规则冻结以来（2026-11-10）的记账结果，放回这条规则历史上"每个月合计"的分布里，看落在第几百分位（偏离太大就报警）。
"""
import os, sys, json
import numpy as np, pandas as pd
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from market_data import load

src = open(os.path.join(ROOT, "pages", "ledger.py"), encoding="utf8").read()
ns = {"np": np, "pd": pd, "json": json}
exec(src[src.index("COST, BUF, MIN_RISK"):src.index("def main():")], ns)
simulate, brk_signals, tech_signals, day_trend, above_ma, session, dip_episodes = (ns[k] for k in
    ["simulate", "brk_signals", "tech_signals", "day_trend", "above_ma", "session", "dip_episodes"])
NOTIONAL = ns["NOTIONAL"]
START = pd.Timestamp("2021-11-01", tz="UTC")
SEGS = [("2021-11~2022", "2021-11-01", "2023-01-01"), ("2023", "2023-01-01", "2024-01-01"), ("2024", "2024-01-01", "2025-01-01"), ("2025~", "2025-01-01", "2030-01-01")]
CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT"]
RNG = np.random.default_rng(20261214)
ALL = []
pct = lambda v: f"{v:+.1f}U"


def tag(t, flag, want, tz):
    if t.empty: return t
    ts = pd.to_datetime(t.ts, utc=True); d = ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    b = flag.reindex(d, method="ffill").to_numpy()
    t = t.assign(ok=(pd.notna(b)) & (b == want), u=t.r * t.R_pct * NOTIONAL, ts=ts)
    return t[t.ok & (t.ts >= START)]


def allowed_bars(R, flag, want, tz):
    d = R.ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    b = flag.reindex(d, method="ffill").to_numpy(); return (pd.notna(b)) & (b == want) & (R.ts >= START).to_numpy()


def placebo(R, L, real_sig, side, flag, want, tz, draws=20):
    """同样的环境里随机进场（进场点密度 = 真实信号在允许区间里的密度），同样止损出场；返回每次抽样的平均U"""
    ok = allowed_bars(R, flag, want, tz); n_ok = ok.sum(); dens = (np.asarray(real_sig, bool) & ok).sum() / max(n_ok, 1)
    zero = pd.Series(False, index=R.index); out = []
    for _ in range(draws):
        rs = pd.Series(ok & (RNG.random(len(R)) < dens), index=R.index)
        t = simulate(R, L, rs, zero, L) if side == 1 else simulate(R, L, zero, rs, L)
        t = tag(t, flag, want, tz); out.append(t.u.mean() if len(t) else np.nan)
    return out


def weekly_ci(t, L=4, B=2000):
    w = t.set_index("ts").u.resample("W").agg(["sum", "count"]); w = w[w["count"] > 0]
    x = (w["sum"] / w["count"]).to_numpy(float); n = len(x); mu = t.u.mean()
    if n < 3 * L: return np.nan, np.nan
    e = x - x.mean(); s = e @ e / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    # 按笔数加权的均值的标准误近似：用周均值序列的 NW 标准误，按周数和笔数比例缩放
    se = np.sqrt(max(s, 0) / n); a1, b1 = mu - 1.96 * se, mu + 1.96 * se
    Lb = 8; nb = int(np.ceil(n / Lb)); bs = np.empty(B); wsum = w["sum"].to_numpy(float); wc = w["count"].to_numpy(float)
    for k in range(B):
        st = RNG.integers(0, n, nb); ii = ((st[:, None] + np.arange(Lb)[None, :]).ravel() % n)[:n]; bs[k] = wsum[ii].sum() / wc[ii].sum()
    a2, b2 = np.percentile(bs, [2.5, 97.5])
    return (a1, b1) if (b1 - a1) >= (b2 - a2) else (a2, b2)


def report(name, t, plc=None, live=None):
    if not len(t): print(f"\n### {name}：没有单子"); return None
    t = t.sort_values("ts"); lo, hi = weekly_ci(t); ALL.append(t[[c for c in ("ts", "exit_ts", "u", "R_pct", "stop0", "entry", "sym") if c in t]].assign(rule=name))
    seg = {s: t[(t.ts >= pd.Timestamp(a, tz="UTC")) & (t.ts < pd.Timestamp(b, tz="UTC"))].u for s, a, b in SEGS}
    eq = t.u.cumsum(); dd = (eq - eq.cummax()).min()
    top5 = t.u.nlargest(5).sum() / t.u.sum() if t.u.sum() > 0 else np.nan
    m = t.set_index("ts").u.resample("ME").sum()
    pos_seg = sum(1 for v in seg.values() if len(v) >= 5 and v.mean() > 0)
    beat = None if plc is None else np.mean([t.u.mean() > p for p in plc if np.isfinite(p)])
    verdict = "不用" if t.u.mean() <= 0 else ("可靠" if (np.isfinite(lo) and lo > 0 and pos_seg >= 3 and (beat is None or beat >= 0.9)) else "候选")
    print(f"\n### {name}：{len(t)} 笔（{t.ts.min():%Y-%m} → {t.ts.max():%Y-%m}），平均每笔 {pct(t.u.mean())}（95%区间 {pct(lo)} ~ {pct(hi)}），中位 {pct(t.u.median())}，"
          f"胜率 {(t.u > 0).mean():.0%}，合计 {t.u.sum():+.0f}U，最大连续回撤 {dd:+.0f}U，最赚的5笔占合计 {top5:.0%}" if np.isfinite(top5) else "")
    print("   分段（每笔平均/笔数）：" + "  ".join(f"{s} {pct(v.mean()) if len(v) else '—'}({len(v)})" for s, v in seg.items()) + f"  → 正的段数 {pos_seg}/4")
    print(f"   每月合计：中位 {m.median():+.0f}U，最差 {m.min():+.0f}U，最好 {m.max():+.0f}U，亏的月份 {(m < 0).mean():.0%}（{len(m)} 个月）")
    if plc is not None:
        p = np.array([x for x in plc if np.isfinite(x)])
        print(f"   随机进场对照（同环境、同出场，20次）：平均每笔 {pct(p.mean())}（{pct(p.min())} ~ {pct(p.max())}）；真实规则高于其中 {beat:.0%}")
    if live is not None and len(live):
        lv = live.u.sum(); days = max(7, (pd.to_datetime(live.t_out if "t_out" in live else live.t_in, utc=True).max() - pd.Timestamp("2026-11-10", tz="UTC")).days)
        roll = t.set_index("ts").u.rolling(f"{days}D").sum(); q = (roll < lv).mean()
        print(f"   冻结以来记账：{len(live)} 笔已平，合计 {lv:+.0f}U → 历史上任意{days}天合计里排在第 {q:.0%} 百分位")
    print(f"   判定：{verdict}")
    return dict(rule=name, n=len(t), mean=round(t.u.mean(), 2), lo=round(lo, 2) if np.isfinite(lo) else None, hi=round(hi, 2) if np.isfinite(hi) else None,
                win=round((t.u > 0).mean(), 3), pos_seg=pos_seg, beat=None if beat is None else round(beat, 2), verdict=verdict,
                plc=None if plc is None else round(float(np.nanmean(plc)), 2), top5=round(float(top5), 2) if np.isfinite(top5) else None,
                seg={s: [round(v.mean(), 2) if len(v) else None, int(len(v))] for s, v in seg.items()})


def live_trades(rule, syms):
    try:
        L = json.load(open(os.environ.get("LEDGER", "/home/claude/site/ledger.json")))
        x = pd.DataFrame([t for t in L["trades"] if t["rule"] == rule and t["sym"] in syms and t["status"] == "已平"])
        return x
    except Exception:
        return None


if __name__ == "__main__":
    OUT = []
    zero_ = lambda R: pd.Series(False, index=R.index)
    # ===== 币
    H = load.binance("1h", CRYPTO, start="2021-06-01").sort_values(["symbol", "ts"]); H["ts"] = pd.to_datetime(H.ts, utc=True)
    D = load.binance("1d", CRYPTO, start="2020-06-01"); D["ts"] = pd.to_datetime(D["ts"] if "ts" in D else D["date"], utc=True); D = D.sort_values(["symbol", "ts"])
    dclose = {s: g.set_index(g.ts.dt.tz_localize(None).dt.normalize()).close for s, g in D.groupby("symbol")}
    btc = above_ma(dclose["BTCUSDT"], 50)
    acc = {"跌破做空": [], "突破做多": [], "技术面翻多": []}; plc = {"跌破做空": [], "突破做多": []}
    for sym, g in H.groupby("symbol"):
        R = g.reset_index(drop=True); L = 24; z = zero_(R)
        bl, bs = brk_signals(R, L); tl, _ = tech_signals(R, L, day_trend(D[D.symbol == sym], R.ts, False))
        acc["跌破做空"].append(tag(simulate(R, L, z, bs, L), btc, False, "UTC").assign(sym=sym))
        acc["突破做多"].append(tag(simulate(R, L, bl, z, L), btc, True, "UTC").assign(sym=sym))
        acc["技术面翻多"].append(tag(simulate(R, L, tl, z, L), btc, True, "UTC").assign(sym=sym))
        plc["跌破做空"].append(placebo(R, L, bs, -1, btc, False, "UTC")); plc["突破做多"].append(placebo(R, L, bl, 1, btc, True, "UTC"))
        print("  done", sym, flush=True)
    for k, v in acc.items():
        t = pd.concat(v, ignore_index=True)
        p = None
        if k in plc:   # 各币的随机平均按笔数合并成一个数（每次抽样）
            n_each = [len(x) for x in v]; arr = np.array(plc[k]); p = list(np.nansum(arr * np.array(n_each)[:, None], axis=0) / max(sum(n_each), 1))
        live = live_trades({"跌破做空": "跌破", "突破做多": "突破", "技术面翻多": "技术面翻多"}[k], CRYPTO)
        r = report(f"7个币·{k}", t, p, live); OUT.append(r)
    # ===== 金银（Dukascopy 现货小时线）
    for sym, dk in [("黄金", "XAUUSD"), ("白银", "XAGUSD")]:
        g = load.dukascopy(dk, start="2021-06").sort_values("ts").reset_index(drop=True); g["ts"] = pd.to_datetime(g.ts, utc=True)
        dc = g.set_index(g.ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()).close.groupby(level=0).last()
        f50 = above_ma(dc, 50); L = 24; bl, _ = brk_signals(g, L)
        t = tag(simulate(g, L, bl, zero_(g), L), f50, True, "America/New_York").assign(sym=dk)
        p = placebo(g, L, bl, 1, f50, True, "America/New_York")
        OUT.append(report(f"{sym}·50日线上突破做多", t, p, live_trades("突破", ["XAUUSDT" if dk == "XAUUSD" else "XAGUSDT"])))
    # ===== AMD/美光/戴尔（Dukascopy 正股，交易时段）
    us = load.us_daily(["QQQ", "^NDX"]); us["date"] = pd.to_datetime(us.date); px = us.pivot(index="date", columns="ticker", values="close")
    qqq = above_ma(px["QQQ"], 200); ndx = px["^NDX"].dropna(); ndx_up = (ndx > ndx.shift(1)).astype(float).shift(1)
    bear = (qqq == 0).astype(float).where(qqq.notna())
    accS = {"突破做多": [], "技术面翻多": [], "回调企稳": []}; plS = []; nS = []
    for s in ["AMD", "MU", "DELL"]:
        g = load.dukascopy(s + "USUSD", start="2021-06").sort_values("ts").reset_index(drop=True); g["ts"] = pd.to_datetime(g.ts, utc=True)
        R = session(g); L = 7; z = zero_(R)
        dd = R.groupby(R.ts.dt.tz_convert("America/New_York").dt.normalize()).agg(ts=("ts", "first"), close=("close", "last")).reset_index(drop=True)
        dd["ts"] = dd.ts.dt.floor("D")
        bl, _ = brk_signals(R, L); tl, _ = tech_signals(R, L, day_trend(dd, R.ts, True))
        tb = tag(simulate(R, L, bl, z, L), qqq, True, "America/New_York").assign(sym=s); accS["突破做多"].append(tb)
        accS["技术面翻多"].append(tag(simulate(R, L, tl, z, L), qqq, True, "America/New_York").assign(sym=s))
        plS.append(placebo(R, L, bl, 1, qqq, True, "America/New_York")); nS.append(len(tb))
        ep = [e for e in dip_episodes(R, ndx_up, bear) if e["ok"] and e["ts"] >= START]
        accS["回调企稳"].append(pd.DataFrame(ep).assign(sym=s, R_pct=lambda d: (d.entry - d.stop0) / d.entry) if ep else pd.DataFrame())
        print("  done", s, flush=True)
    MAIN = ["AMDUSDT", "MUUSDT", "DELLUSDT"]
    t = pd.concat(accS["突破做多"], ignore_index=True); p = list(np.nansum(np.array(plS) * np.array(nS)[:, None], axis=0) / max(sum(nS), 1))
    OUT.append(report("AMD/美光/戴尔·牛市突破做多", t, p, live_trades("突破", MAIN)))
    OUT.append(report("AMD/美光/戴尔·牛市技术面翻多", pd.concat(accS["技术面翻多"], ignore_index=True), None, live_trades("技术面翻多", MAIN)))
    dp = pd.concat(accS["回调企稳"], ignore_index=True); dp["ts"] = pd.to_datetime(dp.ts, utc=True); dp["exit_ts"] = pd.to_datetime(dp.exit_ts, utc=True)
    OUT.append(report("AMD/美光/戴尔·熊市回调企稳", dp, None, live_trades("回调企稳", MAIN)))
    A = pd.concat(ALL, ignore_index=True); A.to_pickle("/tmp/rule_audit_trades.pkl")
    # 最近半年报警（机械规则，2026-12-14 定）：最近183天回放合计 比 历史上任何一个半年（月末滚动183天）都差 → 暂停，只自动记账；
    # 每月重跑，不再是历史最差就恢复
    t_end = A.ts.max(); cut = t_end - pd.Timedelta(days=183)
    for o in OUT:
        if not o: continue
        s_ = A[A.rule == o["rule"]].set_index("ts").u.sort_index(); last = s_[s_.index > cut].sum()
        hm = s_.rolling("183D").sum(); hm = hm[hm.index <= cut].resample("ME").last().dropna()
        o.update(half=round(float(last)), half_worst=round(float(hm.min())) if len(hm) else None, half_rank=round(float((hm <= last).mean()), 2) if len(hm) else None,
                 alarm=bool(len(hm) >= 12 and last < hm.min()))
        print(f"   {o['rule']}: 最近半年 {last:+.0f}U，历史最差半年 {hm.min():+.0f}U → {'报警：暂停' if o['alarm'] else '正常'}")
    KEY = {"7个币·跌破做空": "crypto|bear|short", "7个币·突破做多": "crypto|bull|long", "7个币·技术面翻多": "crypto|bull|long",
           "黄金·50日线上突破做多": "XAUUSD|bull|long", "白银·50日线上突破做多": "XAGUSD|bull|long",
           "AMD/美光/戴尔·牛市突破做多": "stock_main|bull|long", "AMD/美光/戴尔·牛市技术面翻多": "stock_main|bull|long", "AMD/美光/戴尔·熊市回调企稳": "stock_main|bear|dip"}
    pause = {}
    for o in OUT:
        if o and o["alarm"]:
            k = KEY[o["rule"]]; txt = f"{o['rule'].split('·')[1]}最近半年回放 {o['half']:+d}U，是5年里最差的半年（以前最差 {o['half_worst']:+d}U）"
            pause[k] = (pause[k] + "；" + txt) if k in pause else txt
    for k in pause: pause[k] += "。先停，自动记账照记；每月重跑体检，不再是历史最差就恢复"
    lo, hi = weekly_ci(A)
    res = dict(date=str(pd.Timestamp.today().date()), data_to=str(t_end.date()), script="research/rule_audit.py", rows=[o for o in OUT if o], pause=pause,
               pooled=dict(n=len(A), mean=round(A.u.mean(), 2), lo=round(lo, 2), hi=round(hi, 2)))
    json.dump(res, open("/tmp/rule_audit.json", "w"), ensure_ascii=False, indent=1)
    if len(sys.argv) > 2 and sys.argv[1] == "--static":      # 写进 gh-pages 的 env_static.json（env_pipeline 原样带进 env.json）
        S = json.load(open(sys.argv[2], encoding="utf-8")); S["rule_audit"] = res
        json.dump(S, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已写入", sys.argv[2])
    # 合在一起看：这些规则用的是同一套"小时线顺势突破 + 止损跟进"的引擎（回调企稳除外），把它们当一个整体
    for lab, m in [("全部8条合在一起", A.rule == A.rule), ("顺势突破类（去掉回调企稳）", ~A.rule.str.contains("回调企稳"))]:
        x = A[m]; lo, hi = weekly_ci(x)
        seg = {s_: x[(x.ts >= pd.Timestamp(a, tz="UTC")) & (x.ts < pd.Timestamp(b, tz="UTC"))].u.mean() for s_, a, b in SEGS}
        print(f"\n### {lab}：{len(x)} 笔，平均每笔 {pct(x.u.mean())}（95%区间 {pct(lo)} ~ {pct(hi)}），分段 " + "  ".join(f"{k} {pct(v)}" for k, v in seg.items()))
    print("\n汇总：" + "；".join(f"{o['rule']} {o['verdict']}" for o in OUT if o))

"""A股科技持仓：开盘之后怎么走，隔夜美股、日韩开盘有没有"额外"的信息？（2026-12-14 定稿后才跑，分档写死）
股票：config.A_MIN_CODES（沪电、工业富联、国泰/国联安半导体ETF、科创50ETF 和同类科技股，共20只左右），5分钟线 2021→。
每只每天（只用 9:30 开盘时已经知道的东西做预测）：
  gap   = 开盘价 / 前收 − 1（个股用交易所前收；ETF 用前一天最后一根5分钟收盘；|gap|>11% 的天丢掉，避免拆分/除权）
  us_sox / us_qqq = 北京时间当天早上收盘的那个美股交易日 SOXX（美国半导体ETF）/ QQQ 的涨跌（收盘比前收）
  kr_semi = 三星电子、SK海力士 当天开盘相对前收（韩国 8:00 北京时间开盘，A股开盘前已知；两只平均）
  kr / jp = 韩国综合指数 / 日经225 当天开盘相对前收
目标：oc = 收盘 / 开盘 − 1（开盘买到收盘、或开盘不卖拿到收盘的差别）；o945c = 收盘 / 9:45 价 − 1（看完前15分钟再决定）。
检验：
  A 全部股票按天平均成"一篮子"，回归 oc ~ gap + 外盘，Newey-West(5)；分前后两段（2023-10 为界）。
  B 先只用 gap 预测，再加外盘：样本外（前段拟合 → 后段预测）预测最高三分之一和最低三分之一的天，后段实际 oc 差多少。
  C 分档表（逐只逐天，按天聚类求区间）：开盘跳空档 × 韩国半导体开盘档 / 美股半导体档。
  D 持仓三只（沪电、工业富联、国泰半导体ETF）单独看同样的表。
数据都看过的部分不称样本外；B 的"后段"只是没参与拟合。
"""
import os, sys
import numpy as np, pandas as pd
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from market_data import load, config

pct = lambda v: "—" if v is None or not np.isfinite(v) else f"{v*100:+.2f}%"
MID = pd.Timestamp("2023-10-01")
HOLD = {"sz.002463": "沪电股份", "sh.601138": "工业富联", "sh.512760": "国泰半导体ETF", "sz.159659": "招商纳指ETF"}


def day_table():
    codes = list(config.A_MIN_CODES)
    m = load.a_share_min(codes, start="2021-01-01").sort_values(["code", "ts"])
    m["hm"] = m.ts.dt.strftime("%H%M")
    g = m.groupby(["code", "date"])
    D = pd.DataFrame({"open": g.open.first(), "close": g.close.last(), "n": g.size(),
                      "p945": m[m.hm == "0945"].set_index(["code", "date"]).close}).reset_index()
    D = D[D.n >= 40]
    st = [c for c in codes if c[3] in "036"]       # 个股：交易所前收
    a = load.a_share(start="2020-12-01", codes=st, adjust=None)[["code", "date", "preclose"]]
    D = D.merge(a, on=["code", "date"], how="left")
    D["prevlast"] = D.groupby("code").close.shift(1)
    D["pc"] = np.where(D.preclose.notna() & (D.preclose > 0), D.preclose, D.prevlast)
    D["gap"] = D.open / D.pc - 1; D["oc"] = D.close / D.open - 1; D["o945c"] = D.close / D.p945 - 1; D["o945"] = D.p945 / D.open - 1
    D = D[D.gap.abs() <= 0.11]
    return D


def overseas(dates):
    u = load.us_daily(["SOXX", "QQQ", "^N225", "^KS11", "005930.KS", "000660.KS"], start="2020-10-01")
    P = {t: x.sort_values("date").set_index("date") for t, x in u.groupby("ticker")}
    F = pd.DataFrame(index=pd.DatetimeIndex(sorted(dates)))
    for t, nm in [("SOXX", "us_sox"), ("QQQ", "us_qqq")]:
        r = (P[t].close / P[t].close.shift(1) - 1).dropna()
        idx = r.index.searchsorted(F.index, side="left") - 1          # 美股日期 < A股日期 的最后一天
        F[nm] = np.where(idx >= 0, r.to_numpy()[np.clip(idx, 0, None)], np.nan)
        F[nm + "_age"] = np.where(idx >= 0, (F.index - r.index[np.clip(idx, 0, None)]).days, np.nan)
    def gap(t):
        x = P[t]; gp = x.open / x.close.shift(1) - 1
        gp[(gp.abs() < 1e-6) | ((x.open - x.close).abs() < 1e-9)] = np.nan      # Yahoo 偶尔开盘=前收/开盘=收盘，是坏数据
        return gp.reindex(F.index)
    F["jp"] = gap("^N225"); F["kr"] = gap("^KS11"); F["kr_semi"] = pd.concat([gap("005930.KS"), gap("000660.KS")], axis=1).mean(axis=1, skipna=False)
    F.loc[F.us_sox_age > 4, ["us_sox", "us_qqq"]] = np.nan                     # 美股放假太久的不算
    return F


def nw_ols(y, X, L=5):
    X = np.c_[np.ones(len(X)), X]; b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; n = len(y)
    XtX = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, L + 1):
        w = 1 - l / (L + 1); G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX @ S @ XtX)); r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, r2


def cell(x, col="oc"):
    """逐只逐天 → 先按天平均，再对天求平均和标准误（同一天的股票不独立）。"""
    dm = x.groupby("date")[col].mean()
    if len(dm) < 2: return dm.mean(), np.nan, len(dm), len(x)
    return dm.mean(), dm.std(ddof=1) / np.sqrt(len(dm)), len(dm), len(x)


def table(X, rows, cols, lab, col="oc"):
    out = []
    for rn, rm in rows:
        row = {lab: rn}
        for cn, cm in cols:
            x = X[rm(X) & cm(X)]
            mu, se, nd, n = cell(x, col)
            row[cn] = "—" if nd < 15 else f"{pct(mu)}±{se*196:.2f}({nd}天)" if np.isfinite(se) else pct(mu)
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    D = day_table(); F = overseas(D.date.unique()); D = D.merge(F, left_on="date", right_index=True, how="left")
    D["half"] = np.where(D.date < MID, "前段", "后段")
    print(f"逐只逐天 {len(D):,} 行，{D.code.nunique()} 只，{D.date.nunique()} 天（{D.date.min().date()} → {D.date.max().date()}）")
    print(f"有韩国半导体开盘的天 {D.drop_duplicates('date').kr_semi.notna().mean():.0%}，有日经 {D.drop_duplicates('date').jp.notna().mean():.0%}，有美股 {D.drop_duplicates('date').us_sox.notna().mean():.0%}")
    print("全部：开盘到收盘平均", pct(D.oc.mean()), "；跳空和开盘到收盘的相关", round(D.gap.corr(D.oc), 3))
    for c in ["us_sox", "us_qqq", "kr_semi", "kr", "jp"]:
        dd = D.drop_duplicates("date")
        print(f"  {c} 和 篮子跳空 的相关 {D.groupby('date').gap.mean().corr(dd.set_index('date')[c]):.2f}")

    # ===== A 篮子回归
    B = D.groupby("date").agg(gap=("gap", "mean"), oc=("oc", "mean"), o945c=("o945c", "mean")).join(F)
    B["half"] = np.where(B.index < MID, "前段", "后段")
    print("\n== A. 一篮子按天：开盘到收盘 ~ 跳空 + 外盘（系数：每1%对应开盘到收盘多少%；括号是t值，|t|>2 才算有）")
    for vars_ in (["gap"], ["gap", "us_sox"], ["gap", "kr_semi"], ["gap", "jp"], ["gap", "us_sox", "kr_semi", "jp"]):
        for h in ["前段", "后段", "全部"]:
            x = B if h == "全部" else B[B.half == h]; x = x.dropna(subset=vars_ + ["oc"])
            b, se, r2 = nw_ols(x.oc.to_numpy(), x[vars_].to_numpy())
            print(f"  {'+'.join(vars_):28s} {h} n={len(x):4d} R²={r2:.3f}  " + "  ".join(f"{v} {b[i+1]:+.3f}({b[i+1]/se[i+1]:+.1f})" for i, v in enumerate(vars_)))

    # ===== B 样本外：前段拟合 → 后段
    print("\n== B. 前段拟合、后段预测：按预测分三档，后段实际开盘到收盘（篮子）")
    for vars_ in (["gap"], ["gap", "us_sox", "kr_semi", "jp"]):
        tr = B[B.half == "前段"].dropna(subset=vars_ + ["oc"]); te = B[B.half == "后段"].dropna(subset=vars_ + ["oc"])
        b, _, _ = nw_ols(tr.oc.to_numpy(), tr[vars_].to_numpy())
        p = b[0] + te[vars_].to_numpy() @ b[1:]; q = pd.qcut(p, 3, labels=["预测最差", "中间", "预测最好"])
        r = te.oc.groupby(q, observed=True).agg(["mean", "count"])
        print(f"  用 {'+'.join(vars_)}：" + "，".join(f"{k} {pct(v['mean'])}({int(v['count'])}天)" for k, v in r.iterrows()) + f"；最好−最差 {pct(r['mean'].iloc[-1] - r['mean'].iloc[0])}")

    # ===== C 分档
    gb = [("低开≤−2%", lambda X: X.gap <= -0.02), ("低开−2~−0.5%", lambda X: (X.gap > -0.02) & (X.gap <= -0.005)), ("平开±0.5%", lambda X: X.gap.abs() < 0.005),
          ("高开0.5~2%", lambda X: (X.gap >= 0.005) & (X.gap < 0.02)), ("高开≥2%", lambda X: X.gap >= 0.02)]
    kb = [("韩半导体开盘跌≥1%", lambda X: X.kr_semi <= -0.01), ("韩半导体±1%", lambda X: X.kr_semi.abs() < 0.01), ("韩半导体开盘涨≥1%", lambda X: X.kr_semi >= 0.01)]
    ub = [("美半导体跌≥1.5%", lambda X: X.us_sox <= -0.015), ("美半导体±1.5%", lambda X: X.us_sox.abs() < 0.015), ("美半导体涨≥1.5%", lambda X: X.us_sox >= 0.015)]
    allc = [("全部", lambda X: X.gap == X.gap)]
    for h in ["前段", "后段"]:
        X = D[D.half == h]
        print(f"\n== C. {h}：开盘到收盘（逐只逐天，按天平均；±是95%区间半宽，括号是天数）")
        table(X, gb, allc + kb, "开盘")
        table(X, gb, ub, "开盘")
        print(f"  {h}：看完前15分钟（9:45价到收盘）")
        table(X, gb, [("9:45比开盘低", lambda X: X.o945 < 0), ("9:45比开盘高", lambda X: X.o945 >= 0)], "开盘", "o945c")

    # ===== D 持仓
    for c, nm in HOLD.items():
        X = D[D.code == c]
        if len(X) < 200: print(f"\n== D. {nm}：数据不够（{len(X)} 天）"); continue
        print(f"\n== D. {nm}（{len(X)} 天）：开盘到收盘")
        table(X, gb, allc + kb, "开盘")
        r = X.dropna(subset=["gap", "us_sox", "kr_semi", "jp", "oc"])
        for h in ["前段", "后段"]:
            x = r[r.half == h]
            if len(x) > 60:
                b, se, r2 = nw_ols(x.oc.to_numpy(), x[["gap", "us_sox", "kr_semi", "jp"]].to_numpy())
                print(f"  {h} 回归 n={len(x)} R²={r2:.3f} " + " ".join(f"{v} {b[i+1]:+.3f}({b[i+1]/se[i+1]:+.1f})" for i, v in enumerate(["gap", "us_sox", "kr_semi", "jp"])))
    D.to_pickle("/tmp/_overnight_D.pkl")

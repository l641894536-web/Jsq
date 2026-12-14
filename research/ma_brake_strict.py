"""均线刹车严格重测（2026-12-14 定稿后才跑）：指数收盘在20日线上方才拿，下方就空仓。
原来的检验（research/ashare_trader_bt.py / ashare_brake_bt.py）用当天收盘成交；这里改成：
  收盘出信号 → 第二天开盘成交（指数用开盘价；全A等权没有开盘价，就再晚一天、按第二天收盘成交，更保守）；每次进出扣0.1%。
对照：一直拿着；一直只拿同样比例（= 这条规则的平均持仓，所有时间同一个比例，事前能定）。
再试 60日线（不是新规则，只看20日线是不是挑出来的特例）。
分四段：2016-07~2018、2019~2021-10、2021-11~2023、2024~；区间按月度序列 Newey-West(6) 和 6个月移动块自助取宽。数据都看过，不称样本外。
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MARKET_DATA", "/home/claude/market-data")
from ashare_swing_bt import world

COST = 0.001
SEGS = [("2016-07~2018", "2016-07-01", "2019-01-01"), ("2019~2021-10", "2019-01-01", "2021-11-01"), ("2021-11~2023", "2021-11-01", "2024-01-01"), ("2024~", "2024-01-01", "2030-01-01")]
pct = lambda v: "—" if not np.isfinite(v) else f"{v*100:+.1f}%"


def ci_month(diff, L=6, B=2000, seed=3):
    m = (1 + diff).groupby(diff.index.to_period("M")).prod() - 1; x = m.to_numpy(float); n = len(x); mu = x.mean()
    e = x - mu; s = e @ e / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    se = np.sqrt(s / n); a1, b1 = mu - 1.96 * se, mu + 1.96 * se
    rng = np.random.default_rng(seed); nb = int(np.ceil(n / L)); bs = np.empty(B)
    for k in range(B):
        st = rng.integers(0, n, nb); ii = ((st[:, None] + np.arange(L)[None, :]).ravel() % n)[:n]; bs[k] = x[ii].mean()
    a2, b2 = np.percentile(bs, [2.5, 97.5])
    return (mu, a1, b1) if (b1 - a1) >= (b2 - a2) else (mu, a2, b2)


def run(name, c, o, n_ma):
    """c, o: 日收盘/开盘（o 可以是 None）。返回每天的规则收益、持仓。"""
    c = c.dropna(); sig = (c > c.rolling(n_ma).mean()).astype(float)
    cc = c / c.shift(1) - 1
    if o is not None:
        o = o.reindex(c.index)
        # t 收盘出信号 → t+1 开盘换仓：t+1 当天收益 = 旧仓位×(开盘/前收−1) + 新仓位×(收盘/开盘−1)
        pos_old = sig.shift(2); pos_new = sig.shift(1)
        r = pos_old * (o / c.shift(1) - 1) + pos_new * (c / o - 1)
        r = r - (pos_new - pos_old).abs() * COST
        held = pos_new
    else:
        pos = sig.shift(2)                                   # 再晚一天
        r = pos * cc - (pos - pos.shift(1)).abs() * COST; held = pos
    df = pd.DataFrame({"r": r, "hold": cc, "pos": held}).dropna()
    return df[df.index >= "2016-07-01"]


def stats(r):
    eq = (1 + r).cumprod(); yrs = len(r) / 244
    return eq.iloc[-1] ** (1 / yrs) - 1, (eq / eq.cummax() - 1).min()


if __name__ == "__main__":
    W = world("2015-01-01"); d = W["dates"]
    ix = pd.read_csv(f"{os.environ['MARKET_DATA']}/a_share/index_daily.csv.xz", dtype={"code": str}, parse_dates=["date"])
    S = {nm: (ix[ix.code == c].set_index("date").close.astype(float), ix[ix.code == c].set_index("date").open.astype(float))
         for c, nm in [("sh.000852", "中证1000"), ("sh.000905", "中证500"), ("sh.000300", "沪深300")]}
    S["全A等权"] = (pd.Series(W["ref"]["全A等权"], index=d), None)
    rows = []
    for nm, (c, o) in S.items():
        for n_ma in (20, 60):
            df = run(nm, c, o, n_ma); w = df.pos.mean()
            fix = w * df.hold
            a_r, a_d = stats(df.r); h_r, h_d = stats(df.hold); f_r, f_d = stats(fix)
            mu1, l1, h1 = ci_month(df.r - df.hold); mu2, l2, h2 = ci_month(df.r - fix)
            row = {"指数": nm, "均线": f"{n_ma}日", "平均持仓": f"{w:.0%}", "一年进出": f"{df.pos.diff().abs().sum() / 2 / (len(df) / 244):.0f}次",
                   "规则年化/回撤": f"{pct(a_r)} / {pct(a_d)}", "一直拿 年化/回撤": f"{pct(h_r)} / {pct(h_d)}", "同比例 年化/回撤": f"{pct(f_r)} / {pct(f_d)}",
                   "比同比例每月多(区间)": f"{pct(mu2)}（{pct(l2)}~{pct(h2)}）"}
            for s, a, b in SEGS:
                x = df[(df.index >= a) & (df.index < b)]; ra, rd = stats(x.r); fa, fd = stats(x.pos.mean() * 0 + w * x.hold)
                row[s] = f"{pct(ra - fa)}"
            rows.append(row)
    T = pd.DataFrame(rows)
    print("每段一列 = 规则年化 − 同比例年化")
    print(T.to_string(index=False))

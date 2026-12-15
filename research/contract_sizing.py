"""合约账户整体算账（2026-12-15，判定标准先写死再跑）：首页这些规则一起做，每单开多大、同时开几单、最坏亏多少。
数据：research/rule_audit.py 回放出来的逐笔（和自动记账同一套代码，2021-11 起；每笔按名义500U = 100U开5倍、已扣手续费），/tmp/rule_audit_trades.pkl。
两套规则：现在在用（去掉暂停的 白银、AMD/美光/戴尔牛市两条）/ 全部8条。
三种开仓大小（本金记作 E，不滚复利，按 E 固定算）：
  A 固定名义：每单名义 = f·E（页面原来"100U开5倍"就是 f = 500/E）
  B 固定风险：每单打到止损亏 q·E → 名义 = q·E / 止损距离（单笔名义不超过 2E）
  C B + 总风险上限：同时持仓打到止损合计不超过 c·E，超了新单按剩下的额度缩小（不够 0.1q 就不开）
盈亏按出场那天记（不算持仓中途浮亏，最坏情况另报"同时持仓全部打到止损"）。
判定标准（先写死）：
  ① 选"一年里最大回撤，95%的情况不超过本金的20%"能开的最大尺寸（一年 = 按3个月一块重抽历史月份，2万次）；
  ② 同样回撤下一年平均赚得多的方案胜出；差不到10%就选简单的（A）；
  ③ 还要报：历史上同时最多开几单、那时保证金要多少（按5倍）、全部打到止损亏多少。
"""
import os, sys, json
import numpy as np, pandas as pd

PAUSED = {"白银·50日线上突破做多", "AMD/美光/戴尔·牛市突破做多", "AMD/美光/戴尔·牛市技术面翻多"}
NOT = 500.0
RNG = np.random.default_rng(1215)


def load_trades():
    A = pd.read_pickle("/tmp/rule_audit_trades.pkl").copy()
    A["ts"] = pd.to_datetime(A.ts, utc=True); A["exit_ts"] = pd.to_datetime(A.exit_ts, utc=True)
    A["rp"] = A.R_pct.clip(lower=0.004, upper=0.08)            # 止损距离（和记账同样的上下限）
    A["risk_u"] = A.rp * NOT + 0.001 * NOT                     # 名义500U时打到止损亏多少（含手续费）
    return A.sort_values("ts").reset_index(drop=True)


def pnl_scheme(T, scheme, x, cap=None):
    """返回每笔的盈亏（单位：本金 E 的比例）和每笔占用的名义（E 的倍数）。x = f（A）或 q（B/C）。"""
    if scheme == "A":
        notional = np.full(len(T), x)
    else:
        notional = np.minimum(x / T.rp.to_numpy(), 2.0)
    if scheme == "D":                                      # 页面原来的账户规则：固定风险 + 每组同时最多几个（币4/股票3/金银2），满了新信号不开
        grp = np.where(T.sym.str.endswith("USDT"), "币", np.where(T.sym.isin(["XAUUSD", "XAGUSD"]), "金银", "股票"))
        lim = cap or {"币": 4, "股票": 3, "金银": 2}; ts, ex = T.ts.to_numpy(), T.exit_ts.to_numpy(); open_ = []; notional = notional.copy()
        for i in range(len(T)):
            open_ = [(e, g) for e, g in open_ if e > ts[i]]
            if sum(1 for _, g in open_ if g == grp[i]) >= lim[grp[i]]: notional[i] = 0; continue
            open_.append((ex[i], grp[i]))
    if scheme == "C":
        risk = notional * T.rp.to_numpy(); open_ = []; notional = notional.copy()
        ts, ex = T.ts.to_numpy(), T.exit_ts.to_numpy()
        for i in range(len(T)):
            open_ = [(e, r) for e, r in open_ if e > ts[i]]
            used = sum(r for _, r in open_); room = cap - used
            if room < 0.1 * x: notional[i] = 0; continue
            if risk[i] > room: notional[i] *= room / risk[i]
            open_.append((ex[i], notional[i] * T.rp.iloc[i]))
    return T.u.to_numpy() / NOT * notional, notional


def stats(T, pnl):
    s = pd.Series(pnl, index=T.exit_ts).groupby(level=0).sum().sort_index()
    eq = s.cumsum(); dd = (eq - eq.cummax()).min()
    m = s.resample("ME").sum(); yrs = (T.exit_ts.max() - T.ts.min()).days / 365.25
    # 一年的路径：3个月一块重抽月份
    mv = m.to_numpy(); n = len(mv); B = 20000; blk = 3; paths = np.empty((B, 12))
    for b in range(B):
        st = RNG.integers(0, n - blk + 1, 4); paths[b] = np.concatenate([mv[k:k + blk] for k in st])
    ce = np.cumsum(paths, 1); ce0 = np.concatenate([np.zeros((B, 1)), ce], 1)
    mdd = (ce0 - np.maximum.accumulate(ce0, 1)).min(1)
    return dict(yr=eq.iloc[-1] / yrs, dd_hist=dd, worst_m=m.min(), dd95=np.percentile(mdd, 5), dd50=np.percentile(mdd, 50),
                yr_p05=np.percentile(ce[:, -1], 5), yr_med=np.percentile(ce[:, -1], 50), loss_yr=(ce[:, -1] < 0).mean())


def concurrency(T, notional):
    k = notional > 0; T = T[k]; notional = notional[k]
    ev = pd.concat([pd.DataFrame({"t": T.ts, "n": 1, "N": notional, "R": notional * T.rp}),
                    pd.DataFrame({"t": T.exit_ts, "n": -1, "N": -notional, "R": -notional * T.rp})]).sort_values(["t", "n"])
    c = ev[["n", "N", "R"]].cumsum()
    return dict(max_n=int(c.n.max()), p95_n=float(np.percentile(c.n, 95)), max_N=float(c.N.max()), max_R=float(c.R.max()), p95_R=float(np.percentile(c.R, 95)))


def solve(T, scheme, cap=None, target=-0.20):
    lo, hi = 1e-4, (3.0 if scheme == "A" else 0.2)
    for _ in range(30):
        mid = (lo + hi) / 2; p, _ = pnl_scheme(T, scheme, mid, cap)
        (lo, hi) = (mid, hi) if stats(T, p)["dd95"] >= target else (lo, mid)
    return lo


if __name__ == "__main__":
    A = load_trades(); out = {}
    for lab, T in [("现在在用", A[~A.rule.isin(PAUSED)].reset_index(drop=True)), ("全部8条", A)]:
        print(f"\n######## {lab}：{len(T)} 笔，{T.ts.min():%Y-%m} → {T.exit_ts.max():%Y-%m}")
        res = {}
        for sch, cap in [("A", None), ("B", None), ("C", 0.06), ("D", None)]:
            x = solve(T, sch, cap); p, N = pnl_scheme(T, sch, x, cap); S = stats(T, p); C = concurrency(T, N)
            name = sch + (f"(总风险≤{cap:.0%})" if sch == "C" else "(每组上限 币4/股票3/金银2)" if sch == "D" else "")
            res[name] = dict(x=x, **S, **C)
            desc = f"每单名义 = 本金×{x:.3f}（开5倍保证金 = 本金的 {x / 5:.2%}）" if sch == "A" else f"每单打到止损亏本金的 {x:.2%}"
            print(f"{name}: {desc}\n   一年平均 {S['yr']:+.1%}；一年的中位 {S['yr_med']:+.1%}、最差5% {S['yr_p05']:+.1%}、亏钱的年份 {S['loss_yr']:.0%}；"
                  f"一年最大回撤 中位 {S['dd50']:.1%}、最差5% {S['dd95']:.1%}；5年里实际最大回撤 {S['dd_hist']:.1%}、最差一个月 {S['worst_m']:.1%}\n"
                  f"   同时最多 {C['max_n']} 单（95%的时候 ≤ {C['p95_n']:.0f} 单）；那时名义合计 本金×{C['max_N']:.2f}（5倍保证金 = 本金的 {C['max_N'] / 5:.0%}）；"
                  f"同时持仓全部打到止损 = 本金的 {C['max_R']:.1%}（95%的时候 ≤ {C['p95_R']:.1%}）")
        out[lab] = res
        # 页面原来的账户规则原样（每笔0.5% + 每组上限）
        p, N = pnl_scheme(T, "D", 0.005); S = stats(T, p); C = concurrency(T, N)
        res["原规则(0.5%+上限)"] = dict(x=0.005, **S, **C)
        print(f"页面原来的规则（每笔0.5% + 币4/股票3/金银2）：一年平均 {S['yr']:+.1%}；一年最大回撤 中位 {S['dd50']:.1%}、最差5% {S['dd95']:.1%}；5年实际最大回撤 {S['dd_hist']:.1%}、最差一个月 {S['worst_m']:.1%}；"
              f"被上限挡掉的单子 {(N == 0).mean():.0%}")
        # 按规则拆开看：同样尺寸下每条规则贡献多少、占回撤多少（用 B）
        qB = res["B"]["x"]; p, _ = pnl_scheme(T, "B", qB)
        by = pd.Series(p, index=T.index).groupby(T.rule).agg(["count", "sum"]); by["每年"] = by["sum"] / ((T.exit_ts.max() - T.ts.min()).days / 365.25)
        print("   按规则（方案B）：" + "；".join(f"{k} {v['每年']:+.1%}/年（{int(v['count'])}笔）" for k, v in by.iterrows()))
    json.dump(out, open("/tmp/contract_sizing.json", "w"), ensure_ascii=False, indent=1, default=float)

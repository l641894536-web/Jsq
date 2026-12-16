# Notes for Claude

This repo is the owner's market-data pipeline for backtests. The Claude cloud workspace cannot
reach market-data sites directly (egress policy blocks them), but it can reach GitHub, so a
GitHub Actions workflow fetches the data and commits it to branch `data`.

## Using the data in a backtest
```bash
git clone --depth 1 -b data https://github.com/l641894536-web/Jsq.git ~/market-data   # ~minutes, a few hundred MB
# refresh later:
git -C ~/market-data fetch --depth 1 origin data && git -C ~/market-data reset --hard FETCH_HEAD
```
```python
import sys; sys.path.insert(0, "/home/claude/jsq")
from market_data import load
load.status()                                   # what the last run did, newest dates per source
load.a_share(start="2024-01-01", adjust="hfq")  # raw / hfq / qfq; plus a_share_stocks(), a_share_index()
load.us_daily(["NVDA", "GC=F"]); load.us_hourly("GC=F")
load.binance("1h", "XAUUSDT"); load.binance("1d")  # 1d = every USD-M perp; 1h/15m = watchlist
load.binance_spot("1h", "PAXGUSDT")            # spot gold token, 1h/15m back to 2020 (XAUUSDT perp only from 2025-12)
load.dukascopy(["XAUUSD", "XAGUSD"])           # interbank spot gold/silver 1h from 2020; cleaner than PAXG before 2025 (thin book, spiky wicks)
load.dukascopy("XAUUSD", interval="5m")        # 5-minute bars built from Dukascopy 1-minute files (complete months)
load.dukascopy(["XPTCMDUSD", "COPPERCMDUSD"])  # platinum / palladium / copper / natural gas CFDs 1h (GASCMDUSD, XPDCMDUSD); price checked vs PL=F/HG=F
load.binance_funding(["BTCUSDT"])                # funding-rate settlements 2020→ (finished months), 7 coins + XAU/XAG + AMD/MU/DELL/NVDA/TSLA/SPCX
load.binance_metrics("BTCUSDT")                   # hourly open interest, long/short ratios, taker buy/sell ratio, 7 main coins from 2021-12
```
Local pandas has no pyarrow, so storage is CSV + xz, monthly partitions (`<dataset>/YYYY/YYYY-MM.csv.xz`).

## Pipeline facts
- Workflow: `.github/workflows/market-data.yml`, daily 22:17 UTC; also runs on pushes to
  `market_data/**` (mode from `market_data/push_mode.txt`: `smoke` writes to `data/_smoke/`, `full` is real).
- `data` branch is force-pushed as one orphan commit each run (no history bloat).
- A-share backfill is time-budgeted; if unfinished the workflow re-dispatches itself (max 12 times).
- A-share bars are UNADJUSTED; `load.a_share(adjust=...)` builds the factor from the exchange
  pre-close (prod of close[t-1]/preclose[t]), so adjusted returns equal pctChg exactly (verified on
  3.4M rows). baostock's `adj_factor.csv.xz` is kept but has spurious records (sz.000001 2020-12-31).
- Stock perps are validated against the US share price (median ratio within 3%, corr >= 0);
  look-alike crypto tokens (C, F, O, MET...) and CLUSDT (crude oil) are rejected.
- Binance REST is geo-blocked from US runners, so klines come from the data.binance.vision archive
  (newest bar = yesterday UTC). Stock perps (e.g. TSLAUSDT) are auto-detected and get intraday bars.
- Dukascopy throttles GitHub runners (503 / timeouts); the 1h backlog of US stocks is still filling. New symbols in
  `DK_COMMOD_1H` are fetched first, and the stage gives up after 40 consecutive refused months.
- Check a run without auth: `curl -s https://api.github.com/repos/l641894536-web/Jsq/actions/runs?per_page=3`.
- The owner wants the workbench to be usable and kept up to date; research / strategy code may live
  in this repo (owner, 2026-11-08). Don't block useful changes on "the repo is public".

## Workbench (交易台, GitHub Pages)
- Branch `gh-pages`: `index.html` (live Binance charts + 市场环境 block), `env.json`, `env_static.json`
  (research conclusions shown on the page; edit by hand), `snapshot.json`.
- Contract card verdicts come from `env_static.json` `contract_stats` (built by `research/build_contract_stats.py`):
  key `breakout|E|bull/bear|long/short`, groups stock_main / stock_other / stock_nontech / crypto / commod / XAUUSD / XAGUSD.
- `env.json` is rebuilt by `.github/workflows/env-page.yml` after every successful `market-data` run,
  using `pages/env_pipeline.py` (A-share sentiment temperature + bull/bear, US 200-day lines / VIX /
  stop line, plus `live` baselines). The page then updates intraday on its own: A-share quotes from
  qt.gtimg.cn (`s_` format, 400 codes per request), US from Binance QQQUSDT / SPYUSDT perps.
- 首页"今天能做什么"清单和结论卡用同一个突破信号函数（`brk`，源码 `research/workbench_card.js`），和 `research/contract_bt.py` 出场F逐笔对账
  （`research/parity_check.py`）。只有回测有优势的才会显示"可以做"：黄金/白银（自身50日线上方做多，2026-11-11 起由200日线改为50日线，research/metals50_stats.py）、7个主流币（比特币50日线上做多/下做空）、
  AMD/美光/戴尔（牛市突破做多、熊市回调企稳）。币和AMD/美光/戴尔牛市突破的结论卡给"赚了再加"价位（3成→1R加3成→2R加4成，research/pyramid_bt.py），金银和回调企稳一次性开。单只股票自己的成绩（`sym_*`）不当依据。成绩统一写成"100U开5倍每次赚亏多少U"（`contract_stats` 的 `u|环境|方向`）。
- market-data 续跑（机器人 workflow_dispatch）结束后不会触发 env-page 的 workflow_run，所以 market-data 最后一步显式触发 env-page。
- 界面（2026-11-11 起）是白底"仪器面板"风格，参照用户发的视频。数据图脚本源码 `research/workbench_viz.js`（内联在 index.html 的 `<script id="vizjs">`）：
  规则小球板读 gh-pages 的 `balls.json`（现行规则近5年每一笔的U，由 research/risk_bt.py 的 risk_trades 导出；规则改了要重新导出），
  价格山脊图用币安日线最近20天波动 + 卡片的规则止损（`JSQ_PLAN()`）或"我已经有仓位"里填的止损。字体自带在 gh-pages `fonts/`（Doto 点阵、JetBrains Mono），不要再引 Google Fonts（国内打不开）。
- 首页"我的持仓"可以连币安只读 API（用户自己建 key，只勾"允许读取"）：密钥只存手机 localStorage（`jsq.bnkey`），
  经币安 WebSocket API `wss://ws-fapi.binance.com/ws-fapi/v1` 的 `v2/account.position` / `v2/account.status` 读（REST 不允许网页跨域带
  X-MBX-APIKEY）。每分钟同步，覆盖 `jsq.pos.*`（src=bn），止损读不到、沿用手填；本金填合约账户 totalMarginBalance。Claude 不经手密钥。
- 页面结构（2026-11-12 重排）：一行页头 + 底部四个入口 今天/品种/正股/验证（`#tabs` 是 `.dock`，`setTab` 在 card.js，默认"今天"）。
  今天页 = 现在要做的（`renderTodo`：持仓要动的 + 可以做的信号）、我的持仓（持仓尺 `railHTML`、仓位格子）、离信号多远（跑道 `sigLane`）、大环境（跑道 `renderEnvLanes`）。
  品种页 = 原来的结论卡/山脊图/小球板/K线；放量跳空清单在正股页。验证页 = 规则体检（含"最近半年变差"自动警报）、模拟账户（balls.json 按月打乱重排500次）、
  每半年成绩热力图、自动记账 vs 回测预期带子、影子规则（ledger.py 的 `shadow`：没采用/换下来的做法同时记账）、进化日志（gh-pages `evolution.json`，手工维护）。
- 正股页（2026-11-13）"正股：现在买什么"（`research/workbench_picks.js`，内联在 index.html `<script id="picksjs">`）：美股名单读 gh-pages `stocks_us.json`
  （`pages/stocks_us.py`，env_pipeline 每天生成：营收+净利润同比都前30%、近半年不是最弱30%、离一年高点不到30%；跌太多的列"观察"并给回到线上的价格），
  A股观察名单读 `stocks_a.json`（新增字段 amt=近20日均成交亿、dd=离一年高点）。依据 research/us_entry_bt.py（直接买、单只不设均线止损）。
  "美股当晚 → 第二天A股"面板的数字写死在脚本里，来自 research/us_cn_link_bt.py（重跑后要手动改 LINK 常量）。
- 正股页"A股短线情绪：现在在哪一段"（2026-11-13，`research/workbench_cycle.js`，内联 `<script id="cyclejs">`）：阶段 = 情绪温度 + 和前5天平均比，
  env_pipeline 写进 `a.today.phase`（另有 zbl 炸板率、prem 涨停次日）；各阶段数字在 env_static.json 的 `gap_research`（env_pipeline 原样带进 env.json，
  由 research/build_gap_research.py 生成）。查个股（`research/workbench_stock_lookup.js`）加"开盘习惯"：stocks_a.json 新字段 gu_n/gu_f/gu_x、gd_n/gd_f/gd_x
  （近250天高开/低开2~7%之后）、vq（波动五分位）、ztk（最后一天连板数）；盘中从 qt.gtimg.cn 取单只完整行情（f[3]现价 f[4]前收 f[5]开盘）对照今天的开盘。
- A股小市值轮动（2026-11-14，research/ashare_factor_bt.py → ashare_small_bt.py）：日均成交≥3000万、非ST、上市满250天里总市值最小30只，每月第一个交易日换。
  stocks_a.json 新字段 cap（总市值亿，最近一期财报总股本×收盘）、sm（市值排名1..60），顶层 small.cut30。正股页"A股"段落显示名单和选股方法体检（FAC 常量写死在 workbench_picks.js）。
  `pages/stock_ledger.py`（env-page 里 ledger 之后跑）每月第一次出数据时记一篮（A股小市值30、美股成长名单），写 gh-pages `stock_ledger.json`，验证页"正股名单记账"显示。
- A股交易做法体检（2026-11-14，research/ashare_trader_bt.py：打板/接力/回马枪/回踩/超跌/断层/二八/行业轮动/隔夜/节前）；结果常量 TRD/TRD2 写死在 workbench_picks.js。
  小市值"刹车"（research/ashare_brake_small.py）：全A等权跌破20日线清仓；env_pipeline 写 `a.today.ew_vs_ma20`、`live.a.ew_sum19`，页面 JSQ_LIVE_A.ew_vs20 盘中估算。
- A股5分钟线（2026-11-14）：`market_data/a_share_min.py`（baostock，6进程，config.A_MIN_CODES = 用户持仓 沪电/工业富联/国泰半导体ETF + 同类科技股，2021起），
  存 data 分支 `a_share/min5/`，`load.a_share_min()`；push 到 market_data/** 时只跑 `market_data/push_only.txt` 里的阶段（现在是 us，2026-11-14 加了15只科技类ETF 的 Yahoo 日线），定时任务照常全跑。
  研究 research/ashare_intraday_t.py / _t2.py；正股页"我的科技股"（`research/workbench_tech.js`，内联 `<script id="techjs">`）盘中用腾讯分时
  （web.ifzq.gtimg.cn/appstock/app/minute/query?_var=…，没在沙盒里实测过，取不到就只用 qt.gtimg.cn 报价）提示高开等9:45、低开开盘附近做T。
- 被套了怎么办（2026-11-14，research/holder_bt.py / holder3_bt.py / holder_entry_bt.py，"离一年高点跌30%"后250天）：正股页最上面"我的正股"
  （`research/workbench_hold.js`，内联 `<script id="holdjs">`，持仓存 localStorage `jsq.mystk` = [{c,cost,u份数}]）。规则：反弹不卖（死扛比反弹卖一半多5~6个点）；
  只在大盘在200日线下（A股全A等权、美股纳指100）且个股60天没比大盘多跌20%时，按一年高点×0.63/×0.56各加1份，最多3份；否则上限1份，超过的在第一波反弹（这轮低点×1.15）卖掉。
  数据：stocks_a.json 新字段 px/m60/v200、顶层 mkt60、`etf` 块（A_MIN_CODES 里的ETF，用5分钟线拼日收盘，拆分按整数比例折算）；stocks_us.json 的 `hold` 块（美股范围约570只 + qqq60）。
  env-page 的 data 稀疏检出加了 /a_share/min5。页面里的回测数字写死在 workbench_hold.js 的 ST 常量。
  2026-11-14 第二版（用户：只说拿着不算策略、要卖在高处、先做A股）：research/ashare_swing_bt.py（大盘参照7种比较→全A等权最好；反弹vs反转7条迹象，
  stocks_a 字段 rsc = 第一波反弹那天对上几条，-1 = 没在反弹里）、ashare_swing2_bt.py（被套后12种高抛低吸都不比拿着强）、ashare_top_bt.py（大涨50%后创新高：
  回落10%卖一半；stocks_a/etf 字段 ru = 近一年有过这种事件）。都有 2016-07→2021-10 复核（WHICH=old）。
  同日第三版：按当时视角重测（ashare_top2_bt.py 反复'回落卖一半/创新高买回'、ashare_top3_bt.py'比60日线高40%卖一半/回到60日线买回'），页面改用后者，字段 v60（A股/ETF/美股 hold 块）。
  同日修正（用户核对）：top3/top4 卖半时股数写死0.5（已改，结论作废）；以 research/ashare_top5_bt.py 为准——完整记账（实际股数、收盘信号次日开盘成交、一字板顺延、每笔0.15%、每日净值回撤、持股比例、按月分块自助法区间），只比三组：一直持有 / 偏离60日线40%卖半 / 结构破坏后减仓。不要再靠'多数时候更好'或'分组不稳定'下结论。
  第二次修正（用户核对）：research/ashare_top6_bt.py——固定科技池（证监会 C39/I63/I64/I65）、ETF 单独（Yahoo 日线，clean_etf 处理拆分/单日错价）、
  开盘成交按涨跌停价判断（前收先 round 到分，r2 带 1e-6 容差；apanel 是 float32）、对照"固定94%股票"（不要按事件自己的平均持股配，有后视偏差）、
  区间=月度序列 Newey-West(12) 和 12个月块自助取宽。结论：全A显著、科技池/C39 两段都不显著、ETF 样本太少 → 页面标"候选"。
  页面持仓 h.s60="half"/s60d/s60p 记这一轮已卖半（"已卖一半/已买回"按钮）。前向记账 pages/top_ledger.py（env-page 里跑，写 gh-pages top_ledger.json，
  验证页"候选规则前向记账" #tledPanel）：规则冻结 2026-11-14，只记 2026-11-16 起的新事件，每天从事件当天重算；和 top6 逐笔对过（2592 个事件一致，
  只差起始头4个月——记账把起始日之前的事件也算进60天冷却）。不要改 top_ledger 的规则参数；要改就另起一个版本。
- 科技股入场/退出拆开检验（2026-11-15，用户定的口径）：research/ashare_entry_bt.py（跌30%后 立即买 vs 第一波反弹/低点×1.3/回踩确认/站上60日线/60日新高，
  H=20/60/120 同一终点、没入场记现金0、次日可成交开盘、四段按起点分、每段末尾 H+5 天的起点剔除；STATIC=1 对照"立即买固定同比例"；WHICH=etf 跑15只ETF）、
  research/ashare_exit_bt.py（月初手里拿着，4种下降结构离场 vs 一直拿着；STATIC=1 对照"起点就只拿同样比例"）。结论：确认入场和趋势离场的风险下降都来自仓位小，
  和固定同比例比都更差。数据都反复看过，不称样本外。
- 行情结构图（2026-11-15，只描述结构、不是策略）：research/swing_chart.py [输出目录]——沪电/工业富联/国泰半导体ETF/紫金/风华/浪潮 的摆动高低点。
  转折幅度逐日因果计算（5×之前250日日收益标准差，限制12%~22%）；收盘反向走够幅度才"已确认"，否则"候选"。三种价位分开叫：算法确认价 / 局部结构参考价 / 中期压力位。
- 黄金宏观对照（2026-11-17）：research/gold_macro_bt.py——美元指数/10年美债利率/TIP 在各自50日线上下，对黄金之后20/60天和日线做法的影响；结论：同日反向关系存在，但当信号或过滤条件都没有稳定增益。US_EXTRA_STOCKS 加了 TIP、DX-Y.NYB。
- 美国大数据日研究 research/event_bt.py（CPI/非农/议息日期写死在脚本里，来自美联储和 BLS 官网存档）：结论在 env_static findings。今天页"美国大数据"（2026-12-15，`renderEvents` 在 card.js）读 gh-pages `events.json`
  （手工维护：bls.gov 2027 发布表 + federalreserve.gov 2026-11-12 的2027议息日程，存 UTC 时间；**每年年底补下一年**），只提醒、不挡信号。
- 严格体检（2026-12-14，research/rule_audit.py）：首页8条合约规则用 pages/ledger.py 同一套函数从2021-11回放（币=币安1h，金银=Dukascopy现货1h，AMD/美光/戴尔=Dukascopy正股交易时段），
  判定标准写在脚本开头（可靠/候选/不用；周聚合 NW+块自助取宽、四段、同环境随机进场20次）。结果：单条都是候选，合起来显著（每笔+3.0U）。
  机械报警：最近183天回放合计 < 以前任何一个半年（月末滚动）→ 暂停。`python3 research/rule_audit.py --static <gh-pages>/env_static.json` 写 `rule_audit`
  （rows/pause/pooled），env_pipeline 原样带进 env.json；页面 `grade()` 遇到 `rule_audit.pause["<statKey>|bull/bear|long/short"]`（回调企稳用 `stock_main|bear|dip`）
  返回 "paused" → 不进"可以做"、结论卡写"暂停（只记账）"；验证页"每条规则的严格体检"（`renderAudit`，在 workbench_viz.js）。ledger.py 照常记所有规则。
  **每月重跑一次**（不再是历史最差就自动恢复）。2026-12-14 暂停：AMD/美光/戴尔牛市突破+技术面翻多、白银50日线上突破。
  现在是手动重跑（研究会话里跑）；自动按月跑的 GitHub workflow 草稿没提交，要用户同意才加。记账文件路径用环境变量 LEDGER。
- 均线刹车严格重测（research/ma_brake_strict.py 指数自身、research/ashare_brake_small_strict.py 小市值30只）：第二天开盘换、对照"一直只拿同样比例"，都没优势 → 页面不再推荐刹车
  （ashare_brake_small_strict 依赖 /home/claude/bt/_factors.pkl、_strategy.pkl、_asent.pkl：先跑 ashare_factor_bt.py（要 fund 分支克隆在 /home/claude/fund）、
  用 world('2015-01-01')["s"] 存 _asent.pkl、再跑 ashare_strategy_bt.py）。
- 被套加仓条件严格重测（research/ashare_add_strict.py）：条件满足时加的那份比不满足时同月多赚10~12个点，科技池四段都正 → 规矩不变，holdjs 加了一句。
- 正股页'我的正股'（2026-12-15）：顶部'放在一起看'（`mixHTML`，读 stocks_a.json 的 `corr` = A_MIN_CODES 个股+场内ETF+EW 近250天日涨跌相关）、每只'拿着还是换成大盘'（`NOW` 常量，按月平均）、
  ETF 字段 `trk`（"us" = 跟踪美股，页面大盘看纳指100）和 `prem`（溢价估算，env_pipeline 用 Yahoo 159659.SZ/QQQ/CNY=X）。研究里的'平均'一律用按月平均（和区间同口径），不要用单次平均。
- 持仓从现在起（research/holding_state_bt.py）：深跌科技股在全A等权200日线下时一年平均跑赢全A（+10%），自己多跌20%以上的那种 +5.5% 不显著；增速高没额外帮助。159659 溢价用 159659/上一个QQQ收盘 比过去一年中位数估（CNY=X 2026-12-14 加进 Yahoo 列表，之后可扣汇率）。
- 外盘→A股开盘（research/overnight_open_bt.py）和"涨了卖、跌破卖价才买回"（research/stuck_swing_bt.py）：都不赚，没做成规则。sz.159659（纳指100ETF，用户持仓）已加进 A_MIN_CODES 和 US_EXTRA_STOCKS。
- 同步源文件：index.html 里内联的 workbench_card.js（第6个 <script>，无 id）、vizjs、picksjs、holdjs 改了要把源文件也改成一样（按前300字符对上块，再整体覆盖）。
- **合约主线（2026-12-15 用户纠正）**：只研究用户做的 AMD/美光/戴尔/SPCX 股票合约 + 黄金/白银，每个单独算、牛熊分开；目标=每天找准方向挣一波、大行情拿住、避免爆仓。
  币的规则和记账照跑但不当主线；不要把正股持仓的结论/毛病带进合约。research/contract_liq.py（最多开几倍 → card.js `MAXLEV`）、research/user_method_bt.py（用户自己的做法：扣费后基本白做）、research/daily_direction_bt.py（每天定方向76组都没过关）、research/gap_event_bt.py（大跳空日/大数据日也没有）。
- 不设止损/换出场/外部过滤（2026-12-15，research/exit_nostop_bt.py，盯市+风险拉平比）：都不比现在好，规则不变。
- 合约账户规则（2026-12-15，research/contract_sizing.py，读 rule_audit 的 /tmp/rule_audit_trades.pkl，要先跑 rule_audit.py）：每笔止损亏本金0.25%（`ACCT_RISK`）、不设品种个数上限、
  所有仓位一起打到止损 ≤ 本金6%（`ACCT_TOTAL`，`openRiskU`/`riskFull` 在 card.js）；取代 risk_bt.py 的'0.5% + 币4/股票3/金银2'。标准：一年最大回撤95%不超过20%（Claude 定的）。
- 模拟仓（今天页 `renderPaper`，2026-11-13）：以 ledger.json 为准，页面用实时小时线把没平的单子往前推（`sigEngine` 的 trace 带出场价/原因），
  记账数据之后新出的信号先记成"今天的"；和 ledger.py 逐笔对过（同一时间、同一原因、U 差 <0.6）。ledger.json 另有 `replay30`（最近30天回放，不算验证）。
  验证页"模拟仓按规则看"（`renderPaperRules`）拿已平单和这条规则5年回测平均比。我的持仓每笔下面有止损拉杆（`initStopBars`），拖动/输入实时分析，松手才存。

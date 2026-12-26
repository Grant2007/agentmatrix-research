# 本地 L2 八门运行手册（本机真值面板口径）

> 适用范围：本机自带 `runtime/l2/validation_panel.parquet`（baostock + qlib `cn_data` 拼出的 A 股日频真值面板），
> 用**常驻 CLI 入口**跑八门，不再依赖 ad-hoc runner。
> 与 `docs/delivery/runbook_hermes.md` 的区别：那份是 115 服务器 / RQData 全景口径（13M 行），
> 这份是本机 L2 口径（**483,903 行 / 28 列 / 1,615 交易日 / 493 代码**）。

## 1. 两步跑完一批（常驻命令）

```bash
cd C:\QuantResearch\am-upstream
PY="C:/QuantResearch/agentmatrix-research/.venv/Scripts/python.exe"

# ① 从真值面板重建八门输入（候选清单 + 因子值长表 + sidecar）
$PY scripts/build_gate_inputs_from_panel.py
#    -> runtime/l2/gate_inputs/candidates.csv
#       runtime/l2/gate_inputs/factor_values.parquet (+ .json sidecar)

# ② 八门批量验证（正式判定）
$PY -m research_core.factor_lab.cli validate-batch \
  --candidates runtime/l2/gate_inputs/candidates.csv \
  --config configs/validation_gates.yaml \
  --panel-file runtime/l2/validation_panel.parquet \
  --factor-file runtime/l2/gate_inputs/factor_values.parquet \
  --segment oos \
  --output-dir runtime/l2/batch_run_24
#    -> batch_run_24/batch_summary.csv + batch_manifest.json
#    逐因子明细仍在 data/factor_lab/validation_runs/<factor_id>/
```

退出码：`0` 全部跑完（`validated` 与 `rejected` 都是 0，**必须读 `status`**）；`3` 有因子报错但整批已跑完；`2` 输入契约错误。

**统计口径只认 `batch_run_*/batch_summary.csv`**，不认终端打印。

## 2. 结果怎么回到因子字典（qfs 侧）

```bash
cd C:\QuantResearch\qfs\factor-db
$PY scripts/apply_gate_results.py --apply     # 取【最新】batch_run，写 gate_validation
$PY scripts/pipeline.py                       # 或分步：score -> review_clean -> freeze -> export
$PY scripts/review_triage.py                  # 不在 pipeline 内，必须手动重跑
```

- `apply_gate_results.py` 每次自动取**最新** `runtime/l2/batch_run*/batch_summary.csv`（按 mtime），旧批次目录保留。
- 顺序硬约束：`apply_gate_results` 之后必须 `score → freeze → export`，否则导出读的是旧标签。
- 字典里 `screening_status` 的**唯一真源是八门**：`validated` 且原为 `needs_human_review` → 升级 `qualified_candidate`；
  `rejected` 且原为 `qualified_candidate` → 降级 `needs_human_review`（写理由）。
- `gate_validation` 还记录**验证器实际用的方向**（见第 5 节）。

## 3. 八门门槛（`configs/validation_gates.yaml`，不要随意改）

| 顺序 | 门 | 阈值 |
|---|---|---|
| 1 | `coverage` | 日覆盖率 ≥ 0.95 |
| 2 | `rank_ic` | \|mean\| ≥ 0.01 且 \|t\| ≥ 1.65 |
| 3 | `oos_seal` | 样本外封存校验 |
| 4 | `style_r2` | 风格 R² 均值 ≤ 0.80 |
| 5 | `residual_ic` | retention ≥ 0.50（去风格后残差 IC 保真度） |
| 6 | `cost_adjusted_return` | 净年化 > 0 |
| 7 | `dd_vol_ratio` | ≤ 3.0 |
| 8 | `parameter_perturbation` | 0.8× / 1.2× 窗口扰动仍过 |

`ic_ir` 是**默认关闭**的可选门（`enabled: false`），打开会改变门数与顺序。

## 4. 公式编译器算子注册表（新增算子必须四处齐改）

三张表都在 `research_core/factor_lab/formula_compiler.py`，
**新增一个算子要同时改**：实现函数 + 注册表 + 代码生成分支 + `globals` 绑定，
并写一份合成面板单测（照 `tests/test_formula_compiler_ema.py` / `_zscore.py` / `_trend.py`）。

| 表 | 个数 | 成员 |
|---|---|---|
| `_PANEL_OPERATORS`（截面 / 面板级） | 16 | `CORR COV DECAY_LINEAR DELAY DELTA INDNEUTRALIZE MAX MEAN MIN RANK SCALE STD SUM TS_RANK Z ZSCORE` |
| `_SERIES_OPERATORS`（序列一元） | 4 | `ABS LOG SAFE_DIV SIGN` |
| `_WIDE_OPERATORS`（滚动 / 宽表） | 7 | `EMA REGBETA RESIDUAL SMA TS_RSQ TS_SLOPE WMA` |

`/` 自动翻 `safe_div`。`runbook_hermes.md` 第 3 节的因子值契约不变：扰动变体名 `<factor_id>|window=<w>`。

## 5. 已锁定的取值口径（读者容易误解的地方）

| 因子 | 取值 | 说明 |
|---|---|---|
| `macd` | **HIST（柱状线）** | `EMA(CLOSE,12)-EMA(CLOSE,26)` 再 9 期 EMA 的差；12/26/9 三个参数在扰动时要**同步缩放** |
| `kdj` | **K 线** | `SMA((CLOSE-MIN(LOW,9))/(MAX(HIGH,9)-MIN(LOW,9))*100, 3, 1)`；RSV 窗口可变，`SMA(·,3,1)` 是定义写死 |
| `EMA(x, n)` | alpha = 2/(n+1)，首个有效值播种 | 长面板实现 `_ema_long_panel` |
| `TS_SLOPE(y, n)` / `TS_RSQ(y, n)` | 对 1..n 做滚动 OLS | `lex_trend_slope` / `lex_trend_strength` 用；R² ∈ [0,1] |
| `RESIDUAL(y, x, w)` | 滚动 OLS 残差 | `IVOL_60_MKT = STD(RESIDUAL(daily_return, index_return, 60), 60) * 252 ^ 0.5` |

**方向口径（重要）**：八门用的方向由 `deterministic_validation.py` 按**训练段 IC 符号**定
（`direction = 1 if train_mean >= 0 else -1`）。字典 `direction` 与候选清单 `direction` 都不是真源；
`gate_validation.direction_used` 记录真正用的符号，`direction_declared` 只在两者不一致时出现。

## 6. 现状（2026-12-24，`batch_run_29`）

- 门输入 **48 因子**，面板 **32 列**（含 `gross_margin` / `index_return` / `sue` / `eps_q` / `roe` / `np_margin` / `total_share` / `mkt_cap`）。
- 结论：**1 validated（`nret_20`）/ 47 rejected**，无 error、无 needs_human。
- 字典 135 条：`83 rejected / 48 needs_human_review / 3 reference_only / 1 qualified_candidate`。
  （`reference_only` 3 条 = 八门实证的重复副本，见下「重复」一节；`dict_tier` 不变量仍是
  rejected→dictionary_only，其余 candidate。）
- 失败门分布（48 条累计）：`cost_adjusted_return` 41、`residual_ic` 30、`rank_ic` 18、
  `coverage` 6、`style_r2` 3、`dd_vol_ratio` 3、`parameter_perturbation` 3。
- 成本门定论（`factor-db/data/raw/gate_cost_diagnosis.md`，该报告基于 `batch_run_20` 的 31 条：
  成本失败 14 条里 12 条 gross ≤ 0）：**净 = 毛 − (252/stride)·turnover·round_trip** → **降换手救不了**。
- `in_panel` 还剩 3 条未过八门：`dw_utd` `dw_momentum_volume_adjusted`（需分钟数据）、`hibor_6cebfdfe`（指数择时策略，非截面对齐）。
  （`dw_rpv` 已在三十一期补跑：8 门过 7、卡 `cost_adjusted_return`，见 §6 末尾。）
  2026-12-24 二十期：`dw_utd` 用**腾讯 ifzq 5 分钟线**做了一次**近端试跑**（2026-06-24..08-31，49 个交易日），
  结论 **rejected**（失败门 `cost_adjusted_return` −0.3889、`dd_vol_ratio` null）——详见 `docs/DW_UTD_TRIAL_RUN.md`。
  该结果**只是量级参考，未写回字典 `gate_validation`**，正式口径仍以 `batch_run_29` 的 48 条为准。
  试点配套：面板 `runtime/l2/validation_panel_utd.parquet`（33 列 = 正式 32 列 + `min_vol_std`，正式面板未改）、
  输入 `runtime/l2/gate_inputs_utd/`、配置 `configs/validation_gates_utd_trial.yaml`（只改 split 日期、阈值未动）、
  结果 `runtime/l2/utd_trial/`；`build_gate_inputs_from_panel.py` 新增 `--only` 与「缺列自动跳过」。
- `std_in_panel` **52 条** = 48 条已过八门 + 上面那 4 条（`mo_return` / `mo_mom_3m` / `mo_mom_6m` / `mo_mom_12m`
  已在 `batch_run_24` 补齐，月频 ≈ 21 交易日/月折算；`dw_candle_five_price_proxy` 在 `batch_run_25`、
  `mo_volatility`（`STD(RETURN, 21)`，按月 ≈ 21 交易日取月内日收益标准差）在 `batch_run_26`、
  `mo_roe` / `mo_np_margin`（面板补 `roe` / `np_margin` 两列后，`DELAY(x, 63)` = 滞后一季度）在 `batch_run_27` 补齐、
  `mo_pe` / `mo_ps` / `mo_pcf`（字典静态估值，面板只有 TTM 报价 → `MEAN(pe_ttm|ps_ttm|pcf_ttm, 20)`）在 `batch_run_28` 补齐、
  `mo_log_mcap`（面板补 `total_share` / `mkt_cap` 两列后 `LOG(MKT_CAP)`，股本按 baostock `pubDate` PIT）在 `batch_run_29` 补齐）。
- 重复已由验证器实证并**落库**（`factor-db/scripts/gate_duplicate_scan.py` → `data/raw/gate_duplicate_scan.md`）：
  48 条里 **3 组 6 条**指标向量逐位同值。脚本 `--apply`（流水线 `dup_scan` 步）自动选正本 3 条、
  副本 3 条写 `duplicate_of` + `duplicate_of_evidence` + `screening_status=reference_only`（留档不入策略池）：
  `dw_candle_five_price_proxy`→`kplus_20`、`mo_return`→`reversal_1m`、`mo_turnover`→`turnover_20`。
  选正本规则（确定性）：字典声明方向与验证器 `direction_used` 一致优先 → `score_final` 高 → 名字序；
  正本一个字段不动，只动副本；幂等（重跑 `applied=0`）。
- 2026-12-24 廿二期（抓新因子补位）：库存 4 条未过八门的都是自研/自抓，换新。从已入库的
  `catalog_dictionary_1125.csv` 里挑出 6 条「未进字典 + 只用现有 32 列面板 + 与现有同族不撞」
  的因子（5 条 WorldQuant Alpha101 量价秩相关族 + 1 条 24 月动量），零新数据。跑法见
  **`docs/ROUND6_NEW_FACTORS.md`**（两个坑：`train_start` 要挪到 2020-01-06；
  `CORR/COV` 会出 ±inf 已在 `_series()` 归为 NaN）。结果：6 条全 rejected，**4 条只差成本门**
  （IC t 5.3–6.9 但扣成本亏 = 信号真、换手贵）。字典 135→141、in_panel 52→58、八门 48→54。
- 2026-12-25 廿三期（持有期 10→20 天口径试验）：不是「高频因子」(我们全程日频、每 10 个
  交易日换仓)。疑点只是换仓是否太频繁。只改 `primary_horizon`/`rebalance_stride` 10→20
  （门槛、成本 3bp、五分位、切分全不动），新增 `configs/validation_gates_h20*.yaml`，
  结果另落 `data/factor_lab/validation_runs_h20/` 不覆盖 10 日证据。`batch_run_31`(6)+
  `batch_run_32`(48)，error=0。**结果：20 日口径下 `lex_trend_strength` 全过（净 +6.72%）+
  `wq_alpha44` 全过（净 +0.43%）；但 10 日口径唯一合格的 `nret_20` 在 20 日反而不过。**
  详见 **`docs/HOLDING_PERIOD_20D_TRIAL.md`**。注意：`apply_gate_results.py` 已改成默认只认
  `configuration_file == validation_gates.yaml` 的批次，否则试验批会覆盖正式标签；20 日结果
  尚未写回字典（待口径拍板）。
- 2026-12-25 廿四期（**正式口径 = 20 日**，已落地）：`apply_gate_results.py` 的
  `OFFICIAL_CONFIGS = (validation_gates_h20.yaml, validation_gates_h20_wq.yaml)`、`RUNS` 指向
  `validation_runs_h20`；`main()` 改成**合并两批**（`batch_run_32` 48 条 + `batch_run_31` 6 条
  = 54），`source` 写明 `primary_horizon=20`。写回后字典
  `statuses = rejected 83 / needs_human_review 53 / qualified_candidate 2 / reference_only 3`，
  **合格池 n=2（`lex_trend_strength`、`wq_alpha44`）**、近过候选 13 条；`nret_20`
  从 `qualified_candidate` 降级（`downgraded=1`，20 日下净 −18.47%）。
  `build_strategy_from_pool.py` 同步：`DEFAULT_CONFIG` 改 `validation_gates_h20.yaml`（换仓 20 日）、
  `DEFAULT_FACTOR_FILES` 读两批因子值（`gate_inputs` + `gate_inputs_wq`），`--factor-file` 可重复传。
  重跑策略：信号 20 条、headline `composite_icir_dedup` 全样本年化 6.22%/超额 +4.52%/回撤 29.7%、
  **样本外仍为负超额 −2.28%**（`composite_pool` 样本外 +2.11%）。
  护栏：`qfs/tests/test_gate_batch_selection.py` 3 条改为锁「正式白名单 + 两批合并覆盖 54 条」。
- 2026-12-25 廿五期（换仓周期 5/10/20/30/60 天 × 持仓数 30/50/100 只敏感性扫描）：只拧 `--stride`
  或 `--top-n`，其余全不动，产物落 `runtime/l2/stride_scan/s5|s10|s20|s30|s60/` 与
  `runtime/l2/topn_scan/n30|n100/`（不覆盖 `strategy_run/`）。**「越慢越好」只在 5→20 天成立**：
  headline `composite_icir_dedup` 全样本超额 −8.00 / +1.46 / +4.52 / +3.09（30 天回落）/ +6.62（60 天），
  样本外 −8.63 / −3.85 / −2.28 / **−0.09** / −0.21；`composite_pool` 样本外 −2.70 / +0.63 / +2.11 /
  +0.34 / +0.44。累计成本（净净值曲线实测）58.96 / 33.34 / 18.41 / 12.55 / 6.46%（5 天档扣费前年化
  +2.62% 但扣费后 −6.30%）。持仓数无最优（30 只样本外 −4.24%、100 只 −1.07%）。
  **最要紧：7 种配置里头部信号样本外超额从没正过**（最好 −0.09% 打平）→ 参数已到边际、问题在因子本身，
  下一步按序：①分年体检 ②行业/市值中性化 ③换因子/补新数据维度。详见 **`docs/STRIDE_SENSITIVITY_SCAN.md`**。
- 2026-12-25 廿六期（分年 IC 体检，回答「该不该换因子」）：对 **158 条有因子值的因子**逐年算
  20 日 RankIC（口径照抄验证器：`_eligible_panel` / `_daily_rank_ic` / 截面 ≥20 / spearman，
  **方向用训练段 2020–2022 定符号**再看样本外）。产物 `runtime/l2/yearly_ic/yearly_ic.csv`。
  **结论：因子没死，别换因子** ——
  ① 方向调整后样本外中位 IC：2023 +0.0054 / 2024 +0.0198 / **2025 −0.0009** / 2026 +0.0278，
  正占比 59% / 76% / 48% / 79%；158 条里样本外均值 >0 的 123 条（78%）；
  ② 池内 15 条在 158 条中的百分位四年稳在 **61–65%**（八门筛选在样本外仍有效）；
  ③ 策略逐年超额 2020–2026：+5.01 / +6.98 / +9.46 / +3.63 / **+19.47** / **−14.62** / −0.65
  （7 年 5 年为正，**只有 2025 一年大幅负**，那年基准 +21.19% 而策略 +6.57% → 风格错位）；
  ④ **2026 年 IC 最强（+0.0278、79% 为正）但策略超额只有 −0.65%** → 卡在「IC 怎么变成钱」这一段：
  等权 top50 + 无中性化（≈单一风格押注）＋ 权重冻在训练段（`wq_alpha3` 16.9%、`lex_price_volume_confirmation` 14.0%，
  而 2026 最强因子 `lex_trend_strength` 只 2.6%）。故下一步是 **中性化 + 滚动重估权重**，
  换因子/补数据排在后面。详见 **`docs/YEARLY_IC_CHECKUP.md`**。
  另清一条口径：简报 `oos` 是 2023-01-03 **冷启动**重建仓（−2.28%），
  用全样本 `nav_curve.csv` 在 2023 处截取（持仓延续）是 **+1.81%**；起点在 2023 年首 20
  个交易日里挪动，超额在 +1.80% ~ +2.19%（极差 0.40%）。
- 2026-12-25 廿七期（市值中性化，检验「单一风格押注」猜测）：`build_strategy_from_pool.py` 新增
  `--neutralize-mv`（逐日横截面把打分对 `log(float_mkt_cap)` 做一元 OLS 取残差，加在打分之后、
  排序之前，20 条信号一视同仁），产物 `runtime/l2/strategy_run_mvneutral/`（不动 `strategy_run/`）。
  **结论：猜测被否掉，市值中性化让信号普遍变差** ——
  头部 `composite_icir_dedup` 全样本超额 **+4.52% → +2.87%**、样本外 **−2.28% → −3.49%**；
  20 条里 14 条变差（样本外 13 条）、6 条变好（`mo_log_mcap` 例外 +0.97%→+3.94%）。
  原因：**持仓根本不是小市值** —— 基线持仓流通市值分位均值 0.540（略偏大，2020 年 0.60），
  中性化后 0.482。真正错配的是 **波动率 0.345 / 换手率 0.385 / PB 0.413（2025 年最极端）**，
  而 2025 年全市场正是「高波动、高换手、高估值」跑赢（波动 Q5−Q1 差 2.6 个百分点/20 日）。
  → 下一步应做 **波动率/换手率/估值中性化**（面板有 `turnover_rate`，波动率用 20 日收益标准差），
  市值这条不用再花时间。护栏 2 条（残差与 log 市值相关≈0 / 缺市值列必须报错），
  `tests/test_strategy_from_pool.py` **10 passed**。详见 **`docs/MARKET_NEUTRALIZATION.md`**。
- 2026-12-25 廿八期（风格中性化四版：波动率/换手率/估值/四条一起）：把廿七期的市值中性化抽成通用
  `neutralize()`，新增 `--neutralize-by {mv,vol,turnover,value}`（可多个，逐日横截面联合 OLS 取残差；
  `--neutralize-mv` 保留＝`--neutralize-by mv`）。四条特征都用面板现有列算，**不补外部数据**：
  `mv`=log 流通市值、`vol`=20 日收益标准差、`turnover`=换手率横截面百分位、`value`=PB/PE/PS 百分位均值。
  产物 `runtime/l2/neutral_scan/{vol,turnover,value,vol_turnover_value_mv}/`（`strategy_brief.json`
  有 `neutralize_by` 字段），**正式 `strategy_run/` 未动**。
  **结论：2025 年确实是风格问题，但中性化只止血、不解毒**——头部信号 2025 年超额
  基线 −14.62% → 剔换手率 −6.16% / 剔波动率 −8.71% / **四条一起 −4.56%**；
  可样本外仍为负（最好四条一起 **−0.42%**，原 −2.28%；单剔波动率反而 −2.69%），
  训练段代价不小（2024 +19.47%→+10.11%）。持仓暴露核验：被剔特征分位从 0.35–0.44 回到 0.49–0.54
  （确实中立了）；剔一条会把重叠特征也推走（低波动与低换手高度重叠），故四条一起才把六列拉回 0.5。
  → 下一步＝**权重滚动重估**（廿六期就列出、至今未做），再不行才补新数据维度。
  `tests/test_strategy_from_pool.py` **12 passed**。详见 **`docs/STYLE_NEUTRALIZATION.md`**。
- 2026-12-25 廿九期（权重滚动重估三档窗口）：新增 `daily_ic_frame()`（每日横截面 RankIC，口径同
  `training_ic_table`）、`rolling_weights()`（每调仓日用最近 window 天、且**已等满 lag=stride 天**的 ICIR
  定权重，ICIR≤0 记 0、逐行归一）、`weighted_score_series()`（权重按日变的合成打分，预热期给 NaN
  **不回退等权**）；CLI `--rolling-weights --rolling-window --rolling-min-days`；产物落
  `runtime/l2/rolling_scan/{base,w126,w504}/`（多一份 `rolling_weights.csv`），**正式 `strategy_run/` 未动**。
  **结论：三档窗口全面不如冻结权重**——全样本/样本外超额 冻结 +4.52%/−2.28%、
  滚动 252 +3.65%/−3.62%、滚动 126 +1.34%/−6.06%、滚动 504 +2.93%/−5.87%；
  2025 年没被治好（冻结 −14.62%，滚动 252 更差 −18.74%，只有 504 日 −12.38%）→
  **「权重冻在训练段」不是 2025 年亏损主因，这条也猜错了**。窗口越短越差（追最近状态是噪音）。
  滚动 252 唯一亮点是 2026 年 −0.65%→+8.80%，代价是 2020/2021/2024 大幅变差。
  → 四条不用补数据的改法（市值中性化/风格中性化/四条一起/权重滚动）全部试完，没有一条能让样本外转正；
  最优仍是四条风格一起中性化 **−0.42%**；下一步只能补新数据维度（行业/北向/分析师预期）或换因子。
  `tests/test_strategy_from_pool.py` **15 passed**。详见 **`docs/ROLLING_WEIGHTS.md`**。
- 2026-12-25 三十期（**换因子**，样本外超额第一次转正）：新增 `scripts/select_pool_from_ic.py`
  （`--rule mixed|abs_ic|abs_t`，只读 `yearly_ic.csv` 的**训练期 2020–2022** 排名挑 `--top-n` 条，
  方向取训练期 IC 符号，自动剔除 `|window=` 扰动变体），输出结构同 `qualified_pool.json` 的池子 JSON，
  直接喂 `build_strategy_from_pool.py --pool ...`。产物 `runtime/l2/pool_scan/{pool_*.json,swap_run,run_by_abs_ic,run_by_abs_t,swap_run_neutral}`。
  **结论：新池（16 挑→去重 13）样本外 +0.57%（原池 −2.28%）——八轮以来第一次转正**；
  代价是全样本 +4.52%→+2.32%（新池 2020 年 −16.75%），2025 年仍亏（−16.64%，比原池更差）。
  `mixed` 与 `abs_ic` 名单完全一致（换排序键结论不变）；`abs_t` 更差（−4.22%）。
  与四条风格中性化**不能叠加**（新池+中性 −0.47%，中性已被新池吃进去）；新池成员高度集中在
  「低波动/低换手」一族的多个说法。**正式 `strategy_run/` 与 qfs `qualified_pool.json` 均未改**。
  `tests/test_select_pool_from_ic.py` 新增 6 条护栏 → 两文件 **22 passed**。详见 **`docs/POOL_SWAP.md`**。
- `std_status` **88 ok / 9 partial / 3 unmapped / 35 placeholder**。
- 2026-12-24 二十一期（第 ⑧ 环「拼成策略」）：`scripts/build_strategy_from_pool.py` 把合格因子池
  拼成 top50 多长组合并回测（10 日换仓、来回 3bp），产物落 `runtime/l2/strategy_run/`，
  qfs 看板新增「策略回测」页签。**先看 `docs/STRATEGY_FROM_POOL.md` 再引用数字**：
  `composite_validated_pool` 与唯一入池因子 `nret_20` 完全相同（池子只有 1 条）；
  v1 等权 `composite_pool` 全样本年化 2.85% / 超额 +1.15%、样本外超额 −1.18%；
  **v2 加了三套「先挑因子、再按权重合成」（权重只用训练期 ICIR 估）**：顶部信号换成
  `composite_icir_dedup`（ICIR 加权 + 横截面秩相关 ≥0.95 去重），全样本 5.41% / 超额 +2.68%、
  样本外超额 −1.41%。**结论：样本外都没有超额（v1 −1.18%、v2 −1.41%），别只拿全样本说事。**
  去重丢掉 `audit_book_to_price`（被 `mo_pb` 顶掉，秩相关 0.998）。
- `review_queue` open **28** 行 / 总 251（累计结案 223，规则 4 类：已定案 / 理由过时 / 疑似重复被否证 / 待补实证已兑现）。
- 期数进度：七期 C→F（EMA / TS_SLOPE+TS_RSQ / mo_turnover / gross_margin）、八期（direction_used）、
  九期（剩余 3 条 lex_* 与 `delta_gross_margin` 入八门 + 字段登记补录 + `MANUAL_FIELDS` 覆盖表 +
  4 条 `mo_*` 短语映射与入八门）、十期（`C_t/H_t/L_t/O_t/C_{t-1}` 记号入字段表 →
  `dw_candle_five_price_proxy` 八门实测与 `kplus_20` 逐项同值 ⇒ 重复得到验证器确认）、
  十一期（`gate_duplicate_scan` 常驻化 + 接入流水线）、十二→十四期（`review_queue` 规则 3/4 与报告口径修正）、
  十五期（`dup_scan --apply`：3 组重复落库 = 3 条 `reference_only` + `duplicate_of`；open 43→40）、
  十六期（`add_panel_roe_cols.py` 补 `roe`/`np_margin` → `mo_roe`/`mo_np_margin` 入八门，`batch_run_27`；open 40→36）、
  十七期（`mo_pe`/`mo_ps`/`mo_pcf` 按 TTM 口径入八门，`batch_run_28`；`mo_log_mcap` 仍缺口径：面板无总市值列；open 36→30）、
  十八期（`add_panel_mkt_cap_cols.py` 补 `total_share`/`mkt_cap` → `mo_log_mcap` 入八门，`batch_run_29`；open 30→28）。
  十九期（尝试补 `min_vol_std` 给 `dw_utd`：`add_panel_min_vol_std_cols.py` 用 baostock 5 分钟线求日内 `std(volume)`，只拿到 20/493 只缓存；并行分片互相踢登录 + 账号被 baostock 记为黑名单（`error_code=10001011`），面板已退回 32 列基线、不纳半成品列。**待 baostock 恢复后 `--no-write` 续跑即可**，缓存可断点续）。
  数据源实测（2026-12-24）：baostock `query_history_k_data_plus(frequency='5')` 可用但账号已被拉黑（`10001011`，并行分片诱发）；eastmoney `push2his` 带 `beg/end` 长区间反复 `RemoteDisconnected`（`lmt` 模式只回最近 1503 根 ≈ 2 周）；sina `stock_zh_a_minute(period='5')` 一次 2.9s 但 `datalen` 硬顶 **1970 根**（4000 起服务端返 `(null)`，≈2 个月，2026-10-28→）；腾讯 `http://ifzq.gtimg.cn/appstock/app/kline/mkline?param=sh600000,m5,<end>,320` 可用免登录（单次上限 320 根、`end` 可翻页），但 `end=20251231` 及更早**全 0 根** → 只有 2026-08 之后；`web3.ifzq.gtimg.cn` SSL 挂。→ 全历史 5 年 5 分钟线目前**无稳定免费源**，需等 baostock 解封或换付费源。

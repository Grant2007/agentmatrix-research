# 换因子：样本外超额第一次转正（2026-12-25 三十期）

## 起因

廿六~廿九期把「不改因子、只改组合」的路走完了：市值中性化、四条风格中性化、权重滚动重估，
**没有一条能让样本外超额转正**（最好的是四条风格一起中性化 −0.42%，原 −2.28%）。
于是按用户指示换因子。

## 换法（只用训练期挑，不看样本外）

新工具：`scripts/select_pool_from_ic.py`，输入是廿六期那份 `yearly_ic.csv`，输出一份
「结构同 `qualified_pool.json`」的池子 JSON，直接喂给 `build_strategy_from_pool.py --pool ...`。

| 规则 `--rule` | 排序键（都只用 2020–2022） |
|---|---|
| `mixed`（默认） | 训练期 \|IC\|/max + \|t\|/100，两者都看 |
| `abs_ic` | 只按训练期 \|IC\| |
| `abs_t` | 只按训练期 \|t\|（偏「IC 稳」而非「IC 大」） |

三条纪律（写进 docstring 和护栏测试）：

- **只读训练期（2020–2022）**；样本外一列都不参与挑选 —— 否则就是拿答案抄模型。
- **方向取训练期 IC 的符号**（正 → `positive`，负 → `negative`），与验证器 `direction_used` 同规则。
- 自动排除 `|window=` 扰动变体（那是参数扰动副本，不是独立因子）。

```bash
PY="C:/QuantResearch/agentmatrix-research/.venv/Scripts/python.exe"
$PY scripts/select_pool_from_ic.py --rule mixed          # -> runtime/l2/pool_scan/pool_mixed.json
$PY scripts/build_strategy_from_pool.py \
    --pool runtime/l2/pool_scan/pool_mixed.json \
    --out runtime/l2/pool_scan/swap_run
```

## 结果：样本外第一次转正，但全样本变差

头部口径不变（top50 多头、20 日换仓、来回 3bp、`composite_icir_dedup`）：

| 池 | 全样本年化超额 | **样本外** | 成员数 | 换手 |
|---|---|---|---|---|
| 原池（`qualified_pool` 15 条） | **+4.52%** | −2.28% | 14 | 0.758 |
| **新池 `mixed`（16 条挑出→去重剩 13）** | +2.32% | **+0.57%** | 13 | 0.543 |
| 新池 `abs_ic` | +2.32% | +0.57% | 13 | 0.543 |
| 新池 `abs_t` | −0.08% | −4.22% | 14 | 0.654 |

- **`mixed` 和 `abs_ic` 选出的名单完全一样、结果一分不差** → 不是「调打分公式」调出来的，
  换排序键（只看 |IC|）结论不变。
- 换 `abs_t`（偏「稳」）反而更差（−4.22%）→ 说明新池的收益来自「IC 大的方向」，不是「IC 稳的」。
- **代价要说清**：全样本从 +4.52% 掉到 +2.32%，因为新池 **2020 年 −16.75%**（原池 +5.01%）。
  新池里 `turnover_change` 训练期只有 2 年数据、`amplitude_20`/`ivol_60_mkt` 等都有 20/60 日窗口，
  2020 上半年还是预热+极端行情。样本外（2023–2026）逐年：+10.70% / +22.66% / −16.64% / −2.06%。

逐年对比（`mixed` vs 原池）：

| | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| 原池 | +5.01% | +6.98% | +9.46% | +3.63% | +19.47% | −14.62% | −0.65% |
| 新池 | **−16.75%** | +3.85% | +10.53% | **+10.70%** | +22.66% | −16.64% | −2.06% |

**2025 年还是亏（−16.64%，比原池更差一点）** —— 前四轮说的「2025 年是风格问题」成立，
但换池没能修掉它。

## 和中性的叠加：不能叠加，反而把改善吃掉

| 组合 | 全样本 | 样本外 |
|---|---|---|
| 原池 + 无中性化 | +4.52% | −2.28% |
| 原池 + 四条风格中性化（廿八期最优） | +4.56% | −0.42% |
| **新池 + 无中性化** | +2.32% | **+0.57%** |
| 新池 + 四条风格中性化 | +3.05% | −0.47% |

→ 新池已经把那部分风格暴露换掉了（新池成员多为低波动/低换手/估值类），再中性化等于二次回归、
把信号也削掉。**两个改善不叠加，取其一。**

## 新池的单因子表现（`composite_icir_dedup` 里权重高的）

| 因子 | 全样本超额 | 样本外超额 |
|---|---|---|
| `turnover_vol_60` | +9.31% | +4.61% |
| `turnover_change` | +8.77% | +0.38% |
| `amplitude_20` | +6.54% | +8.33% |
| `mo_turnover` | +6.38% | +5.24% |
| `ivol_60_mkt` | +5.40% | +6.15% |
| `audit_low_turnover` | +4.84% | +3.37% |
| `mo_volatility` | +4.52% | +4.79% |

被踢掉的（训练期排名靠后，不是去重踢的）：`mo_roe`（样本外 IC −1.36%）、`amihud_20`（−1.98%）、
`mo_pb`、`audit_book_to_price`、`lex_trend_strength`、`kdj`、`macd`、`wq_alpha3/13/44` 等 ——
**注意：踢掉不等于「变差」，是被训练期排名压下去的**。
新池方向**高度集中在「波动率/换手率越低越好」这一族**（`amplitude_20`、`ivol_60_mkt`、
`mo_volatility`、`lottery_max`、`turnover_20`…）—— 这是同一个风格的多个说法，不是真正的分散。

## 这个池子是什么、不是什么

- **不是**「八门全过」的合格池（那个仍是 `n=2`，没动）。
- 它是**策略候选库**：从 54 条有因子值的因子里、按训练期排名挑的 16 条。
  这 16 条**都跑过八门、0 条全过**（卡 `residual_ic` 14 条、`cost_adjusted_return` 14 条、
  `rank_ic` 4 条、`coverage` 2 条、`style_r2` 1 条）—— 所以「进因子库要过八门」这条门槛
  在这里是**已经跑过、没通过**，不是「还没验」。
- 照旧的两套视图并行：`qualified_pool.json`（八门全过）＋ 本文的 `pool_scan/pool_*.json`（策略候选）。

## 怎么复核

```bash
cd /c/QuantResearch/am-upstream
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest \
    tests/test_select_pool_from_ic.py tests/test_strategy_from_pool.py -q   # 22 passed
```

- 产物：`runtime/l2/pool_scan/{pool_mixed,pool_abs_ic,pool_abs_t}.json`、
  `swap_run/`、`run_by_abs_ic/`、`run_by_abs_t/`、`swap_run_neutral/`（都在 `.gitignore` 的 `runtime/l2/` 下）。
- 正式口径 `runtime/l2/strategy_run/` **未改**，仍是原池 15 条。**没有**把新池写进 qfs 的 `qualified_pool.json`。
- 护栏测试 `tests/test_select_pool_from_ic.py`（6 条）：扰动变体被排除、改样本外年份排名不变
  （证明只用训练期）、方向跟训练期 IC 符号、三种规则都不超 top_n、未知规则报错。

## 口径澄清：字典 ≠ 因子库

- 因子字典 141 条 = **宽松初抓**的候选池（含 83 条已判 rejected）。
- **「进因子库」= 过完八门**（`status=validated`）。这是既有门槛，不是待定规则。
- 当前过完八门的只有 **2 条**：`wq_alpha44`、`lex_trend_strength`。

### 只用这 2 条（全过八门）组策略会怎样

见 `runtime/l2/pool_scan/run_qualified_only/`（`pool_qualified.json`，n=2）：

| 池子 | 成员 | 全样本超额 | 样本外超额 | 2024 | 2025 | 夏普 | 最大回撤 |
|---|---|---|---|---|---|---|---|
| 只用八门全过 | 2 | **−1.12%** | **−0.99%** | +4.95% | −15.55% | 0.18 | 35.4% |
| 全过＋只差一道 | 14 | +4.52% | −2.28% | +19.47% | −14.62% | 0.42 | 29.7% |
| 三十期新池（训练期挑） | 13 | +2.32% | **+0.57%** | +22.66% | −16.64% | 0.33 | 26.3% |

→ 只剩 2 条**能跑，但组合的质量明显下降**（全样本转负、回撤变大）。这就是「严格按八门全过」
和「能组出像样策略」之间目前的落差 —— 不是没策略，是**通过率太低**。

## 下一步（三条路，按代价从低到高）

1. **提高八门通过率**（比换池更根本）：卡门集中在 `residual_ic`（39 条）、`cost_adjusted_return`（39 条）
   两道 —— 前者要求剔除风格后还留 50% 以上 IC，后者要求扣成本后年化为正。要看清是门槛定太严、
   还是我们这 54 条本身质量不够（`configs/validation_gates_h20.yaml`：`minimum_retention: 0.5`、
   `minimum_annualized: 0.0`）。
2. **把新池写进正式口径**：要动 `qfs/factor-db/exports/qualified_pool.json`；注意它承载的是「八门全过」
   语义，另立一个「策略候选池」出口更干净（别混用同一个文件）。正式池 n=2 保持不变。
3. **补新数据**（行业/北向/分析师预期）：解决「新池全是波动率族」这个集中度问题 —— 现在池子
   没有基本面之外的分散来源。字典里还有 3 条 `std_in_panel=true` 但没跑过八门的
   （`dw_utd`、`dw_momentum_volume_adjusted`、`hibor_6cebfdfe`）。

## 三十一期：`dw_rpv` 补跑（2026-12-25）

原来 4 条「能算但没跑」的里，只有 `dw_rpv` 只依赖面板 32 列（`dw_utd` 缺 `min_vol_std`、
`dw_momentum_volume_adjusted` 缺分钟行情、`hibor_6cebfdfe` 是择时非截面）。已补跑：

- 新增 `SPECS["dw_rpv"]`：`ZSCORE(CORR(CLOSE-OPEN, TURNOVER, 20)) - ZSCORE(CORR(OPEN-PREV_CLOSE, DELAY(TURNOVER,1), 20))`
  （原文 `intraday_turnover = turnover - call_auction_turnover`，面板无该列 → 集合竞价按 0；外层 `neutralize_mv` 未做，同 `dw_gtr`/`dw_utd`）
- 新配置 `configs/validation_gates_h20_rpv.yaml`：`train_start` 挪到 **2020-02-03**（20 日滚动相关最早只能从此日起算）
- 结果 `batch_run_33_rpv`：**8 门过 7 门、0 全过**，只卡 `cost_adjusted_return`（净年化 −5.52%）；
  `rank_ic` 0.0213（t=5.03）、`retention` 91.2%、`coverage` 99.5%
- 字典回写：`validation_runs_h20` 同步，正式口径**三批 54 → 55 条**；`qualified_pool.json` 的
  `near_pass` 13 → 14 条。`OFFICIAL_CONFIGS` 与护栏测试 `tests/test_gate_batch_selection.py` 一并更新（qfs 30 passed）。


# 流水线质量体检快照（自动生成，勿手改）

## A 面板完整度

- 形状 483,903 行 × 32 列；代码 493 只；日期 1615 天（2020-01-02 → 2026-08-31）
- 每只交易日数：中位 1013，最少 36；不足 1000 天的 241 只
- 样本内缺口 **25503** 行（5.0%），有缺口的股票 95 只 → 停牌日是被整行删掉的，不是 is_suspended 标记
- 断档后首发行 109 行，其中 |日收益|>20% 的 **34** 行（全表 |日收益|>20% 共 83 行，正常行 99 分位 0.0823）→ 停牌跨期被当成一天，污染 IC/回测收益
- 每年横截面只数：{2020: 347, 2021: 353, 2022: 343, 2023: 323, 2024: 328, 2025: 320, 2026: 319}

| 列 | 缺失率 |
|---|---|
| `close` | 0.0000% |
| `volume` | 0.0000% |
| `total_turnover` | 0.0000% |
| `turnover_rate` | 0.0000% |
| `float_mkt_cap` | 0.0000% |
| `mkt_cap` | 0.0000% |
| `pe_ttm` | 0.0000% |
| `pb` | 0.0000% |
| `ps_ttm` | 0.0000% |
| `pcf_ttm` | 0.0000% |
| `eps_q` | 1.2517% |
| `sue` | 9.2990% |
| `gross_margin` | 21.2774% |
| `roe` | 5.9297% |
| `np_margin` | 5.8931% |
| `index_return` | 0.0000% |

- `is_suspended` 为 True 的仅 **1** 行（占 0.0002%） → 停牌日不在表内（整行缺失），这个标记基本没被用到
- `is_st` 为 True 仅 **57** 行 → ST 无法作为可交易性过滤
- 涨跌停档位按代码前缀区分（主板 1.10 / 创业板·科创板 1.20）实测`mode`匹配：不一致前缀 无 → 之前「一刀切 10%」的说法不成立；仍缺 SZ302（注册制新股前 5 日无涨跌停）与 ST 5% 档

## B 市值口径失真（size 风格）

- `circulation_a`（流通股本）> `total_share`（总股本）的占比 **83.0%** —— 流通股不可能大于总股本，说明 `circulation_a` 是「成交量 ÷ 3% 换手」反推的代理值
- 逐日秩相关：size 用的量 vs 真实总市值 = **0.114**；`mkt_cap` vs 真实总市值 = **0.821**
- 含义：`style_r2` / `residual_ic` 用 `close×circulation_a` 当 size 控制变量，而 close 是后复权价（复权因子 3~180 倍）→ 这个「size」更像「股价×代理股本」，对真实大小盘的排序分辨率只有 0.11（相关）

## C 训练段方向 vs 样本外符号

- 因子数 56；训练段符号 == 样本外原始符号 **43/56（76.8%）**
- 符号翻转 13 条（这些是「样本外反向」，靠样本外数据活不了）
- 状态分布 {'rejected': 54, 'validated': 2}

| 因子 | 训练IC | 样本外原始IC | t(已乘方向) | 失败门 |
|---|---|---|---|---|
| `amihud_20` | +0.0159 | -0.0154 | -3.35 | cost_adjusted_return |
| `delta_gross_margin` | -0.0139 | +0.0127 | -4.18 | coverage,rank_ic,cost_adjusted_return |
| `lex_range_position` | -0.0003 | +0.0014 | -0.21 | rank_ic,residual_ic,cost_adjusted_return |
| `lex_relative_volume` | -0.0059 | +0.0029 | -0.64 | rank_ic,residual_ic |
| `lex_updown_balance` | -0.0256 | +0.0127 | -2.12 | cost_adjusted_return,dd_vol_ratio |
| `lex_volume_trend` | +0.0004 | -0.0076 | -1.63 | rank_ic,cost_adjusted_return,parameter_perturbation |
| `mo_mom_12m` | -0.0191 | +0.0301 | -3.45 | coverage,style_r2,residual_ic,cost_adjusted_return |
| `mo_mom_6m` | -0.0242 | +0.0073 | -0.85 | rank_ic,residual_ic,cost_adjusted_return |
| `mo_np_margin` | -0.0107 | +0.0105 | -2.45 | residual_ic,cost_adjusted_return |
| `mom_24_1` | -0.0201 | +0.0471 | -5.61 | coverage,cost_adjusted_return |
| `nret_20` | -0.0037 | +0.0139 | -2.97 | cost_adjusted_return,dd_vol_ratio |
| `plus_20` | -0.0254 | +0.0036 | -0.52 | rank_ic,cost_adjusted_return |
| `shadow_ratio_20` | -0.0105 | +0.0131 | -1.92 | residual_ic,cost_adjusted_return |

## D t 值虚高（重叠前向收益）

| 因子 | 日均IC | t_naive | t_NW(10) | t_不重叠 | naive/NW |
|---|---|---|---|---|---|
| `amplitude_20` | -0.0683 | -7.43 | -2.79 | -2.36 | 2.66x |
| `ivol_60_mkt` | -0.0695 | -8.35 | -3.11 | -2.73 | 2.68x |
| `lex_trend_strength` | +0.0086 | +2.23 | +1.02 | +0.50 | 2.18x |
| `mo_pb` | -0.0529 | -6.35 | -2.46 | -1.91 | 2.59x |
| `turnover_20` | -0.0487 | -5.21 | -1.95 | -1.61 | 2.67x |

- 虚高倍数中位 **2.66x** → 门槛 `|t|>=1.65` 实际要求 naive t ≈ **4.4**；按此复核，56 条里 naive|t|>=3.6 的只有 28 条

## E 收益结构与效率

- `gross_annualized <= 0` 的 **38/56**（68%）→ 只靠降换手/降成本救不回来
- gross>0 但 net<=0（真被成本吃掉的）仅 2 条
- `gate_inputs/factor_values.parquet` = 494.3 MB（含扰动变体共 140 个 factor_name，sidecar 只登记 48 个）
- 验证缓存目录存在=False —— 该缓存只在 rqdata provider 分支生效；本地面板（`local_panel_parquet`）每次都是全量重读，所以本地跑批没有缓存加速

### E2 重复因子（同公式换名，白占名额）

- 56 条里有 **4 条**是重复（2 组）：
  - dw_candle_five_price_proxy / kplus_20
  - mo_turnover / turnover_20
  → 同一公式进了多条记录，八门名额被浪费；入库前应有公式级去重

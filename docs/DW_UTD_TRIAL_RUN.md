# `dw_utd` 近端试跑记录（方案三，2026-12-24）

> 结论先说：**近端试跑结果为「未过关」（rejected）**，失败在成本门与回撤波动比门。
> 这是**近端窗口初步试跑**，不是正式八门结论 —— 正式 48 条仍以 `batch_run_29` 为准，字典里的 `gate_validation` 没动。

## 1. 为什么走这条路

`dw_utd`（换手率分布均匀度，东吴证券）是 52 条 `std_in_panel` 里唯一「公式完整、只缺分钟成交量」的因子。
四个免费源都拿不到 2020 年起的 5 分钟全历史（baostock 账号黑名单 / 东财长区间断连 / 新浪硬顶 1970 根 /
腾讯只有近端），所以先用**能拿到的那段**跑一次，给出量级判断。

## 2. 数据源与口径

| 项 | 值 |
|---|---|
| 源 | 腾讯 `http://ifzq.gtimg.cn/appstock/app/kline/mkline?param=<sym>,m5,<end>,320`（免登录） |
| 翻页 | `end` 必须用 **13 位 `YYYYMMDDHHMM`**（8 位日期会返回 0 根）；单页 320 根 |
| 覆盖 | 2026-06-24 → 2026-08-31，**49 个交易日**；面板末日窗口内 319 只中拿到 318 只（`SZ002459` 返回空） |
| 降级一 | 论文写 **1 分钟**线，这里用 **5 分钟**线（免费源最细） |
| 降级二 | 只有近端 49 天，**不是全历史** |
| 单位 | 腾讯 `vol` 单位是「手」，面板 `volume` 是「股」；UTD 用 `std/mean` 比值，**常数倍会约掉**，不影响 |
| 过滤 | 只保留当日 bar 数 == 48 的交易日（半日/截断日 std 偏小） |

抓取脚本：`scripts/add_panel_min_vol_std_tx_cols.py`（缓存 `runtime/l2_real/tx_min5/<code>.csv`，可断点续跑）。

## 3. 因子写法（不改公式，只提公因数）

字典原文：

```
UTD = neutralize_mv( std_20d(TurnVol) / mean_20d(TurnVol) )
TurnVol_daily = std( 分钟volume / circulation_a )
```

`circulation_a` 日内是常数 → `std(分钟vol / circ) = std(分钟vol) / circ`，于是每天只要一个数 `min_vol_std`：

```
dw_utd = STD(MIN_VOL_STD / CIRCULATION_A, 20) / MEAN(MIN_VOL_STD / CIRCULATION_A, 20)
```

外层 `neutralize_mv` 依旧没做（面板无行业列），与 `dw_gtr` 同一处理，已写进 `value_definition`。

## 4. 试跑配置（只改日期，门槛一字未动）

`configs/validation_gates_utd_trial.yaml` = 正式配置的副本，只把 `split` 改到因子值实际覆盖区间：

| | train | oos |
|---|---|---|
| 正式 | 2020-01-02 → 2022-12-31 | 2023-01-01 → 2026-08-31 |
| 试点 | 2026-07-15 → 2026-08-07 | 2026-08-10 → 2026-08-28 |

八门顺序、所有阈值（覆盖率 0.95 / IC 0.01 与 t 1.65 / 风格 R² 0.80 / 残差保真 0.50 /
净年化 > 0 / 回撤波动比 ≤ 3.0 / 扰动同号）**完全照抄正式配置**。

## 5. 逐门结果（`runtime/l2/utd_trial/batch_summary.csv`）

| 门 | 实测 | 判定 |
|---|---|---|
| coverage | 日均 0.9967 | ✅ |
| rank_ic | mean −0.1841、t −28.93、**仅 5 个观测日** | ✅（门看绝对值） |
| oos_seal | train 2026-07-15→08-07，oos 2026-08-10→08-28 | ✅ |
| style_r2 | 0.0821 | ✅ |
| residual_ic | 残差 IC −0.0979，保真度 0.532 | ✅ |
| cost_adjusted_return | **净年化 −0.3889** | ❌ |
| dd_vol_ratio | **null（算不出）** | ❌ |
| parameter_perturbation | 0.8×→−0.1902、1.2×→−0.1970，同号 | ✅ |

净年化为负主要因为**月频因子在 15 天样本外里被按 10 天步长调仓、成本吃掉**，
`dd_vol_ratio` 需要的最小观测数在 15 天样本外凑不出来 → 记 null 判未过。

**方向提示（值得注意）**：训练段 IC 是 +0.1107（验证器因此取 direction=+1），样本外变成 −0.1841 —— 符号翻转。
字典声明方向是 negative。在这么短的窗口里符号翻转属于噪声，但也说明**不要拿这次数字当结论**。

## 6. 复现命令

```bash
cd C:\QuantResearch\am-upstream
PY="C:/QuantResearch/agentmatrix-research/.venv/Scripts/python.exe"

# ① 抓 5 分钟线 -> 试点面板（33 列，正式面板不动）
$PY scripts/add_panel_min_vol_std_tx_cols.py --out runtime/l2/validation_panel_utd.parquet --workers 8
# ② 给试点面板补 sidecar（列数/行数/sha + min_vol_std 来源）
#    见本文件 §2 口径，sidecar 里 field_provenance.min_vol_std 已写明 5 分钟/近端窗口
# ③ 只生成 dw_utd 的八门输入
$PY scripts/build_gate_inputs_from_panel.py --panel runtime/l2/validation_panel_utd.parquet \
  --out runtime/l2/gate_inputs_utd --only dw_utd
# ④ 跑八门（试点配置）
$PY -m research_core.factor_lab.cli validate-batch \
  --candidates runtime/l2/gate_inputs_utd/candidates.csv \
  --config configs/validation_gates_utd_trial.yaml \
  --panel-file runtime/l2/validation_panel_utd.parquet \
  --factor-file runtime/l2/gate_inputs_utd/factor_values.parquet \
  --segment oos --output-dir runtime/l2/utd_trial
```

## 7. 什么情况下这次结果该被推翻

1. **baostock 解封**（找管理员）→ `--no-write` 续跑补齐 2020-01 起全历史，用正式配置重跑八门，覆盖本次结论。
2. 换付费/机构 5 分钟源 → 同上，直接跑正式口径。
3. 本次结果**只用于看量级**（IC 量级 −0.18、成本门为负），**不得写入 `factor_dict.json` 的 `gate_validation`**，
   也不进「合格因子池」—— 那条仍只有 `nret_20`。

## 8. 本轮没做的（明确边界）

- `dw_momentum_volume_adjusted`：缺的是**分钟行情 + `calc_expr` 原文被截断**（`am_tr_..._ret`），回原文前不硬算。
- `dw_rpv`：要集合竞价换手率，腾讯 ifzq 5 分钟线不含集合竞价那根 → 换个源才行。
- `hibor_6cebfdfe`：指数择时策略，不是横截面因子，需先定截面口径。
- `pytdx`（通达信协议）：带本机代理能装上了，但连上 4 台行情服务器**全部返回 0 根 K 线**，暂不可用。

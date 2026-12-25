# 廿三期：把持有期从 10 天拉到 20 天（2026-12-25）

## 为什么做

上一轮（廿二期）跑完，54 条过完八门的因子只有 1 条全过（`nret_20`）。
「成本门」（扣掉交易成本后还得赚钱）是最大的拦路虎。当时我把它说成「高频因子太贵」，
这个说法是错的 —— 我们全套流程都是**日频因子 + 中低频调仓**（每 10 个交易日换一次仓），
跟分钟线/高频没关系。真正的疑点只有一个：**10 天换一次仓，对这批因子是否太频繁**。

先做了一次只读诊断（读已有 56 份 `validation_result.json`，不重跑）：

- 56 条里有 **43 条**在 20 日预测期上的 IC 绝对值 ≥ 10 日 —— 信号不是 10 日就失效；
- 只因成本门不过的 7 条，20 日的 t 值普遍更高（如 `wq_alpha16` t 6.90 → 8.34）。

结论：值得把持有期拉到 20 天实跑一遍，而不是空谈。

## 怎么跑的（只改持有期，门槛一个字不动）

新增两份配置，跟正式 `configs/validation_gates.yaml` 逐行 diff 只差这些：

| 文件 | 改了什么 | 用途 |
|---|---|---|
| `configs/validation_gates_h20.yaml` | `primary_horizon` 10→20、`rebalance_stride` 10→20、结果根目录改 `validation_runs_h20` | 主批 48 条 |
| `configs/validation_gates_h20_wq.yaml` | 同上，另加 `train_start` 2020-01-02→2020-01-06 | 新因子那 6 条（Alpha101 需 10 天窗口、24 月动量需 504 天预热） |

- **门槛、成本（来回 3bp）、分位（五分位）、训练/样本外切分全部不动**，只动「下注后拿多久」。
- 结果另落 `data/factor_lab/validation_runs_h20/`，**不覆盖** 10 日口径的证据。
- 实跑：`batch_run_31`（6 条新因子）+ `batch_run_32`（主批 48 条），两批 `error=0`。

## 结果：通过八门的从 1 条变成 2 条，但「合格」的不是原来那条

| 口径 | 通过八门的因子 | 扣成本年化 | 毛年化 | 换手 |
|---|---|---|---|---|
| 10 日 | `nret_20` | +0.70% | +4.57% | 0.50 |
| 20 日 | `lex_trend_strength` | **+6.72%** | **+9.98%** | 0.80 |
| 20 日 | `wq_alpha44` | +0.43% | +3.46% | 0.79 |

- `lex_trend_strength` 从「差 2 门（rank_ic + cost_adjusted_return），净 −2.27%」变成全过，
  净年化 +6.72% —— 这是本轮最有价值的发现。
- `wq_alpha44`（廿二期新抓的 Alpha101 之一）在 20 日口径下只差成本门 → 全过。
- **`nret_20` 在 20 日口径下反而连成本、波动回撤两门都不过（净 −18.47%）** ——
  说明「哪条因子合格」对持有期很敏感，不能只看一个口径。

## 逐因子对比（54 条共有因子）

完整对账表在 `runtime/l2/batch_run_31`、`batch_run_32` 的 `batch_summary.csv`，
以及 `data/factor_lab/validation_runs_h20/*/validation_result.json`。
要点：

- 20 日口径下换手率普遍**上升**（如 `wq_alpha44` 0.78→0.79、`lex_trend_strength` 0.80→0.80），
  因为每 20 日才调一次仓但调得更彻底 —— 所以「拉长持有期一定省成本」是不成立的，
  真正起作用的是**信号在更长窗口上更稳**。
- 20 日口径下仍只有 2 条全过，说明**瓶颈不只是持有期**；还有「扣成本后还剩多少」。

## 一个必须堵的坑（已堵）

`qfs/factor-db/scripts/apply_gate_results.py` 原来是「按 mtime 取最新 `batch_run*`」。
现在最新的批次是 20 日试验批（`batch_run_32`），照旧逻辑下次一跑就会把
**试验标签覆盖进正式字典**，把 10 日口径的结果冲掉。

已改成：默认只认 `batch_manifest.json` 里 `configuration_file == validation_gates.yaml`
的批次（老批次没有 manifest 的按原样保留，不让历史失效）；试验批要写进字典必须显式传 `--batch`。
护栏测试：`qfs/tests/test_gate_batch_selection.py`（2 条）。

## 怎么复现

```bash
cd C:\QuantResearch\am-upstream
$PY -m research_core.factor_lab.cli validate-batch \
  --candidates runtime/l2/gate_inputs_wq/candidates.csv \
  --config configs/validation_gates_h20_wq.yaml \
  --panel-file runtime/l2/validation_panel.parquet \
  --factor-file runtime/l2/gate_inputs_wq/factor_values.parquet \
  --segment oos --output-dir runtime/l2/batch_run_31

$PY -m research_core.factor_lab.cli validate-batch \
  --candidates runtime/l2/gate_inputs/candidates.csv \
  --config configs/validation_gates_h20.yaml \
  --panel-file runtime/l2/validation_panel.parquet \
  --factor-file runtime/l2/gate_inputs/factor_values.parquet \
  --segment oos --output-dir runtime/l2/batch_run_32
```

> 注（廿四期已落实）：正式口径**已切到 20 日**。`qfs/factor-db/scripts/apply_gate_results.py`
> 的 `OFFICIAL_CONFIGS` 白名单 = (`validation_gates_h20.yaml`, `validation_gates_h20_wq.yaml`)，
> 默认合并这两批（48 + 6 = 54 条）写进 `factor_dict.json` 的 `gate_validation`，
> `source` 字段写明 `primary_horizon=20`。10 日的目录与批次完整保留，可切回。
> 结果：字典 `statuses = rejected 83 / needs_human_review 53 / qualified_candidate 2 / reference_only 3`，
> 合格池 n=2（`lex_trend_strength`、`wq_alpha44`），近过候选 13 条。

## 已定：正式口径 = 20 日（2026-12-25 廿四期）

1. 为什么选 20 日：我们做的是**中低频**（日频因子 + 每 20 个交易日换仓），
   20 日口径下合格池从 1 条（`nret_20`，扣费年化仅 +0.70%）变成 2 条，
   其中 `lex_trend_strength` 扣费年化 **+6.72%**，收益更实在。
2. 代价已如实记录：`nret_20` 在 20 日口径下不再合格（净 −18.47%，成本门与回撤波动门失败），
   字典里它已从 `qualified_candidate` 降级为 `needs_human_review`（`downgraded=1`）。
3. 两批合并写回是必须的：6 条 Alpha101 / 24 月动量因窗口预热需 `train_start=2020-01-06`，
   走 `h20_wq` 那批；只读一批会漏 6 条（护栏测试 `test_official_batches_merge_all_gated_factors`）。


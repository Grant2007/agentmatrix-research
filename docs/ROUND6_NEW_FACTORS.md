# 廿二期：抓 6 条新因子补位（2026-12-24）

## 为什么做

库存里 4 条没通过八门（8 道验证关）的因子 —— `dw_rpv`、`dw_utd`、
`dw_momentum_volume_adjusted`、`hibor_6cebfdfe` —— 全是我们自己复现/自己抓的，
跟老师的原始材料无关。既然这批不行，就换新的。

## 换的是哪 6 条、从哪来

全部来自**已经在库里的外部因子库** `qfs/factor-db/data/raw/external/catalog_dictionary_1125.csv`
（1125 条公开因子），筛选条件三条：① 不在我们字典里；② 只用现有 32 列真值面板就能算；
③ 与现有 135 条**不同族**（都是「量价秩相关」族，原有 `lex_*` / `inter_*` 都不做 rank-corr）。
**零新数据、零新面板列。**

| 我方名字 | 来源 | 方向 | 实测 Rank IC | t 值 | 扣成本年化 | 失败门 |
|---|---|---|---|---|---|---|
| `wq_alpha3` | WorldQuant Alpha#3 | 负向 | 0.01935 | 6.53 | −5.98% | 只差成本门 |
| `wq_alpha13` | WorldQuant Alpha#13 | 负向 | 0.02033 | 6.18 | −6.63% | 只差成本门 |
| `wq_alpha16` | WorldQuant Alpha#16 | 负向 | 0.02228 | 6.90 | −4.62% | 只差成本门 |
| `wq_alpha44` | WorldQuant Alpha#44 | 负向 | 0.01913 | 5.34 | −3.15% | 只差成本门 |
| `wq_alpha15` | WorldQuant Alpha#15 | 负向 | 0.00369 | 1.48 | −11.20% | coverage / rank_ic / 成本 / dd_vol_ratio / 扰动 |
| `mom_24_1` | 国信 24 个月动量（跳 1 月） | 正向 | −0.04710 | −5.61 | −16.07% | coverage / 成本 |

八门结论：**6 条全部 `rejected`，但其中 4 条只差「扣完成本还赚钱」这一关**，其余 7 道门
（覆盖率、IC 显著性、训练/样本外不偷看、风格暴露、留存度、参数扰动、多重检验）全过。
IC 显著（t 5.3–6.9）却扣成本亏，说明**信号是真的、换手太贵**——这是这批因子唯一的死因。

## 怎么跑出来的（可复现）

```bash
cd C:\QuantResearch\am-upstream
PY="C:/QuantResearch/agentmatrix-research/.venv/Scripts/python.exe"

# ① 只算这 6 条的因子值（不重算全池）
$PY scripts/build_gate_inputs_from_panel.py \
  --only wq_alpha3,wq_alpha13,wq_alpha15,wq_alpha16,wq_alpha44,mom_24_1 \
  --out runtime/l2/gate_inputs_wq

# ② 八门（用独立配置，只把 train_start 从 2020-01-02 挪到 2020-01-06）
$PY -m research_core.factor_lab.cli validate-batch \
  --candidates runtime/l2/gate_inputs_wq/candidates.csv \
  --config configs/validation_gates_wq_trial.yaml \
  --panel-file runtime/l2/validation_panel.parquet \
  --factor-file runtime/l2/gate_inputs_wq/factor_values.parquet \
  --segment oos --output-dir runtime/l2/batch_run_30
```

## 两个必须知道的坑

1. **`train_start` 少 2 天**：新因子都有 ≥10 天的滚动窗口，`mom_24_1` 还要 504 天预热，
   所以文件最早只能从 2020-01-06 起有值；原配置要求覆盖 2020-01-02 会直接报
   「precomputed factor file does not cover the frozen train..oos range」。
   处理同 `dw_utd` 试点：另建 `configs/validation_gates_wq_trial.yaml`，**只改日期、门槛一字不动**。
2. **`CORR`/`COV` 会算出 ±inf**：窗口内自变量恒定（比如停牌日）时除零。
   八门 loader 只收有限值（报 `value contains a non-finite value`），
   已在 `build_gate_inputs_from_panel.py` 的 `_series()` 里统一把 ±inf 归为缺失（NaN）。
   这是本轮对正式路径的**唯一改动**，对已有 48 条有值序列无影响（它们没有 inf）。

## 写回字典做了什么

`qfs/factor-db` 侧：

```bash
$PY scripts/round6_wq_records.py                       # 生成 6 条标准记录（来源/公式/自报指标）
$PY ../scripts/add_dict_factors.py --factors data/raw/round6_wq_records.json \
    --dict ../factor_dict.json --src-type 公开因子库
$PY ../scripts/normalize_calc_expr.py --apply          # 标化（6 条全 ok / in_panel）
$PY scripts/apply_gate_results.py --batch .../batch_run_30/batch_summary.csv --apply
$PY scripts/pipeline.py                                # score -> review_clean -> freeze -> export
```

字典 135 → **141** 条；`std_in_panel` 52 → **58**；`gate_validation` 48 → **54**；
评审队列 open 34 → 28（6 条「理由说缺实证但八门已跑」的自动结案）；
`qualified_pool` 仍只有 `nret_20` 1 条入池，**候补从 7 条变 11 条**（新进 4 条：alpha16/3/13/44）。

"""三十期换因子：按**训练期**逐年 RankIC 排名挑一批新因子进池。

纪律：只读训练期（默认 2020–2022）的年份，样本外一列都不看 —— 否则就是拿答案抄模型。
方向同样取训练期 IC 的符号（与验证器 `direction_used` 同规则：正 IC → positive）。

输入：`runtime/l2/yearly_ic/yearly_ic.csv`（factor, year, mean_ic, t_stat, days）
输出：`runtime/l2/pool_scan/pool_<rule>.json`（结构同 `qualified_pool.json`，直接喂给
      `scripts/build_strategy_from_pool.py --pool ...`）

三种挑选规则（都用同一份训练期表，只排序键不同）：
  mixed   训练期 |IC|/max(|IC|) + |t|/100（默认；两者都看）
  abs_ic  只按训练期 |IC| 排
  abs_t   只按训练期 |t| 排（偏「IC 稳」而不是「IC 大」，会把高换手的 Alpha101 捞回来）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IC = REPO_ROOT / "runtime" / "l2" / "yearly_ic" / "yearly_ic.csv"
DEFAULT_OUT = REPO_ROOT / "runtime" / "l2" / "pool_scan"
TRAIN_YEARS = (2020, 2021, 2022)
TOP_N = 16


def train_table(yearly_ic: pd.DataFrame, train_years: tuple[int, ...] = TRAIN_YEARS) -> pd.DataFrame:
    """逐因子在训练期的平均 RankIC / 平均 t（去掉 `|window=` 扰动变体）。"""
    frame = yearly_ic.copy()
    frame["factor"] = frame["factor"].astype(str)
    frame = frame.loc[~frame["factor"].str.contains("|", regex=False)]
    train = frame.loc[frame["year"].isin(list(train_years))]
    if train.empty:
        raise ValueError(f"no rows in train years {train_years}")
    return (
        train.groupby("factor")
        .agg(train_ic=("mean_ic", "mean"), train_t=("t_stat", "mean"), years=("year", "nunique"))
        .reset_index()
    )


def rank_factors(
    yearly_ic: pd.DataFrame,
    *,
    train_years: tuple[int, ...] = TRAIN_YEARS,
    top_n: int = TOP_N,
    rule: str = "mixed",
) -> list[dict]:
    """返回按训练期排名排好的池子条目（结构同 qualified_pool.json 的 entries 元素）。"""
    agg = train_table(yearly_ic, train_years)
    if rule == "abs_ic":
        agg["_key"] = agg["train_ic"].abs()
    elif rule == "abs_t":
        agg["_key"] = agg["train_t"].abs()
    elif rule == "mixed":
        scale = float(agg["train_ic"].abs().max()) or 1.0
        agg["_key"] = agg["train_ic"].abs() / scale + agg["train_t"].abs() / 100.0
    else:
        raise ValueError(f"unknown rule {rule!r}")
    agg = agg.sort_values(["_key", "factor"], ascending=[False, True]).head(top_n)

    return [
        {
            "name": row.factor,
            "category": "",
            "frequency": "日频",
            "std_formula": "",
            "std_fields": [],
            "direction_used": "positive" if row.train_ic >= 0 else "negative",
            "direction_declared": None,
            "rank_ic_mean": None,
            "rank_ic_t": None,
            "net_annualized": None,
            "style_r2": None,
            "retention": None,
            "coverage": None,
            "train_rank_ic": float(row.train_ic),
            "train_t_stat": float(row.train_t),
            "failed_gates": [],
            "frozen_version": f"round30_swap_{rule}",
            "record_sha256": None,
            "frozen_file": None,
            "score_final": None,
            "source_title": "三十期换因子（训练期排名选入）",
            "source_url": None,
        }
        for row in agg.itertuples()
    ]


def write_pool(entries: list[dict], dest: Path, rule: str) -> None:
    payload = {
        "rule": (
            f"三十期换因子 pick={rule}: 仅训练期({TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]})排名挑 "
            f"{len(entries)} 条，方向取训练期符号；样本外只用于评估"
        ),
        "n": len(entries),
        "entries": entries,
        "near_pass": [],
        "n_near_pass": 0,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ic", default=str(DEFAULT_IC))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--rule", default="mixed", choices=["mixed", "abs_ic", "abs_t"])
    parser.add_argument("--top-n", type=int, default=TOP_N)
    args = parser.parse_args()

    table = pd.read_csv(args.ic)
    entries = rank_factors(table, top_n=args.top_n, rule=args.rule)
    dest = Path(args.out_dir) / f"pool_{args.rule}.json"
    write_pool(entries, dest, args.rule)
    print(f"rule={args.rule} n={len(entries)} -> {dest}")
    print("names:", ", ".join(e["name"] for e in entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""三十期换因子：`scripts/select_pool_from_ic.py` 的护栏测试。

锁住三件事（防「拿样本外抄答案」这类错）：

1. **训练期必须能改、且默认只用 2020–2022**：换 train_years 会改变排名，看样本外不能再影响挑选；
2. 选出的池子方向取训练期 IC 符号（正 → positive / 负 → negative）；
3. 三种规则（mixed / abs_ic / abs_t）都返回不超过 top_n 条，且 `|window=` 扰动变体不混进池子。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.select_pool_from_ic import rank_factors, train_table


def make_yearly_ic() -> pd.DataFrame:
    rows = []
    for year in range(2020, 2027):
        rows.append({"factor": "good_one", "year": year, "mean_ic": 0.05, "t_stat": 5.0, "days": 240})
        rows.append({"factor": "bad_one", "year": year, "mean_ic": -0.03, "t_stat": -3.0, "days": 240})
        rows.append({"factor": "weak_one", "year": year, "mean_ic": 0.001, "t_stat": 0.2, "days": 240})
        # 扰动变体：同一因子的窗口变体，必须被排除
        rows.append(
            {"factor": "good_one|window=16", "year": year, "mean_ic": 0.9, "t_stat": 9.0, "days": 240}
        )
    return pd.DataFrame(rows)


def test_train_table_drops_perturbed_variants() -> None:
    table = train_table(make_yearly_ic())
    assert set(table["factor"]) == {"good_one", "bad_one", "weak_one"}
    assert "good_one|window=16" not in set(table["factor"])


def test_rank_factors_uses_train_years_only() -> None:
    """把样本外年份改成天差地别，排名不许变（说明只读 2020-2022）。"""
    ic = make_yearly_ic()
    first = rank_factors(ic, top_n=2, rule="mixed")
    assert [e["name"] for e in first] == ["good_one", "bad_one"]

    flipped = ic.copy()
    oos = flipped["year"] >= 2023
    flipped.loc[oos, "mean_ic"] = -flipped.loc[oos, "mean_ic"] * 100
    flipped.loc[oos, "t_stat"] = -flipped.loc[oos, "t_stat"] * 100
    second = rank_factors(flipped, top_n=2, rule="mixed")
    assert [e["name"] for e in second] == [e["name"] for e in first]


def test_direction_follows_train_ic_sign() -> None:
    entries = rank_factors(make_yearly_ic(), top_n=2, rule="mixed")
    by_name = {e["name"]: e for e in entries}
    assert by_name["good_one"]["direction_used"] == "positive"
    assert by_name["bad_one"]["direction_used"] == "negative"


@pytest.mark.parametrize("rule", ["mixed", "abs_ic", "abs_t"])
def test_all_rules_respect_top_n(rule: str) -> None:
    entries = rank_factors(make_yearly_ic(), top_n=2, rule=rule)
    assert len(entries) <= 2
    assert all("|" not in entry["name"] for entry in entries)
    assert all(np.isfinite(entry["train_rank_ic"]) for entry in entries)


def test_unknown_rule_raises() -> None:
    with pytest.raises(ValueError):
        rank_factors(make_yearly_ic(), top_n=2, rule="nope")

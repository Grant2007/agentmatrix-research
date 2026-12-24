"""第 ⑧ 环（策略构建）引擎的护栏测试。

`scripts/build_strategy_from_pool.py` 把「合格因子池」里的因子值拼成 top-N 等权多头组合并回测。
这里用合成面板（10 只 × 2018 全年，绝不当作因子有效性证据）跑通整条 run()，锁住四件事：

1. 池子里每条因子 + 两个合成信号（validated 池 / 全池）都出结果，行数不为 0；
2. 方向取自验证器实跑的 `direction_used`（同一个因子标 negative 会真的翻过来）；
3. **不偷看未来**：调仓日选出的名单，第二个交易日起才产生收益（第一个净值日 > 第一个持仓日）；
4. 收成本后 ≤ 不收成本（成本确实扣了），且按年拆分的收益能复利回总收益。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.build_strategy_from_pool import (
    backtest,
    eligible_panel,
    orientation,
    run,
    yearly_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "validation_gates.yaml"


def _write_inputs(tmp_path: Path):
    """合成一个小面板 + 两条因子值 + 池文件 + 只改日期的配置。"""
    dates = pd.bdate_range("2018-01-02", "2018-12-31")
    dates = dates[dates <= pd.Timestamp("2018-12-28")]
    codes = [f"00000{i}.XSHE" for i in range(1, 11)]
    rng = np.random.default_rng(20261224)
    frames = []
    for index, code in enumerate(codes):
        shocks = rng.normal(0.0003 * (index + 1), 0.015, len(dates))
        close = 10.0 * np.exp(np.cumsum(shocks))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": code,
                    "close": close,
                    "volume": 1_000_000.0,
                    "is_st": False,
                    "is_suspended": False,
                    "limit_up": close * 1.1,
                    "limit_down": close * 0.9,
                    "listed_date": pd.Timestamp("2010-01-04"),
                    "de_listed_date": pd.NaT,
                    "index_return": 0.0002,
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    panel_path = tmp_path / "panel.parquet"
    panel.to_parquet(panel_path, index=False)

    # syn_good：每只票一个常数分值（代码序越大分越高，漂移也越大）
    # syn_mirror：同一个信号取反，靠 direction_used=negative 翻回来
    values = []
    for index, code in enumerate(codes):
        values.append(pd.DataFrame({
            "date": dates, "code": code,
            "factor_name": "syn_good", "value": float(index),
        }))
        values.append(pd.DataFrame({
            "date": dates, "code": code,
            "factor_name": "syn_mirror", "value": -float(index),
        }))
    factor_path = tmp_path / "factor_values.parquet"
    pd.concat(values, ignore_index=True).to_parquet(factor_path, index=False)

    pool = {
        "rule": "test",
        "n": 1,
        "entries": [{
            "name": "syn_good",
            "direction_used": "positive",
            "failed_gates": [],
            "net_annualized": 0.01,
        }],
        "near_pass": [{
            "name": "syn_mirror",
            "direction_used": "negative",
            "failed_gates": ["residual_ic"],
            "net_annualized": 0.02,
        }],
        "n_near_pass": 1,
    }
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool), encoding="utf-8")

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config["split"] = {
        "train_start": "2018-01-02",
        "train_end": "2018-06-29",
        "oos_start": "2018-07-02",
        "oos_end": "2018-12-28",
    }
    config_path = tmp_path / "gates.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return panel_path, factor_path, pool_path, config_path


def test_run_emits_every_signal_and_both_composites(tmp_path: Path) -> None:
    panel_path, factor_path, pool_path, config_path = _write_inputs(tmp_path)
    summary = run(
        pool_path=pool_path,
        factor_file=factor_path,
        panel_path=panel_path,
        config_path=config_path,
        out_dir=tmp_path / "out",
        top_n=3,
        stride=20,
    )
    names = [s["name"] for s in summary["signals"]]
    assert names == [
        "syn_good",
        "syn_mirror",
        "composite_validated_pool",
        "composite_pool",
    ]
    for signal in summary["signals"]:
        assert signal["full"]["observations"] > 0
        assert signal["oos"]["observations"] > 0
    assert summary["headline_signal"] == "composite_pool"
    out = tmp_path / "out"
    assert (out / "strategy_metrics.csv").is_file()
    assert (out / "strategy_brief.json").is_file()
    assert (out / "nav_curve.csv").is_file()
    assert (out / "target_weights.csv").is_file()
    brief = json.loads((out / "strategy_brief.json").read_text(encoding="utf-8"))
    assert len(brief["nav_curve"]) > 0
    assert brief["signals"][0]["full"]["annualized_return"] is not None


def test_orientation_uses_validator_direction() -> None:
    signs = orientation([
        {"name": "a", "direction_used": "positive"},
        {"name": "b", "direction_used": "negative"},
        {"name": "c", "direction": "negative"},
    ])
    assert signs == {"a": 1, "b": -1, "c": -1}


def _indexed_frame(panel_path: Path, factor_path: Path) -> pd.DataFrame:
    frame = eligible_panel(pd.read_parquet(panel_path))
    frame["daily_return"] = frame.groupby("code")["close"].pct_change()
    indexed = frame.set_index(["date", "code"])[["close", "index_return", "daily_return"]]
    wide = pd.read_parquet(factor_path).pivot_table(
        index=["date", "code"], columns="factor_name", values="value"
    )
    return indexed.join(wide, how="left").sort_index()


def test_backtest_has_no_lookahead_on_rebalance_day(tmp_path: Path) -> None:
    """调仓日选股、次日起才计收益：第一个净值日必须晚于第一个持仓记录日期。"""
    panel_path, factor_path, pool_path, config_path = _write_inputs(tmp_path)
    run(
        pool_path=pool_path,
        factor_file=factor_path,
        panel_path=panel_path,
        config_path=config_path,
        out_dir=tmp_path / "out2",
        top_n=3,
        stride=20,
    )
    brief = json.loads((tmp_path / "out2" / "strategy_brief.json").read_text(encoding="utf-8"))
    weights = pd.read_csv(tmp_path / "out2" / "target_weights.csv")
    first_weight_date = str(weights["date"].min())
    # 建仓日只记一条锚点行（positions=0，nav=1.0）；真正开始赚钱的第一天必须晚于它
    earn_days = [row for row in brief["nav_curve"] if row["positions"] > 0]
    assert earn_days and earn_days[0]["date"] > first_weight_date
    assert brief["nav_curve"][0]["date"] == first_weight_date
    assert brief["nav_curve"][0]["positions"] == 0


def test_cost_reduces_return_and_yearly_compounds_back(tmp_path: Path) -> None:
    panel_path, factor_path, pool_path, config_path = _write_inputs(tmp_path)
    frame = _indexed_frame(panel_path, factor_path)
    frame["_score"] = frame["syn_good"]
    dates = np.array(sorted(frame.index.get_level_values("date").unique()))

    free = backtest(frame, "_score", top_n=3, stride=20, round_trip=0.0, tradable_dates=dates)
    costly = backtest(frame, "_score", top_n=3, stride=20, round_trip=0.02, tradable_dates=dates)
    assert costly["metrics"]["total_return"] < free["metrics"]["total_return"]

    yearly = yearly_table(costly["curve"])
    assert len(yearly) >= 1
    compounded = 1.0
    for row in yearly:
        compounded *= 1.0 + row["strategy_return"]
    total = costly["metrics"]["total_return"]
    assert compounded - 1.0 == pytest.approx(total, abs=1e-4)


def test_same_signal_flips_with_direction(tmp_path: Path) -> None:
    """同一个因子值，标 positive vs negative，收益必须朝反方向走（方向真的生效）。"""
    panel_path, factor_path, pool_path, config_path = _write_inputs(tmp_path)
    frame = _indexed_frame(panel_path, factor_path)
    dates = np.array(sorted(frame.index.get_level_values("date").unique()))
    frame["_pos"] = frame["syn_good"]
    frame["_neg"] = -frame["syn_good"]
    pos = backtest(frame, "_pos", top_n=3, stride=20, round_trip=0.0, tradable_dates=dates)
    neg = backtest(frame, "_neg", top_n=3, stride=20, round_trip=0.0, tradable_dates=dates)
    # 漂移按代码序递增 → 正方向（买高分的）该赢，反方向该输
    assert pos["metrics"]["total_return"] > neg["metrics"]["total_return"]
    assert pos["metrics"]["total_return"] > 0.0

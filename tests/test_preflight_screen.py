# -*- coding: utf-8 -*-
"""preflight_screen.py 的单元测试：口径判定与真值匹配。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.preflight_screen as pf

CONFIG = {
    "forward_returns": {"horizons": [20], "primary_horizon": 20},
    "portfolio": {
        "quantiles": 5,
        "rebalance_stride": 20,
        "cost": {"round_trip_total": 0.003},
        "annual_trading_days": 252,
    },
    "statistics": {"minimum_ic_cross_section": 5},
    "split": {"train_start": "2020-01-01", "train_end": "2020-06-30",
              "oos_start": "2020-07-01", "oos_end": "2020-12-31"},
}


def _frame(n_dates: int = 60, n_codes: int = 10) -> pd.DataFrame:
    """构造 date x code 面板：因子值 + 前向收益 + 四个风格字段。"""
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    rng = np.random.default_rng(7)
    rows = []
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            rows.append({
                "date": d,
                "code": c,
                "f": float(j) / n_codes,                       # 截面单调 → 可定向
                "forward_return_20d": float(j) / n_codes * 0.01,  # 与 f 同向
                "target_date_20d": d + pd.Timedelta(days=28),
                "size": rng.normal(), "momentum": rng.normal(),
                "volatility": rng.normal(), "liquidity": rng.normal(),
            })
    return pd.DataFrame(rows)


def _ctx(frame: pd.DataFrame) -> dict:
    return {
        "config": CONFIG,
        "train": frame,
        "oos": frame,
        "horizon": 20,
        "style_fields": ["size", "momentum", "volatility", "liquidity"],
        "min_xs": 5,
    }


def test_direction_follows_training_ic_sign():
    frame = _frame()
    ctx = _ctx(frame)
    factor = frame[["date", "code", "f"]]
    assert pf._direction_of(factor, ctx) == 1.0


def test_cost_of_sees_positive_net_for_predictive_factor():
    frame = _frame()
    ctx = _ctx(frame)
    out = pf.cost_of(frame[["date", "code", "f"]], ctx, 1.0)
    assert out["n"] >= 1
    assert out["gross"] > 0
    assert 0 < out["turnover"] <= 1.0
    assert out["net"] == pytest.approx(out["gross"] - out["turnover"] * 0.003, abs=0.05)


def test_retention_near_one_when_factor_orthogonal_to_styles():
    frame = _frame()
    ctx = _ctx(frame)
    out = pf.retention_of(frame[["date", "code", "f"]], ctx)
    assert out["n_days"] > 0
    assert out["retention"] > 0.5      # 因子与风格无关 → 扣风格后 IC 基本不减
    assert 0.0 <= out["style_r2"] < 0.5


def test_screen_one_flags_thresholds():
    frame = _frame()
    ctx = _ctx(frame)
    index = pd.MultiIndex.from_frame(frame[["date", "code"]])
    values = pd.Series(frame["f"].to_numpy(), index=index, name="f")
    row = pf.screen_one(values, ctx)
    assert row["direction"] == 1.0
    assert row["pass_retention"] == (row["retention"] >= pf.RET_THRESHOLD)
    assert row["pass_cost"] == (row["pred_net"] > 0)
    assert row["pass_all"] == (row["pass_retention"] and row["pass_cost"])
    assert row["pred_net"] == pytest.approx(row["net"] - pf.NET_BIAS, abs=1e-9)


def test_match_truth_handles_prefix_and_case():
    truth = {"a158_cord30": {}, "wq_alpha40": {}, "gtja_alpha5": {}}
    assert pf._match_truth("a158_CORD30", truth) == "a158_cord30"
    assert pf._match_truth("wq_alpha40", truth) == "wq_alpha40"
    assert pf._match_truth("alpha40", truth) == "wq_alpha40"
    assert pf._match_truth("nope", truth) is None


def test_coverage_full_when_factor_present_everywhere():
    frame = _frame()
    ctx = _ctx(frame)
    out = pf.coverage_of(frame[["date", "code", "f"]], ctx)
    assert out["coverage_mean"] == pytest.approx(1.0)
    assert out["coverage_min"] == pytest.approx(1.0)


def test_coverage_drops_when_factor_has_holes():
    frame = _frame()
    ctx = _ctx(frame)
    holey = frame[["date", "code", "f"]].copy()
    holey.loc[holey.index[::2], "f"] = np.nan      # 一半行缺失
    out = pf.coverage_of(holey, ctx)
    assert out["coverage_mean"] == pytest.approx(0.5)
    assert out["coverage_min"] <= 0.5


def test_screen_one_includes_coverage_gate():
    frame = _frame()
    ctx = _ctx(frame)
    index = pd.MultiIndex.from_frame(frame[["date", "code"]])
    values = pd.Series(frame["f"].to_numpy(), index=index, name="f")
    row = pf.screen_one(values, ctx)
    assert row["pass_coverage"] == (row["coverage_mean"] >= pf.COV_THRESHOLD)
    assert row["pass_all"] == (
        row["pass_retention"] and row["pass_cost"] and row["pass_coverage"]
    )

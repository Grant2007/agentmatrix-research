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
    build_weight_schemes,
    eligible_panel,
    orientation,
    run,
    training_ic_table,
    weighted_score,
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
    assert names[:4] == [
        "syn_good",
        "syn_mirror",
        "composite_validated_pool",
        "composite_pool",
    ]
    # v2 三套「先挑再合」方案也必须在（顺序固定：icir / icir_dedup / icir_top3）
    assert names[4:] == ["composite_icir", "composite_icir_dedup", "composite_icir_top3"]
    for signal in summary["signals"]:
        assert signal["full"]["observations"] > 0
        assert signal["oos"]["observations"] > 0
    assert summary["headline_signal"] == "composite_icir_dedup"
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


# ── v2：先挑因子、再按权重合成 ─────────────────────────────────────────────────

def test_training_ic_only_looks_at_train_window(tmp_path: Path) -> None:
    """训练期截止日之后的因子/价格怎么改，训练期 IC 都不能变（否则就是偷看样本外）。"""
    panel_path, factor_path, _pool, _cfg = _write_inputs(tmp_path)
    frame = _indexed_frame(panel_path, factor_path)
    baseline = training_ic_table(frame, ["syn_good"], {"syn_good": 1}, train_end="2018-06-29")
    assert "syn_good" in baseline["factors"]
    entry = baseline["factors"]["syn_good"]
    assert entry["train_days"] > 0
    assert baseline["train_end"] == "2018-06-29"
    # 把 7 月之后的价格全部乘以 3（样本外彻底变样），训练期 IC 必须一字不动
    mutated = frame.copy()
    late = mutated.index.get_level_values("date") > pd.Timestamp("2018-06-29")
    mutated.loc[late, "close"] = mutated.loc[late, "close"] * 3.0
    again = training_ic_table(mutated, ["syn_good"], {"syn_good": 1}, train_end="2018-06-29")
    assert again["factors"]["syn_good"]["ic_train"] == pytest.approx(entry["ic_train"], abs=1e-9)


def test_dedupe_keeps_only_the_higher_icir_duplicate() -> None:
    """横截面秩相关 ≥0.95 的两条，只能留 ICIR 高的那条（否则同一个因子给两份权重）。"""
    ic = {
        "factors": {
            "cheap": {"name": "cheap", "icir_train": 0.05},
            "good": {"name": "good", "icir_train": 0.30},
            "losing": {"name": "losing", "icir_train": -0.20},
        },
        "cross_section_corr": {"cheap": {"good": 0.998}, "good": {"cheap": 0.998}},
    }
    schemes = build_weight_schemes(ic, ["cheap", "good", "losing"])
    assert schemes["equal"]["members"] == ["cheap", "good", "losing"]
    # ICIR 加权：负 ICIR 的权重必须为 0
    assert "losing" not in schemes["icir"]["members"]
    assert schemes["icir"]["weights"]["cheap"] < schemes["icir"]["weights"]["good"]
    # 去重后只剩 good（cheap 被丢，且记下是谁丢了谁）
    assert schemes["icir_dedup"]["members"] == ["good"]
    dropped = schemes["icir_dedup"]["dropped_duplicates"]
    assert dropped and dropped[0]["dropped"] == "cheap" and dropped[0]["kept"] == "good"
    # 权重加起来必须是 1（归一化）
    for name in ("equal", "icir", "icir_dedup", "icir_top3"):
        total = sum(schemes[name]["weights"].values())
        assert total == pytest.approx(1.0, abs=1e-4), name


def test_neutralize_market_removes_size_exposure_and_keeps_ranking() -> None:
    """市值中性化：把打分对 log(流通市值) 回归取残差。

    两件事必须成立：
    1. 残差与 log 市值的横截面相关性 ≈ 0（真的把市值暴露剔掉了）；
    2. 纯市值打分（打分 = log 市值的线性函数）中性化后残差全为 0 —— 说明没偷留货；
       但「与市值无关的信号」必须原样保住（不是把整个信号洗掉）。
    """
    from scripts.build_strategy_from_pool import neutralize_market

    codes = [f"C{i:02d}" for i in range(40)]
    index = pd.MultiIndex.from_product([pd.to_datetime(["2020-01-02"]), codes], names=["date", "code"])
    mv = np.exp(np.linspace(np.log(1e9), np.log(1e12), len(codes)))
    rng = np.random.default_rng(7)
    noise = rng.normal(size=len(codes))
    frame = pd.DataFrame({"float_mkt_cap": mv}, index=index)

    # 1) 打分 = 纯市值 → 残差应为 0
    size_score = pd.Series(np.log(mv), index=index)
    resid = neutralize_market(frame, size_score)
    assert np.nanmax(np.abs(resid.to_numpy())) < 1e-8

    # 2) 打分 = 与市值无关的噪音 → 残差基本保住原打分（只被削掉一个自由度，相关 ≈0.99）
    noise_score = pd.Series(noise, index=index)
    resid2 = neutralize_market(frame, noise_score)
    assert np.corrcoef(resid2.to_numpy(), noise)[0, 1] > 0.95

    # 3) 打分 = 市值 + 噪音 → 残差与 log 市值相关性必须 ≈ 0
    mixed = pd.Series(np.log(mv) * 3.0 + noise, index=index)
    resid3 = neutralize_market(frame, mixed)
    assert abs(np.corrcoef(resid3.to_numpy(), np.log(mv))[0, 1]) < 1e-8
    assert np.corrcoef(resid3.to_numpy(), noise)[0, 1] > 0.95


def test_neutralize_market_requires_market_value_column() -> None:
    """面板没市值列时必须报错，而不是静默返回原打分当真做了中性化。"""
    from scripts.build_strategy_from_pool import neutralize_market

    index = pd.MultiIndex.from_product([pd.to_datetime(["2020-01-02"]), ["A", "B"]], names=["date", "code"])
    frame = pd.DataFrame({"close": [1.0, 2.0]}, index=index)
    with pytest.raises(KeyError):
        neutralize_market(frame, pd.Series([0.1, 0.2], index=index))


def test_rolling_weights_respect_lag_and_normalise() -> None:
    """廿九期：滚动权重必须「只用已经落袋的 IC」（lag），且每行权重和为 1、负 ICIR 记 0。

    构造：因子 good 的 IC 恒为 +0.10，bad 恒为 -0.05。→ 稳态应 good=1.0、bad=0.0。
    再看 lag：把第 300 行的 IC 改成极端值，lag 之后的若干天权重不能立刻变（防偷看未来）。
    """
    from scripts.build_strategy_from_pool import rolling_weights

    idx = pd.date_range("2020-01-02", periods=400, freq="B")
    ic = pd.DataFrame({"good": 0.10, "bad": -0.05}, index=idx)
    ic.iloc[299] = [5.0, 0.0]  # 单日极端值

    w = rolling_weights(ic, window=60, min_days=30, lag=20)
    live = w.dropna(how="all")
    # 预热期之外每行权重归一
    assert np.allclose(live.sum(axis=1).to_numpy(), 1.0, atol=1e-9)
    # 负 ICIR 的因子权重必须为 0
    assert (live["bad"] == 0).all()
    assert np.allclose(live["good"].to_numpy(), 1.0, atol=1e-9)

    # lag 生效：极端值出现后 lag 天内，权重不得变化
    row = idx.get_loc(idx[299])
    before = w.iloc[row].to_numpy()
    for step in range(1, 20):
        assert np.allclose(w.iloc[row + step].to_numpy(), before, equal_nan=True), step
    assert not np.allclose(w.iloc[row + 21].to_numpy(), before, equal_nan=True)


def test_rolling_weights_warmup_is_nan_not_equal_weight() -> None:
    """预热期（IC 天数不够）必须留 NaN，不能悄悄回退成等权装样子。"""
    from scripts.build_strategy_from_pool import rolling_weights

    idx = pd.date_range("2020-01-02", periods=40, freq="B")
    rng = np.random.default_rng(7)
    # IC 必须有波动（std≠0），否则 ICIR 恒为 NaN，测的就不是预热期而是除零了
    ic = pd.DataFrame(
        {"a": 0.1 + rng.normal(0, 0.02, 40), "b": 0.05 + rng.normal(0, 0.02, 40)}, index=idx
    )
    w = rolling_weights(ic, window=20, min_days=15, lag=10)
    # lag=10 且 min_days=15 → 第 10+15=25 行（0-based 索引 24）才第一次算得出权重
    assert w.iloc[:24].isna().all(axis=None)
    assert w.iloc[24].notna().all()
    assert w.iloc[-1].notna().all()


def test_weighted_score_series_uses_per_date_weights() -> None:
    """廿九期：按日权重打分 —— 权重变了，同一天的分谁高谁低也要跟着变。"""
    from scripts.build_strategy_from_pool import weighted_score_series

    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "code"])
    frame = pd.DataFrame({"_o_a": [1.0, 0.0, 1.0, 0.0], "_o_b": [0.0, 1.0, 0.0, 1.0]}, index=index)
    weights = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=dates)

    out = weighted_score_series(frame, weights)
    # 第一天只有 a 有权重 → A 高分；第二天只有 b → B 高分
    assert out.loc[(dates[0], "A")] > out.loc[(dates[0], "B")]
    assert out.loc[(dates[1], "B")] > out.loc[(dates[1], "A")]


def test_neutralize_by_multiple_features_is_orthogonal_to_each() -> None:
    """廿八期：一次剔多条风格（波动率/换手率/估值）→ 残差对每条都正交，且信号没被洗光。

    逐日回归同一批票：残差与每条暴露的横截面相关必须 ≈0（否则中性化没做干净），
    同时与「未被暴露解释的那部分信号」保持高相关（否则是把整个信号抹平了）。
    """
    from scripts.build_strategy_from_pool import neutralize

    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    codes = [f"C{i:03d}" for i in range(60)]
    index = pd.MultiIndex.from_product([dates, codes], names=["date", "code"])
    rng = np.random.default_rng(11)
    n = len(index)
    vol = rng.normal(0.02, 0.01, n)
    turnover = rng.normal(0.5, 0.2, n)
    value = rng.normal(0.0, 1.0, n)
    signal = 2.0 * vol - 1.0 * turnover + 0.5 * value + rng.normal(0, 0.1, n)
    frame = pd.DataFrame({"v": vol, "t": turnover}, index=index)
    score = pd.Series(signal, index=index)
    feats = {"vol": frame["v"], "turnover": frame["t"], "value": pd.Series(value, index=index)}

    resid = neutralize(frame, score, feats)
    assert resid.notna().all()
    by_day = resid.groupby(level="date")
    for day in dates:
        r = resid.xs(day, level="date").to_numpy()
        for name, series in feats.items():
            x = series.xs(day, level="date").to_numpy()
            assert abs(np.corrcoef(r, x)[0, 1]) < 1e-6, name
    # 残差不应被抹平成常数
    assert resid.groupby(level="date").std().min() > 0.01


def test_neutralize_no_features_is_identity() -> None:
    """没有要剔的风格 → 原样返回（别把打分改掉）。"""
    from scripts.build_strategy_from_pool import neutralize

    index = pd.MultiIndex.from_product([pd.to_datetime(["2020-01-02"]), ["A", "B"]], names=["date", "code"])
    score = pd.Series([1.5, -2.5], index=index)
    out = neutralize(pd.DataFrame(index=index), score, {})
    assert out.equals(score)


def test_weighted_score_renormalises_over_present_factors() -> None:
    """缺因子的票，按「有值的那些因子」重新归一 —— 不是把缺的当 0 拖低分数。"""
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2020-01-02"]), ["A", "B"]], names=["date", "code"]
    )
    frame = pd.DataFrame({"syn_a": [1.0, 1.0], "syn_b": [np.nan, 1.0]}, index=index)
    frame = frame.rename(columns={"syn_a": "_o_a", "syn_b": "_o_b"})
    score = weighted_score(frame, {"a": 0.5, "b": 0.5})
    # A 只有 a 有值 → 归一后仍是 1.0；若把 b 当 0 会算成 0.5
    assert score.loc[(pd.Timestamp("2020-01-02"), "A")] == pytest.approx(1.0)
    assert score.loc[(pd.Timestamp("2020-01-02"), "B")] == pytest.approx(1.0)
    # 全空则给 NaN，而不是 0
    empty = pd.DataFrame({"_o_a": [np.nan, np.nan]}, index=index)
    assert weighted_score(empty, {"a": 1.0}).isna().all()

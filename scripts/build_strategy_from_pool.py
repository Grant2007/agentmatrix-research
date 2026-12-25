# -*- coding: utf-8 -*-
"""build_strategy_from_pool.py — 把「合格因子池」组合成可回测的选股策略（第 ⑧ 环）。

输入（全部是已有产物，不重新算因子）：
  * 因子池      `qfs/factor-db/exports/qualified_pool.json`
                （八门全过 = `entries`；只差一门 = `near_pass`）
  * 因子值长表  `runtime/l2/gate_inputs/factor_values.parquet`
                （= 八门用的同一份，48 条基线现值）
  * 真值面板    `runtime/l2/validation_panel.parquet`
                （选股域过滤 + 收盘价 + 指数收益）
  * 门配置      `configs/validation_gates.yaml`（只用 split / portfolio 两段常数）

口径（写死在这里，避免每个读者自己脑补）：
  1. 选股域 = 与八门 `_eligible_panel` 完全一致：上市 ≥120 天、非 ST、未停牌、
     成交量 >0、收盘价严格落在涨跌停之间。**不另立一套口径。**
  2. 因子方向用 `pool.entries[].direction_used`（验证器实际跑的那一版），
     不是字典里我们声明的 `direction`。
  3. 打分 = 每个交易日横截面 `rank(pct=True)`，再按方向取正负，等权平均 → `alpha_score`。
  4. 组合 = 每日调仓点取分数最高的 top_n 只、等权多头（A 股无融券，不做空）。
     调仓间隔 `rebalance_stride`（默认 10 个交易日，与八门一致）。
  5. 成本 = `round_trip_total`（0.003，与八门同一个常数），按「换手率 × 双边总成本」
     在调仓日一次性扣：`turnover = 1 - |本期持有 ∩ 上期持有| / |上期持有|`。
  6. 净值按**日**推进（持股的日收益逐日复利），这样波动、最大回撤、夏普才是日频口径；
     持股当日无收益（退市/缺失）就从当日分母里剔除，不补 0。
  7. 基准 = 面板 `index_return` 复利（真指数，不是等权全市场）。

跑完在 terminal 打一行摘要；统计数字一律取自落盘的 CSV/JSON，不看屏幕。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_core.strategy_analytics.performance import analyze_window  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL = Path(r"C:\QuantResearch\qfs\factor-db\exports\qualified_pool.json")
# 2026-12-25 廿四期：因子值分两个文件 —— 48 条基线 + 6 条 Alpha101/24 月动量
DEFAULT_FACTOR_FILES = (
    REPO_ROOT / "runtime" / "l2" / "gate_inputs" / "factor_values.parquet",
    REPO_ROOT / "runtime" / "l2" / "gate_inputs_wq" / "factor_values.parquet",
)
DEFAULT_FACTOR_FILE = DEFAULT_FACTOR_FILES[0]      # 保留旧名字，单文件调用方仍可用
DEFAULT_PANEL = REPO_ROOT / "runtime" / "l2" / "validation_panel.parquet"
# 与正式口径（20 日）对齐：换仓间隔从这个配置读，别再硬读 10 日的 validation_gates.yaml
DEFAULT_CONFIG = REPO_ROOT / "configs" / "validation_gates_h20.yaml"
DEFAULT_OUT = REPO_ROOT / "runtime" / "l2" / "strategy_run"

MIN_LISTING_DAYS = 120
PANEL_COLUMNS = [
    "date", "code", "close", "volume", "is_st", "is_suspended",
    "limit_up", "limit_down", "listed_date", "de_listed_date", "index_return",
    "float_mkt_cap", "mkt_cap",
    "turnover_rate", "pb", "pe_ttm", "ps_ttm",
]


def load_pool(path: Path) -> tuple[list[dict], list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("entries") or []), list(payload.get("near_pass") or [])


def load_config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def eligible_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """与八门 `deterministic_validation._eligible_panel` 同一套过滤。"""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize().astype("datetime64[ns]")
    listed = pd.to_datetime(frame["listed_date"], errors="coerce")
    de_listed = pd.to_datetime(frame["de_listed_date"], errors="coerce")
    age = (frame["date"] - listed).dt.days
    mask = (
        listed.notna()
        & (age >= MIN_LISTING_DAYS)
        & (de_listed.isna() | (frame["date"] <= de_listed))
        & (~frame["is_st"].astype(bool))
        & (~frame["is_suspended"].astype(bool))
        & (pd.to_numeric(frame["volume"], errors="coerce") > 0)
        & frame["limit_up"].notna()
        & frame["limit_down"].notna()
        & (frame["close"] < frame["limit_up"])
        & (frame["close"] > frame["limit_down"])
    )
    out = frame.loc[mask].copy()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    return out.sort_values(["code", "date"]).reset_index(drop=True)


def build_signal_frame(
    factor_files: Path | Sequence[Path], names: list[str], panel: pd.DataFrame
) -> pd.DataFrame:
    """宽表：index=(date, code)，列=因子值 + close + index_return + daily_return。

    2026-12-25 廿四期：因子值现在分布在两个文件里 —— 48 条基线在 `gate_inputs/`，
    6 条 Alpha101/24 月动量在 `gate_inputs_wq/`（train_start 挪 2 天那批）。
    只读一个文件会让新进池的因子（wq_alpha44）整列为空 → 悄悄退化成单因子。
    所以接受一个路径或路径列表，逐个读、纵向拼起来。
    """
    if isinstance(factor_files, (str, Path)):
        factor_files = [factor_files]
    frames = []
    for path in factor_files:
        table = pq.read_table(Path(path), filters=[("factor_name", "in", names)])
        long = table.to_pandas()
        if not long.empty:
            frames.append(long)
    if not frames:
        raise ValueError(f"no factor rows matched {names} in {list(factor_files)}")
    long = pd.concat(frames, ignore_index=True)
    long["date"] = pd.to_datetime(long["date"]).dt.normalize().astype("datetime64[ns]")
    wide = long.pivot_table(
        index=["date", "code"], columns="factor_name", values="value", aggfunc="first"
    )
    if wide.index.names != ["date", "code"]:
        wide.index = wide.index.set_names(["date", "code"])

    frame = panel.copy()
    frame["daily_return"] = frame.groupby("code")["close"].pct_change()
    wanted = ["close", "index_return", "daily_return", "float_mkt_cap", "mkt_cap",
              "turnover_rate", "pb", "pe_ttm", "ps_ttm"]
    available = [c for c in wanted if c in frame.columns]
    indexed = frame.set_index(["date", "code"])[available]
    merged = indexed.join(wide, how="left").sort_index()
    return with_neutralizer_features(merged)


def with_neutralizer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """廿八期：给中性化准备三列特征（都不用补外部数据）。

    - `_x_vol`：过去 20 日收益标准差（`min_periods=15`，与 20 日换仓同量级）
    - `_x_mv`：log(流通市值)，价格尺度才线性可比
    - `_x_value`：pb / pe_ttm / ps_ttm 三个估值方向的等权 rank 百分位
      （越低越便宜 → 取负号后越大越便宜，中性化时一次回归掉整条估值轴）
    """
    out = frame.copy()
    out["_x_vol"] = (
        out.groupby(level="code")["daily_return"]
        .transform(lambda s: s.rolling(20, min_periods=15).std())
    )
    if "float_mkt_cap" in out.columns:
        mv = pd.to_numeric(out["float_mkt_cap"], errors="coerce")
        out["_x_mv"] = np.log(mv.where(mv > 0))
    if "turnover_rate" in out.columns:
        tr = pd.to_numeric(out["turnover_rate"], errors="coerce")
        out["_x_turnover"] = tr.groupby(level="date").rank(pct=True)
    cheap = []
    for col in ("pb", "pe_ttm", "ps_ttm"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce")
            vals = vals.where(vals > 0)
            cheap.append(-vals.groupby(level="date").rank(pct=True))
    if cheap:
        out["_x_value"] = pd.concat(cheap, axis=1).mean(axis=1, skipna=True)
    return out


def orientation(signals: list[dict]) -> dict[str, int]:
    """验证器实际跑的方向：+1 表示因子值越大越该买。"""
    out: dict[str, int] = {}
    for entry in signals:
        used = str(entry.get("direction_used") or entry.get("direction") or "positive").lower()
        out[entry["name"]] = 1 if used.startswith("pos") else -1
    return out


# ── 第 ⑧ 环 v2：先挑因子、再按权重合成（2026-12-24） ────────────────────────────
# 等权平均的问题：8 条里混着亏钱因子（等权摊薄），而且 audit_book_to_price 与 mo_pb
# 横截面秩相关 1.00（同一个因子给两份权重）。修法必须**只用训练期**估权重，
# 否则就是把样本外的答案抄进模型。
MIN_NAMES_FOR_IC = 30
DEDUPE_CORR_THRESHOLD = 0.95
# 廿七期市值中性化用的列：`float_mkt_cap` = close × circulation_a（流通市值，已核对 1.000 相关）。
# 注意 `mkt_cap` 是 close × total_share（总股本），两者不能混用。
MARKET_VALUE_COLUMN = "float_mkt_cap"


def _rowwise_spearman(a: pd.DataFrame, b: pd.DataFrame, min_names: int | None = None) -> pd.Series:
    """按行（每个交易日）算秩相关，返回按日的时间序列。空格不足 min_names 的日子丢。"""
    if min_names is None:
        min_names = MIN_NAMES_FOR_IC
    x = a.rank(axis=1).to_numpy(dtype=float)
    y = b.rank(axis=1).to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    count = valid.sum(axis=1)
    x = np.where(valid, x, 0.0)
    y = np.where(valid, y, 0.0)
    denom_n = np.maximum(count, 1)
    xc = np.where(valid, x - (x.sum(axis=1) / denom_n)[:, None], 0.0)
    yc = np.where(valid, y - (y.sum(axis=1) / denom_n)[:, None], 0.0)
    num = (xc * yc).sum(axis=1)
    den = np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
    ic = np.where((den > 0) & (count >= min_names), num / np.where(den > 0, den, 1.0), np.nan)
    return pd.Series(ic, index=a.index)


def training_ic_table(
    frame: pd.DataFrame,
    names: list[str],
    sign: dict[str, int],
    *,
    train_end: str,
    horizon: int = 10,
) -> dict:
    """**只用训练期**算每条因子的 IC/ICIR，以及因子之间的横截面秩相关。

    权重必须在这里估，不能看样本外 —— 否则就是拿答案抄模型。
    """
    train = frame[frame.index.get_level_values("date") <= pd.Timestamp(train_end)]
    if train.empty:
        raise ValueError("train window is empty; check configs/validation_gates.yaml split")
    # 样本量门槛：至少 30 只；可交易域本身不足 60 只时（小样本 / 合成面板）放宽到一半
    n_codes = int(frame.index.get_level_values("code").nunique())
    threshold = min(MIN_NAMES_FOR_IC, max(3, n_codes // 2))
    close = train["close"].unstack("code").sort_index()
    forward = close.shift(-horizon) / close - 1.0

    table: dict[str, dict] = {}
    matrices: dict[str, pd.DataFrame] = {}
    for name in names:
        if name not in train.columns:
            continue
        oriented = train[name].unstack("code").sort_index().rank(axis=1, pct=True) * sign[name]
        matrices[name] = oriented
        series = _rowwise_spearman(oriented, forward, min_names=threshold).dropna()
        if series.empty:
            continue
        mean = float(series.mean())
        std = float(series.std())
        table[name] = {
            "name": name,
            "ic_train": round(mean, 6),
            "ic_std": round(std, 6),
            "icir_train": round(mean / std, 6) if std else None,
            "ic_t_train": round(mean / std * np.sqrt(len(series)), 2) if std else None,
            "ic_positive_share": round(float((series > 0).mean()), 4),
            "train_days": int(len(series)),
        }

    corr: dict[str, dict[str, float]] = {}
    keys = list(matrices)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            value = float(_rowwise_spearman(matrices[a], matrices[b], min_names=threshold).mean())
            corr.setdefault(a, {})[b] = round(value, 3)
            corr.setdefault(b, {})[a] = round(value, 3)
    return {"factors": table, "cross_section_corr": corr, "horizon": horizon, "train_end": str(train_end)[:10]}


def build_weight_schemes(ic: dict, names: list[str]) -> dict:
    """从训练期 IC/ICIR 推出几套权重方案（确定性、无随机、幂等）。

    - ``equal``：等权（现状基线，用来对照）
    - ``icir``：按训练期 ICIR 加权，ICIR ≤ 0 的权重砍到 0
    - ``icir_dedup``：在 icir 基础上，把横截面秩相关 ≥0.95 的重复因子只留 ICIR 高的那条
    - ``icir_top3``：icir_dedup 里 ICIR 最高的 3 条等权（最保守的「先挑再合」）
    """
    table = ic["factors"]
    usable = [n for n in names if n in table and (table[n]["icir_train"] or 0) > 0]
    icir = {n: float(table[n]["icir_train"]) for n in usable}

    def normalise(weights: dict[str, float]) -> dict[str, float]:
        total = sum(weights.values())
        if total <= 0:
            return {}
        return {k: round(v / total, 6) for k, v in weights.items()}

    schemes: dict[str, dict] = {}
    schemes["equal"] = {
        "members": list(names),
        "weights": normalise({n: 1.0 for n in names}),
        "rule": "等权（基线，不看任何 IC）",
    }
    schemes["icir"] = {
        "members": usable,
        "weights": normalise(dict(icir)),
        "rule": "按训练期 ICIR 加权，ICIR≤0 的权重为 0",
    }

    corr = ic["cross_section_corr"]
    dropped: list[dict] = []
    kept = sorted(usable, key=lambda n: (-icir[n], n))
    survivors: list[str] = []
    for name in kept:
        rival = None
        for other in survivors:
            value = corr.get(name, {}).get(other)
            if value is not None and abs(value) >= DEDUPE_CORR_THRESHOLD:
                rival = other
                break
        if rival is None:
            survivors.append(name)
        else:
            dropped.append(
                {
                    "dropped": name,
                    "kept": rival,
                    "rank_corr": corr.get(name, {}).get(rival),
                    "icir_dropped": round(icir[name], 6),
                    "icir_kept": round(icir[rival], 6),
                }
            )
    schemes["icir_dedup"] = {
        "members": survivors,
        "weights": normalise({n: icir[n] for n in survivors}),
        "rule": "ICIR 加权；横截面秩相关≥0.95 的重复因子只留 ICIR 高的那条",
        "dropped_duplicates": dropped,
    }
    top3 = survivors[:3]
    schemes["icir_top3"] = {
        "members": top3,
        "weights": normalise({n: 1.0 for n in top3}),
        "rule": "去重后 ICIR 最高的 3 条等权（最保守的先挑再合）",
    }
    return schemes


def daily_ic_frame(
    frame: pd.DataFrame,
    names: list[str],
    sign: dict[str, int],
    *,
    horizon: int = 10,
) -> pd.DataFrame:
    """廿九期：算**每日**的横截面 RankIC 序列（日期 × 因子），给滚动权重复用。

    口径与 training_ic_table 完全一致（rank 百分位 → 乘方向 → 与 horizon 日远期收益算秩相关），
    区别只是这里不截取训练段，而是给出全时段逐日值，之后再由 rolling_weights 决定用哪一段。
    """
    n_codes = int(frame.index.get_level_values("code").nunique())
    threshold = min(MIN_NAMES_FOR_IC, max(3, n_codes // 2))
    close = frame["close"].unstack("code").sort_index()
    forward = close.shift(-horizon) / close - 1.0
    columns: dict[str, pd.Series] = {}
    for name in names:
        if name not in frame.columns:
            continue
        oriented = frame[name].unstack("code").sort_index().rank(axis=1, pct=True) * sign[name]
        columns[name] = _rowwise_spearman(oriented, forward, min_names=threshold)
    if not columns:
        return pd.DataFrame(index=forward.index)
    return pd.DataFrame(columns).sort_index()


def rolling_weights(
    ic_daily: pd.DataFrame,
    *,
    window: int = 252,
    min_days: int = 120,
    lag: int = 20,
) -> pd.DataFrame:
    """廿九期：滚动重估权重 —— 每个交易日用「截至该日、且远期收益已经落袋」的 ICIR 定权重。

    三条防自欺欺人的规矩：
    - **lag**：t 日的 IC 用的是 t→t+horizon 的远期收益，必须等这 h 天走完才算得出；
      所以 t 日只能看到 `t - lag` 及之前的 IC（lag 取 horizon，等于换仓间隔），否则是偷看未来。
    - **window**：只看最近 window 个交易日的 ICIR（默认 252，约一年），风格变了权重跟着变。
    - **ICIR ≤ 0 的因子权重给 0**（与冻结版 icir 规则一致），不给负权重（不做空因子）。
    """
    if ic_daily.empty:
        return ic_daily
    seen = ic_daily.shift(lag)
    roll_mean = seen.rolling(window, min_periods=min_days).mean()
    roll_std = seen.rolling(window, min_periods=min_days).std()
    icir = roll_mean / roll_std.where(roll_std > 0)
    weights = icir.where(icir > 0, 0.0)
    total = weights.sum(axis=1)
    return weights.div(total.where(total > 0), axis=0)


def weighted_score_series(frame: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """廿九期：权重按日变化时的合成打分（weights: index=date, columns=因子名）。

    没算出来权重的日子（预热期）→ NaN，直接用不到就是当日不选股，而不是回退成等权装样子。
    """
    if weights.empty:
        return pd.Series(np.nan, index=frame.index)
    names = [c for c in weights.columns if f"_o_{c}" in frame.columns]
    if not names:
        return pd.Series(np.nan, index=frame.index)
    dates = frame.index.get_level_values("date")
    values = frame[[f"_o_{n}" for n in names]].to_numpy(dtype=float)
    w_matrix = weights[names].reindex(dates).to_numpy(dtype=float)
    present = np.isfinite(values)
    weighted = np.where(present, values * w_matrix, 0.0).sum(axis=1)
    denom = np.where(present, w_matrix, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(denom > 0, weighted / np.where(denom > 0, denom, 1.0), np.nan)
    return pd.Series(out, index=frame.index)


def weighted_score(frame: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """按权重合成打分：Σ w·rank / Σ w（只在**有值**的因子上归一，缺因子不补 0）。"""
    if not weights:
        return pd.Series(np.nan, index=frame.index)
    columns = [f"_o_{n}" for n in weights if f"_o_{n}" in frame.columns]
    if not columns:
        return pd.Series(np.nan, index=frame.index)
    w = np.array([weights[c[3:]] for c in columns], dtype=float)
    values = frame[columns].to_numpy(dtype=float)
    present = np.isfinite(values)
    weighted = np.where(present, values * w, 0.0).sum(axis=1)
    denom = np.where(present, w, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(denom > 0, weighted / np.where(denom > 0, denom, 1.0), np.nan)
    return pd.Series(out, index=frame.index)


def neutralize_market(
    frame: pd.DataFrame, score: pd.Series, mv_column: str = "float_mkt_cap"
) -> pd.Series:
    """逐日横截面：把打分对 log(流通市值) 做 OLS 回归，取残差（市值中性化）。

    2026-12-25 廿七期：廿六期体检发现 2025 年超额 −14.62%，但同一年 IC 仍然有效
    → 怀疑是「单一风格押注」（组合整体押在小市值/高波动一端）。市值中性化直接检验这个怀疑：
    每个交易日把候选股打分对 log 市值回归取残差，残差保留因子排序信息、剔掉市值方向上的线性暴露。
    ⚠️ 面板没有行业分类列，所以只能做市值中性，做不了行业中性。
    """
    if mv_column not in frame.columns:
        raise KeyError(f"panel has no {mv_column} column; cannot neutralize by market value")
    mv = pd.to_numeric(frame[mv_column], errors="coerce")
    log_mv = np.log(mv.where(mv > 0))
    return neutralize(frame, score, {"_x_mv": log_mv})


# 廿八期：可中性化的风格暴露 —— 键 = 命令行/报告里用的名字，值 = 用来回归的特征列
NEUTRALIZERS: dict[str, str] = {
    "mv": "_x_mv",        # log 流通市值
    "vol": "_x_vol",      # 20 日收益标准差（低波动暴露）
    "turnover": "_x_turnover",  # 换手率横截面百分位
    "value": "_x_value",  # pb/pe/ps 估值轴（越便宜越大）
}


def neutralize(
    frame: pd.DataFrame, score: pd.Series, features: dict[str, pd.Series]
) -> pd.Series:
    """逐日横截面 OLS 取残差：一次剔掉多条风格暴露（可单条、可多条一起）。

    y = a + Σ b_k·x_k + resid，残差 resid 就是中性化后的打分。
    实现要点（为什么长这样）：
    - 每个交易日单独回归 → 风格暴露随时间变（2020 年偏大市值、2025 年偏低波动）也能跟上；
    - 用残差而不是「减均值/除标准差」→ 只剔掉线性相关那部分，因子自身的排序信息保留；
    - 特征缺失的票不参与回归但也不给分（NaN），宁可当日少选几只，不要填 0 凑数；
    - 某条特征当天常数（sxx=0）→ 分母为 0，该条自然退化成 0 权重，不会炸。
    """
    if not features:
        return score
    work = pd.DataFrame({"y": score.to_numpy(dtype=float)}, index=frame.index)
    for name, series in features.items():
        work[name] = series.to_numpy(dtype=float)
    work = work[np.isfinite(work).all(axis=1)]
    if work.empty:
        return pd.Series(np.nan, index=frame.index)

    dates = work.index.get_level_values("date")
    cols = list(features)
    groups = work.groupby(level="date")
    y = work["y"] - groups["y"].transform("mean")
    resid = y.copy()
    for col in cols:
        x = work[col] - groups[col].transform("mean")
        # 单条回归（逐日）：与「多元一起回归」在只剔一条时等价，多条时按顺序残差化
        sxx = (x * x).groupby(dates).transform("sum")
        sxy = (x * resid).groupby(dates).transform("sum")
        beta = sxy / sxx.where(sxx > 0)
        resid = resid - beta * x
    # 若有两条以上特征，上面是顺序正交化（Gram-Schmidt），残差与先剔除者仍正交 →
    # 报告里要求「与每条暴露相关≈0」，故再跑一遍联合 OLS 让残差对全部特征正交。
    if len(cols) > 1:
        resid = _ols_residual_by_day(work, cols)
    out = pd.Series(np.nan, index=frame.index)
    out.loc[resid.index] = resid.to_numpy(dtype=float)
    return out


def _ols_residual_by_day(work: pd.DataFrame, cols: list[str]) -> pd.Series:
    """逐日多特征 OLS 残差（闭式解，numpy lstsq，逐日只几十到几百只）。"""
    y = work["y"].to_numpy(dtype=float)
    X = work[cols].to_numpy(dtype=float)
    resid = np.full(len(work), np.nan)
    dates = work.index.get_level_values("date")
    for day in pd.unique(dates):
        pos = np.flatnonzero(dates == day)
        design = np.column_stack([np.ones(len(pos)), X[pos]])
        coef, *_ = np.linalg.lstsq(design, y[pos], rcond=None)
        resid[pos] = y[pos] - design @ coef
    return pd.Series(resid, index=work.index)


def cross_section_scores(frame: pd.DataFrame, names: list[str], sign: dict[str, int]) -> pd.DataFrame:
    """按日 rank 百分位 → 乘方向 → 等权平均。缺因子的票由剩余因子平均（skipna）。"""
    available = [n for n in names if n in frame.columns]
    if not available:
        raise ValueError("none of the requested factors exist in the factor value file")
    ranks = frame[available].groupby(level="date").rank(pct=True)
    orients = pd.Series({n: sign[n] for n in available}, dtype=float)
    oriented = ranks.mul(orients, axis=1)
    return oriented


def backtest(
    frame: pd.DataFrame,
    score_column: str,
    *,
    top_n: int,
    stride: int,
    round_trip: float,
    tradable_dates: np.ndarray,
) -> dict:
    """日频净值回测：调仓日选前 top_n 等权，**次日开始**按新持股逐日复利。

    时序（防偷看未来）：第 t 日的收益只由「t 之前最近一次调仓」选出的股票赚取；
    t 日新选出来的名单从 t+1 日才算收益，调仓成本记在 t 日。
    """
    scores = frame[[score_column, "daily_return"]].dropna(subset=[score_column])

    holding: set[str] = set()
    day_rows: list[dict] = []
    weight_rows: list[dict] = []
    nav = 1.0
    benchmark = 1.0
    peak = 1.0
    periods = 0
    turnover_sum = 0.0
    pending_cost = 0.0

    rebalance_dates = list(tradable_dates[::stride])
    rebalance_set = {pd.Timestamp(d) for d in rebalance_dates}

    for date in tradable_dates:
        stamp = pd.Timestamp(date)
        try:
            day = scores.xs(stamp, level="date")
        except KeyError:
            continue
        is_rebalance = stamp in rebalance_set
        cost = 0.0
        new_holding = holding
        if is_rebalance:
            ranked = day[score_column].nlargest(min(top_n, len(day)))
            selected = {str(code) for code in ranked.index}
            if selected:
                if holding:
                    kept = len(selected & holding)
                    turnover = 1.0 - kept / max(len(holding), 1)
                else:
                    turnover = 1.0
                cost = turnover * round_trip
                turnover_sum += turnover
                periods += 1
                new_holding = selected
                for code, value in ranked.items():
                    weight_rows.append(
                        {
                            "date": stamp.strftime("%Y-%m-%d"),
                            "code": str(code),
                            "alpha_score": round(float(value), 6),
                            "target_weight": round(1.0 / len(ranked), 6),
                        }
                    )
        if not holding:
            # 建仓日：记一条锚点行（nav 仍是 1.0），买入成本顺延到下一交易日再扣。
            # 若当天就扣，nav[0] 已经含成本，nav[-1]/nav[0] 会把成本除掉（总收益看着没扣钱）。
            if new_holding:
                bench_row = frame.xs(stamp, level="date")["index_return"].dropna()
                day_bench = float(bench_row.iloc[0]) if len(bench_row) else 0.0
                benchmark *= 1.0 + day_bench
                day_rows.append(
                    {
                        "date": stamp.strftime("%Y-%m-%d"),
                        "nav": round(nav, 6),
                        "benchmark": round(benchmark, 6),
                        "drawdown": round(nav / peak - 1.0, 6),
                        "day_return": 0.0,
                        "gross_return": 0.0,
                        "positions": 0,
                        "rebalanced": 1,
                    }
                )
                holding = new_holding
                pending_cost = cost
            continue
        held = day.loc[[c for c in holding if c in day.index], "daily_return"].dropna()
        gross = float(held.mean()) if len(held) else 0.0
        net = gross - cost - pending_cost
        pending_cost = 0.0
        nav *= 1.0 + net
        peak = max(peak, nav)
        bench_row = frame.xs(stamp, level="date")["index_return"].dropna()
        day_bench = float(bench_row.iloc[0]) if len(bench_row) else 0.0
        benchmark *= 1.0 + day_bench
        day_rows.append(
            {
                "date": stamp.strftime("%Y-%m-%d"),
                "nav": round(nav, 6),
                "benchmark": round(benchmark, 6),
                "drawdown": round(nav / peak - 1.0, 6),
                "day_return": round(net, 6),
                "gross_return": round(gross, 6),
                "positions": int(len(held)),
                "rebalanced": int(is_rebalance),
            }
        )
        holding = new_holding
    curve = [{"date": r["date"], "nav": r["nav"], "benchmark": r["benchmark"]} for r in day_rows]
    metrics = analyze_window(curve)
    bench_annual = None
    if len(curve) > 1 and curve[0]["benchmark"]:
        total = curve[-1]["benchmark"] / curve[0]["benchmark"] - 1.0
        if total > -1:
            bench_annual = (1.0 + total) ** (252 / max(len(curve) - 1, 1)) - 1.0
    annual = metrics.get("annualized_return")
    metrics.update(
        {
            "start_date": day_rows[0]["date"] if day_rows else None,
            "end_date": day_rows[-1]["date"] if day_rows else None,
            "benchmark_annualized": bench_annual,
            "annualized_excess": (annual - bench_annual)
            if (annual is not None and bench_annual is not None) else None,
            "rebalances": int(periods),
            "mean_turnover": round(turnover_sum / periods, 4) if periods else None,
            "round_trip_cost": round_trip,
            "top_n": top_n,
            "stride": stride,
        }
    )
    return {"metrics": metrics, "curve": day_rows, "weights": weight_rows}


def yearly_table(curve: list[dict]) -> list[dict]:
    """按自然年拆「策略 / 基准」收益，年年都对得上才算稳（防 5 年只靠一年）。"""
    if not curve:
        return []
    frame = pd.DataFrame(curve)
    frame["year"] = frame["date"].str[:4]
    rows: list[dict] = []
    for year, group in frame.groupby("year", sort=True):
        nav = group["nav"].to_numpy()
        bench = group["benchmark"].to_numpy()
        first_nav, first_bench = nav[0], bench[0]
        rows.append(
            {
                "year": year,
                "days": int(len(group)),
                "strategy_return": round(float(nav[-1] / first_nav - 1.0), 6),
                "benchmark_return": round(float(bench[-1] / first_bench - 1.0), 6),
            }
        )
        rows[-1]["excess_return"] = round(
            rows[-1]["strategy_return"] - rows[-1]["benchmark_return"], 6
        )
    return rows


def run(
    *,
    pool_path: Path = DEFAULT_POOL,
    factor_file: Path | Sequence[Path] | None = None,
    panel_path: Path = DEFAULT_PANEL,
    config_path: Path = DEFAULT_CONFIG,
    out_dir: Path = DEFAULT_OUT,
    top_n: int = 50,
    stride: int | None = None,
    start: str | None = None,
    neutralize_mv: bool = False,
    neutralize_by: Sequence[str] | None = None,
    rolling_weights_enabled: bool = False,
    rolling_window: int = 252,
    rolling_min_days: int = 120,
) -> dict:
    entries, near_pass = load_pool(pool_path)
    pool = entries + near_pass
    if not pool:
        raise ValueError("qualified pool is empty")
    config = load_config(config_path)
    stride = int(stride or config["portfolio"]["rebalance_stride"])
    round_trip = float(config["portfolio"]["cost"]["round_trip_total"])
    oos_start = str(config["split"]["oos_start"])

    import pyarrow.parquet as _pq

    available_columns = set(_pq.read_schema(panel_path).names)
    read_columns = [c for c in PANEL_COLUMNS if c in available_columns]
    panel = eligible_panel(pd.read_parquet(panel_path, columns=read_columns))
    factor_files = factor_file if factor_file is not None else DEFAULT_FACTOR_FILES
    frame = build_signal_frame(factor_files, [e["name"] for e in pool], panel)
    sign = orientation(pool)

    dates = np.array(sorted(frame.index.get_level_values("date").unique()))

    def window(first: str | None) -> np.ndarray:
        if not first:
            return dates
        return np.array([d for d in dates if pd.Timestamp(d) >= pd.Timestamp(first)])

    oriented = cross_section_scores(frame, [e["name"] for e in pool], sign)
    frame = frame.join(oriented.add_prefix("_o_"))

    # 实际生效的中性化维度：老开关 --neutralize-mv 等价于 --neutralize-by mv
    active_neutralizers: list[str] = list(neutralize_by or ())
    if neutralize_mv and "mv" not in active_neutralizers:
        active_neutralizers.insert(0, "mv")
    for name in active_neutralizers:
        if name not in NEUTRALIZERS:
            raise KeyError(f"unknown neutralizer {name!r}; choose from {sorted(NEUTRALIZERS)}")

    def finalize(raw: pd.Series) -> pd.Series:
        """廿七/廿八期：可选的中性化（逐日横截面把打分对这些风格特征回归取残差）。

        `--neutralize-mv` 是廿七期的老开关（只剔市值），等价于 `--neutralize-by mv`；
        廿八期新增 `--neutralize-by`，可一次给多个（如 vol turnover value）。
        """
        if not active_neutralizers:
            return raw
        columns: dict[str, pd.Series] = {}
        for name in active_neutralizers:
            column = NEUTRALIZERS[name]  # 未知名字直接 KeyError，别静默跳过
            if column not in frame.columns:
                raise KeyError(f"neutralize feature {name!r} needs column {column} in frame")
            columns[name] = frame[column]
        return neutralize(frame, raw, columns)

    entry_names = [e["name"] for e in entries]
    signals: list[dict] = []
    for entry in pool:
        name = entry["name"]
        column = f"_o_{name}"
        if column not in frame.columns:
            continue
        frame["_score"] = finalize(frame[column])
        full = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(start),
        )
        oos = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(oos_start),
        )
        signals.append(
            {
                "name": name,
                "kind": "single",
                "in_validated_pool": name in entry_names,
                "direction_used": entry.get("direction_used"),
                "failed_gates": entry.get("failed_gates") or [],
                "gate_net_annualized": entry.get("net_annualized"),
                "full": full["metrics"],
                "oos": oos["metrics"],
                "yearly": yearly_table(full["curve"]),
                "_backtest": full if name == entry_names[0] else None,
            }
        )

    composites = [("composite_validated_pool", entry_names)]
    if len(pool) > len(entry_names):
        composites.append(("composite_pool", [e["name"] for e in pool]))
    for label, members in composites:
        frame["_score"] = finalize(frame[[f"_o_{n}" for n in members]].mean(axis=1, skipna=True))
        full = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(start),
        )
        oos = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(oos_start),
        )
        signals.append(
            {
                "name": label,
                "kind": "composite",
                "members": members,
                "in_validated_pool": label == "composite_validated_pool",
                "direction_used": "positive (oriented)",
                "failed_gates": [],
                "gate_net_annualized": None,
                "full": full["metrics"],
                "oos": oos["metrics"],
                "yearly": yearly_table(full["curve"]),
                "_backtest": full,
            }
        )

    # v2：先挑因子、再按权重合成（权重只用训练期 ICIR 估，见 training_ic_table）
    ic = training_ic_table(
        frame, [e["name"] for e in pool], sign,
        train_end=str(config["split"]["train_end"]),
        horizon=int(config.get("forward_returns", {}).get("primary_horizon", 10)),
    )
    schemes = build_weight_schemes(ic, [e["name"] for e in pool])
    weighted_signals: list[dict] = []
    for scheme_name in ("icir", "icir_dedup", "icir_top3"):
        scheme = schemes[scheme_name]
        weights = scheme["weights"]
        if not weights:
            continue
        frame["_score"] = finalize(weighted_score(frame, weights))
        full = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(start),
        )
        oos = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(oos_start),
        )
        weighted_signals.append(
            {
                "name": f"composite_{scheme_name}",
                "kind": "composite",
                "members": scheme["members"],
                "weights": weights,
                "weight_rule": scheme["rule"],
                "dropped_duplicates": scheme.get("dropped_duplicates", []),
                "in_validated_pool": False,
                "direction_used": "positive (oriented)",
                "failed_gates": [],
                "gate_net_annualized": None,
                "full": full["metrics"],
                "oos": oos["metrics"],
                "yearly": yearly_table(full["curve"]),
                "_backtest": full,
            }
        )
    signals.extend(weighted_signals)

    # 廿九期：权重滚动重估 —— 每个调仓日按「最近一年、且已落袋」的 ICIR 重新分配权重
    rolling_summary: dict | None = None
    if rolling_weights_enabled:
        names = [e["name"] for e in pool]
        horizon = int(config.get("forward_returns", {}).get("primary_horizon", 10))
        ic_daily = daily_ic_frame(frame, names, sign, horizon=horizon)
        w_series = rolling_weights(
            ic_daily, window=rolling_window, min_days=rolling_min_days, lag=stride
        )
        frame["_score"] = finalize(weighted_score_series(frame, w_series))
        full = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(start),
        )
        oos = backtest(
            frame, "_score", top_n=top_n, stride=stride,
            round_trip=round_trip, tradable_dates=window(oos_start),
        )
        live = w_series.dropna(how="all")
        effective_members = sorted(set(live.columns[live.gt(0).any()]))
        signals.append(
            {
                "name": "composite_icir_rolling",
                "kind": "composite",
                "members": effective_members,
                "weights": {k: round(float(v), 6) for k, v in live.iloc[-1].items()} if len(live) else {},
                "weight_rule": (
                    f"滚动 ICIR 加权：每个调仓日只用最近 {rolling_window} 个交易日、"
                    f"且已等满 {stride} 日的前瞻 IC（ICIR≤0 权重给 0）"
                ),
                "dropped_duplicates": [],
                "in_validated_pool": False,
                "direction_used": "positive (oriented)",
                "failed_gates": [],
                "gate_net_annualized": None,
                "full": full["metrics"],
                "oos": oos["metrics"],
                "yearly": yearly_table(full["curve"]),
                "_backtest": full,
            }
        )
        rolling_summary = {
            "window": int(rolling_window),
            "min_days": int(rolling_min_days),
            "lag": int(stride),
            "first_weight_date": str(live.index[0])[:10] if len(live) else None,
            "last_weights": {k: round(float(v), 4) for k, v in live.iloc[-1].items()} if len(live) else {},
            "weight_turnover_mean": round(
                float(live.diff().abs().sum(axis=1).mean() / 2.0), 4
            ) if len(live) > 1 else None,
        }
        rolling_summary["_frame"] = live


    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 廿九期：滚动权重曲线单独落盘（summary 里只留标量，二维表不进 JSON）
    if rolling_summary and rolling_summary.get("_frame") is not None:
        rolling_summary.pop("_frame").to_csv(out_dir / "rolling_weights.csv")
        rolling_summary.pop("_frame", None)
    headline = next(
        (s for s in signals if s["name"] == "composite_icir_dedup"),
        next((s for s in signals if s["name"] == "composite_pool"),
             next((s for s in signals if s["kind"] == "composite"), signals[0])),
    )
    curve_source = headline["_backtest"] or {"curve": [], "weights": []}
    pd.DataFrame(curve_source["curve"]).to_csv(out_dir / "nav_curve.csv", index=False)
    pd.DataFrame(curve_source["weights"]).to_csv(
        out_dir / "target_weights.csv", index=False, quoting=csv.QUOTE_MINIMAL
    )

    rows = []
    for item in signals:
        for segment in ("full", "oos"):
            m = item[segment]
            rows.append(
                {
                    "signal": item["name"],
                    "kind": item["kind"],
                    "segment": segment,
                    "start_date": m.get("start_date"),
                    "end_date": m.get("end_date"),
                    "in_validated_pool": item["in_validated_pool"],
                    "failed_gates": ";".join(item["failed_gates"]),
                    "direction_used": item["direction_used"],
                    "observations": m.get("observations"),
                    "total_return": _r(m.get("total_return")),
                    "annualized_return": _r(m.get("annualized_return")),
                    "benchmark_return": _r(m.get("benchmark_return")),
                    "benchmark_annualized": _r(m.get("benchmark_annualized")),
                    "annualized_excess": _r(m.get("annualized_excess")),
                    "excess_return": _r(m.get("excess_return")),
                    "volatility": _r(m.get("volatility")),
                    "max_drawdown": _r(m.get("max_drawdown")),
                    "sharpe": _r(m.get("sharpe")),
                    "calmar": _r(m.get("calmar")),
                    "information_ratio": _r(m.get("information_ratio")),
                    "win_rate": _r(m.get("win_rate")),
                    "mean_turnover": m.get("mean_turnover"),
                    "rebalances": m.get("rebalances"),
                    "gate_net_annualized": item["gate_net_annualized"],
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "strategy_metrics.csv", index=False)

    summary = {
        "methodology": "rank_pct_equal_weight_top_n_daily_nav_v1",
        "pool_file": str(pool_path),
        "factor_file": (
            str(factor_files) if isinstance(factor_files, (str, Path))
            else [str(p) for p in factor_files]
        ),
        "panel_file": str(panel_path),
        "config_file": str(config_path),
        "headline_signal": headline["name"],
        "segment_definition": {"full_start": str(dates[0])[:10], "oos_start": oos_start},
        "universe": {
            "rule": "listed>=120d & not ST & not suspended & volume>0 & limit_down<close<limit_up",
            "panel_rows": int(len(panel)),
            "trading_days": int(len(dates)),
            "median_names_per_day": float(panel.groupby("date").size().median()),
        },
        "cost": {"round_trip_total": round_trip, "applied_as": "turnover * round_trip_total"},
        "top_n": top_n,
        "stride": stride,
        "neutralize_market_value": bool(neutralize_mv),
        "market_value_column": MARKET_VALUE_COLUMN if neutralize_mv else None,
        "neutralize_by": list(active_neutralizers),
        "rolling_weights": rolling_summary,
        "training_ic": ic,
        "weight_schemes": {
            k: {kk: vv for kk, vv in v.items() if kk != "members"}
            for k, v in schemes.items()
        },
        "signals": [{k: v for k, v in s.items() if k != "_backtest"} for s in signals],
        "notes": [
            "因子方向取验证器实跑的 direction_used，不是字典声明值",
            "多头等权 top_n：A 股无融券，不做空；与八门的多空五分位净年化不是同一个组合，两者不可直接比大小",
            "净值按日推进，持股当日无收益（退市/缺失）从当日分母剔除，不补 0",
            "调仓日选股、次日起计收益（t 日新名单从 t+1 才赚钱，成本记在 t 日），防偷看未来",
            "基准为面板 index_return 复利；策略/基准年化都在 summary 里，别拿总收益相减当年化超额",
            "composite_icir* 三套的权重只用训练期（至 train_end）ICIR 估，样本外没参与定权重；只看样本外表现",
            "训练期 IC/ICIR 用的是 10 日远期收益（每票 close 往前 shift 10 天），与调仓间隔一致",
        ],
    }
    (out_dir / "strategy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "strategy_config.json").write_text(
        json.dumps(
            {
                "strategy_id": "pool_topn_equal_weight",
                "headline_signal": headline["name"],
                "top_n": top_n,
                "stride": stride,
                "round_trip_total": round_trip,
                "members": {
                    "validated_pool": entry_names,
                    "near_pass": [e["name"] for e in near_pass],
                },
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    # 精简版：给看板读的（只留指标与年度拆分，不带逐年逐信号的原始 metrics）
    brief = {
        "headline_signal": headline["name"],
        "top_n": top_n,
        "stride": stride,
        "round_trip_total": round_trip,
        "segment_definition": summary["segment_definition"],
        "universe": summary["universe"],
        "cost": summary["cost"],
        "neutralize_market_value": bool(neutralize_mv),
        "neutralize_by": list(active_neutralizers),
        "rolling_weights": rolling_summary,
        "notes": summary["notes"],
        "signals": [
            {
                "name": s["name"],
                "kind": s["kind"],
                "members": s.get("members", []),
                "in_validated_pool": s["in_validated_pool"],
                "failed_gates": s["failed_gates"],
                "direction_used": s["direction_used"],
                "gate_net_annualized": s["gate_net_annualized"],
                "weights": s.get("weights") or {},
                "weight_rule": s.get("weight_rule"),
                "dropped_duplicates": s.get("dropped_duplicates") or [],
                "full": {
                    k: s["full"].get(k)
                    for k in (
                        "observations", "annualized_return", "benchmark_annualized",
                        "annualized_excess", "volatility", "max_drawdown", "sharpe",
                        "calmar", "information_ratio", "win_rate", "mean_turnover",
                        "rebalances", "start_date", "end_date",
                    )
                },
                "oos": {
                    k: s["oos"].get(k)
                    for k in (
                        "observations", "annualized_return", "benchmark_annualized",
                        "annualized_excess", "volatility", "max_drawdown", "sharpe",
                        "calmar", "information_ratio", "win_rate", "mean_turnover",
                        "rebalances", "start_date", "end_date",
                    )
                },
                "yearly": s.get("yearly", []),
            }
            for s in signals
        ],
        "nav_curve": headline["_backtest"]["curve"] if headline.get("_backtest") else [],
    }
    (out_dir / "strategy_brief.json").write_text(
        json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return summary


def _r(value) -> float | None:
    return None if value is None else round(float(value), 6)


def main() -> int:
    parser = argparse.ArgumentParser(description="把合格因子池拼成 top-N 策略并回测")
    parser.add_argument("--pool", default=str(DEFAULT_POOL))
    parser.add_argument("--factor-file", action="append", default=None,
                        help="因子值 parquet（可重复传；默认两批：gate_inputs + gate_inputs_wq）")
    parser.add_argument("--panel-file", default=str(DEFAULT_PANEL))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--start", default=None)
    parser.add_argument("--neutralize-mv", action="store_true",
                        help="廿七期：逐日对 log(流通市值) 回归取残差（市值中性化）")
    parser.add_argument("--neutralize-by", nargs="*", default=None,
                        choices=sorted(NEUTRALIZERS),
                        help="廿八期：要剔掉的风格暴露，可选 mv/vol/turnover/value，可多个")
    parser.add_argument("--rolling-weights", action="store_true",
                        help="廿九期：权重滚动重估（每日按最近窗口的 ICIR 重新分配权重）")
    parser.add_argument("--rolling-window", type=int, default=252,
                        help="廿九期：滚动窗口（交易日数，默认 252 ≈ 一年）")
    parser.add_argument("--rolling-min-days", type=int, default=120,
                        help="廿九期：滚动窗口最少 IC 天数（默认 120）")
    args = parser.parse_args()
    summary = run(
        pool_path=Path(args.pool),
        factor_file=[Path(p) for p in args.factor_file] if args.factor_file else None,
        panel_path=Path(args.panel_file),
        config_path=Path(args.config),
        out_dir=Path(args.out),
        top_n=args.top_n,
        stride=args.stride,
        start=args.start,
        neutralize_mv=args.neutralize_mv,
        neutralize_by=args.neutralize_by,
        rolling_weights_enabled=args.rolling_weights,
        rolling_window=args.rolling_window,
        rolling_min_days=args.rolling_min_days,
    )
    print(
        "signals={} headline={} out={}".format(
            len(summary["signals"]), summary["headline_signal"], args.out
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

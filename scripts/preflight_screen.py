# -*- coding: utf-8 -*-
"""选料事前筛选：把八门里「最贵的三道门」提前算出来。

八门（八道校验关）里有三道只有把因子值真的送进 validate-batch 才知道结果：

* ``residual_ic``（去风格门）—— 因子扣掉 size/momentum/volatility/liquidity 后还剩多少 IC
* ``cost_adjusted_return``（成本门）—— 按 5 分位多空、20 日调仓、单边成本 3‰ 算的净年化
* ``style_r2`` —— 风格能解释掉多少（配合第三道用）

本脚本复刻它们的口径，直接用八门自己的 helper（``_eligible_panel`` /
``_build_styles`` / ``_attach_forward_returns`` / ``_bounded_period``），
保证行集合、风格字段、前向收益与 validate-batch 完全一致；只重写两段循环
（风格正交回归、多空组合）。

⚠ 复刻的教训（2026-12-28）：第一版成本预测没调 ``_eligible_panel``
（少过滤 1,922 行 ST/停牌/涨跌停边缘行），毛收益 corr 只有 0.51，
而**换手 corr 仍 0.996** —— 组合口径是对的，差在输入行集合。
换手这类对行集合不敏感的指标正好是「口径探针」。

输入：宽表 parquet（列 = date, code, <因子名列…>），或已算好的 factor_values 长表。

用法::

    python scripts/preflight_screen.py \
        --cache runtime/l2/screen_cache.parquet \
        --out runtime/l2/preflight.csv

输出每行一个因子：raw_ic / res_ic / retention / style_r2 / gross / turnover /
net / direction / pred_net（net 去掉系统偏差）/ 以及三道门的判过标记。

校准（``--calibrate``）：跟 data/factor_lab/validation_runs_h20/*/validation_result.json
里真跑过的结果对一遍，打印 corr 与系统偏差。实测 21 条对照：
gross corr 0.9416 / turnover 0.9985 / net 0.9474 / 方向 21-21 全对，
net 系统性**高估 +0.0104** → 判过要用 ``net - NET_BIAS > 0``。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research_core.factor_lab.deterministic_validation import (  # noqa: E402
    _attach_forward_returns,
    _bounded_period,
    _build_styles,
    _eligible_panel,
)

def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------- 口径常量（与八门一致） ----------
NET_BIAS = 0.0104      # 预测净年化系统性高估（21 条对照实测）
RET_THRESHOLD = 0.45   # 预测保留度门槛（10 条对照 10/10 判对）
COV_THRESHOLD = 0.965  # 覆盖率门槛：0.95 + 0.015 安全余量（15 条真值对照 bias +0.005 / max +0.0152）


# ============================================================ 面板上下文


def load_context(panel_path: Path, config_path: Path) -> dict:
    """面板 → 八门合格行 → 风格 → 前向收益 → train/oos 切片。"""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    horizons = [int(v) for v in config["forward_returns"]["horizons"]]
    raw = pd.read_parquet(panel_path)
    clean = _eligible_panel(raw, config)
    clean = _build_styles(clean, config)
    enriched = _attach_forward_returns(clean, horizons)
    split = config["split"]
    train = _bounded_period(enriched, split["train_start"], split["train_end"], horizons)
    oos = _bounded_period(enriched, split["oos_start"], split["oos_end"], horizons)
    return {
        "config": config,
        "train": train,
        "oos": oos,
        "horizon": int(config["forward_returns"]["primary_horizon"]),
        "style_fields": ["size", "momentum", "volatility", "liquidity"],
        "min_xs": int(config["statistics"]["minimum_ic_cross_section"]),
        "rows": {"raw": len(raw), "eligible": len(clean), "train": len(train), "oos": len(oos)},
    }


# ============================================================ 保留度（去风格门）


def _rank_ic(a: pd.Series, b: pd.Series) -> float:
    if a.nunique() < 3 or b.nunique() < 3:
        return float("nan")
    return float(np.corrcoef(a.rank(), b.rank())[0, 1])


def retention_of(factor: pd.DataFrame, ctx: dict) -> dict:
    """factor: date/code/f。复刻 _neutralize_styles 的逐日回归，返回保留度。"""
    oos = ctx["oos"]
    fwd_col = f"forward_return_{ctx['horizon']}d"
    styles = ctx["style_fields"]
    min_xs = ctx["min_xs"]
    merged = oos[["date", "code", *styles, fwd_col]].merge(
        factor, on=["date", "code"], how="left"
    )
    raw_ics: list[float] = []
    res_ics: list[float] = []
    r2s: list[float] = []
    for _, sub in merged.groupby("date", sort=True):
        v = sub[["f", *styles, fwd_col]].dropna()
        if len(v) < min_xs:
            continue
        y = v["f"].astype(float)
        x = v[styles].astype(float)
        std = x.std(ddof=0).replace(0, np.nan)
        x = ((x - x.mean()) / std).dropna(axis=1)
        if x.empty or len(v) <= len(x.columns) + 1:
            continue
        matrix = np.column_stack([np.ones(len(x)), x.to_numpy()])
        beta, *_ = np.linalg.lstsq(matrix, y.loc[x.index].to_numpy(), rcond=None)
        err = y.loc[x.index].to_numpy() - matrix @ beta
        total = float(np.square(y.loc[x.index].to_numpy() - y.loc[x.index].mean()).sum())
        if total > 0:
            r2s.append(1.0 - float(np.square(err).sum()) / total)
        resid = pd.Series(err, index=x.index, dtype=float)
        rr = v.loc[x.index, fwd_col]
        raw_ics.append(_rank_ic(y.loc[x.index], rr))
        res_ics.append(_rank_ic(resid, rr))
    raw = float(np.nanmean(raw_ics)) if raw_ics else float("nan")
    res = float(np.nanmean(res_ics)) if res_ics else float("nan")
    return {
        "raw_ic": raw,
        "res_ic": res,
        "retention": abs(res / raw) if raw and not math.isnan(raw) else 0.0,
        "style_r2": float(np.mean(r2s)) if r2s else float("nan"),
        "n_days": len(raw_ics),
    }


# ============================================================ 成本门（多空组合）


def _direction_of(factor: pd.DataFrame, ctx: dict) -> float:
    """训练段 rank_ic 均值定方向（与八门一致）。"""
    train = ctx["train"]
    fwd_col = f"forward_return_{ctx['horizon']}d"
    merged = train[["date", "code", fwd_col]].merge(factor, on=["date", "code"], how="left")
    merged = merged.rename(columns={"f": "_fv"})
    ics = []
    for _, sub in merged[["date", "_fv", fwd_col]].dropna().groupby("date", sort=True):
        if len(sub) < ctx["min_xs"]:
            continue
        ics.append(_rank_ic(sub["_fv"], sub[fwd_col]))
    mean_ic = float(np.nanmean(ics)) if ics else float("nan")
    return 1.0 if mean_ic >= 0 else -1.0


def cost_of(factor: pd.DataFrame, ctx: dict, direction: float) -> dict:
    """复刻 _portfolio_metrics：5 分位多空、stride 调仓、成本 net = gross - turnover*cost。"""
    cfg = ctx["config"]
    pf = cfg["portfolio"]
    quantiles = int(pf["quantiles"])
    stride = int(pf["rebalance_stride"])
    cost = float(pf["cost"]["round_trip_total"])
    periods_per_year = float(pf["annual_trading_days"]) / stride
    oos = ctx["oos"]
    fwd_col = f"forward_return_{ctx['horizon']}d"
    tgt_col = f"target_date_{ctx['horizon']}d"
    merged = oos[["date", "code", fwd_col, tgt_col]].merge(factor, on=["date", "code"], how="left")
    dates = sorted(merged["date"].dropna().unique())[::stride]
    rows = []
    prev_long: set[str] | None = None
    prev_short: set[str] | None = None
    for date in dates:
        group = merged.loc[merged["date"] == date, ["code", "f", fwd_col, tgt_col]].dropna(
            subset=["code", "f", fwd_col]
        )
        if len(group) < quantiles:
            continue
        signal = direction * group["f"]
        bucket = pd.qcut(signal.rank(method="first"), quantiles, labels=False, duplicates="drop")
        long_codes = set(group.loc[bucket == quantiles - 1, "code"])
        short_codes = set(group.loc[bucket == 0, "code"])
        if not long_codes or not short_codes:
            continue
        gross = float(group.loc[group["code"].isin(long_codes), fwd_col].mean())
        gross -= float(group.loc[group["code"].isin(short_codes), fwd_col].mean())
        if prev_long is None or prev_short is None:
            turnover = 1.0
        else:
            lt = 1.0 - len(long_codes & prev_long) / max(len(prev_long), 1)
            st = 1.0 - len(short_codes & prev_short) / max(len(prev_short), 1)
            turnover = (lt + st) / 2.0
        rows.append((gross, turnover, gross - turnover * cost))
        prev_long, prev_short = long_codes, short_codes
    if not rows:
        return {"gross": float("nan"), "turnover": float("nan"), "net": float("nan"), "n": 0}
    arr = np.array(rows)
    n = len(arr)

    def ann(r: np.ndarray) -> float:
        return float(np.prod(1.0 + r) ** (periods_per_year / n) - 1.0) if (r > -1).all() else -1.0

    return {
        "gross": ann(arr[:, 0]),
        "turnover": float(arr[:, 1].mean()),
        "net": ann(arr[:, 2]),
        "n": n,
    }


def coverage_of(factor: pd.DataFrame, ctx: dict) -> dict:
    """复刻覆盖率门：OOS 段每个交易日「非空因子行数 / 当日合格面板行数」，取日均值。

    分母用八门合格面板（``_eligible_panel`` 之后、OOS 切片）当天的真实行数，
    与 gates.coverage.minimum_daily_ratio 分母口径一致。
    """
    oos = ctx["oos"]
    merged = oos[["date", "code"]].merge(factor, on=["date", "code"], how="left")
    denom = merged.groupby("date")["code"].nunique()
    numer = merged[merged["f"].notna()].groupby("date")["code"].nunique()
    joint = pd.concat([numer.rename("n"), denom.rename("d")], axis=1).dropna()
    if joint.empty:
        return {"coverage_mean": float("nan"), "coverage_min": float("nan")}
    ratio = joint["n"] / joint["d"]
    return {
        "coverage_mean": float(ratio.mean()),
        "coverage_min": float(ratio.min()),
    }


def screen_one(values: pd.Series, ctx: dict) -> dict:
    """一个因子列 → 各项指标 + 三道门判过标记。"""
    factor = values.rename("f").reset_index()
    direction = _direction_of(factor, ctx)
    out = retention_of(factor, ctx)
    out.update(cost_of(factor, ctx, direction))
    out.update(coverage_of(factor, ctx))
    out["direction"] = direction
    out["pred_net"] = out["net"] - NET_BIAS if not math.isnan(out["net"]) else float("nan")
    out["pass_retention"] = bool(out["retention"] >= RET_THRESHOLD)
    out["pass_cost"] = bool(out["pred_net"] > 0) if not math.isnan(out["pred_net"]) else False
    out["pass_coverage"] = bool(out["coverage_mean"] >= COV_THRESHOLD)
    out["pass_all"] = bool(out["pass_retention"] and out["pass_cost"] and out["pass_coverage"])
    return out


# ============================================================ 校准


def _truth_runs() -> dict[str, dict]:
    truth = {}
    for path in sorted(
        glob.glob(str(PROJECT_ROOT / "data/factor_lab/validation_runs_h20/*/validation_result.json"))
    ):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        pm = payload.get("portfolio") or {}
        if "net_annualized" not in pm:
            continue
        name = Path(path).parent.name
        gates = {g["name"]: g for g in payload.get("gates", [])}
        residual = (gates.get("residual_ic") or {}).get("actual") or {}
        if isinstance(residual, dict):
            retention = residual.get("retention")
        else:  # 老格式：直接是数值
            retention = residual
        truth[name] = {
            "gross": pm.get("gross_annualized"),
            "turnover": pm.get("mean_turnover"),
            "net": pm.get("net_annualized"),
            "status": payload.get("status"),
            "direction": payload.get("training", {}).get("direction"),
            "retention": retention,
        }
    return truth


def _match_truth(column: str, truth: dict[str, dict]) -> str | None:
    """缓存列名 → 真跑过的 run 名。两边都可能差一个 ``wq_`` 前缀或大小写。"""
    if column in truth:
        return column
    cand = column[3:] if column.startswith("wq_") else column
    if cand in truth:
        return cand
    lower = {k.lower(): k for k in truth}
    if cand.lower() in lower:
        return lower[cand.lower()]
    # 真值一侧带 wq_ 前缀（如 wq_alpha40），缓存列名是 alpha40
    return lower.get(f"wq_{cand}".lower())


def calibrate(frame: pd.DataFrame, truth: dict[str, dict], column_of: dict[str, str]) -> pd.DataFrame:
    """跟真跑过的结果对齐，报告 corr 与系统偏差。"""
    paired = []
    for _, row in frame.iterrows():
        run = _match_truth(row["factor"], truth)
        if run is None:
            continue
        t = truth[run]
        paired.append({
            "factor": row["factor"],
            "run": run,
            "pred_ret": row["retention"],
            "actual_ret": t["retention"],
            "pred_gross": row["gross"],
            "actual_gross": t["gross"],
            "pred_turnover": row["turnover"],
            "actual_turnover": t["turnover"],
            "pred_net": row["net"],
            "actual_net": t["net"],
            "pred_dir": row["direction"],
            "actual_dir": t["direction"],
            "status": t["status"],
        })
    cal = pd.DataFrame(paired)
    if cal.empty:
        return cal
    _log(f"calibrated {len(cal)} / {frame.shape[0]} against truth runs")
    for metric in ("ret", "gross", "turnover", "net"):
        p = cal[f"pred_{metric}"].astype(float)
        a = cal[f"actual_{metric}"].astype(float)
        m = p.notna() & a.notna()
        if int(m.sum()) < 5:
            continue
        _log(
            f"  {metric:9s} n={int(m.sum()):3d} corr={p[m].corr(a[m]):+.4f} "
            f"MAE={float((p[m]-a[m]).abs().mean()):.4f} bias={float((p[m]-a[m]).mean()):+.4f}"
        )
    dir_ok = int((cal["pred_dir"].astype(float) == cal["actual_dir"].astype(float)).sum())
    _log(f"  direction {dir_ok}/{len(cal)} 命中")
    net_ok = int(((cal["pred_net"] > 0) == (cal["status"] == "validated")).sum())
    _log(f"  net>0 vs validated {net_ok}/{len(cal)} 一致")
    return cal


# ============================================================ 主流程


def load_caches(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        frame = pd.read_parquet(p)
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame["code"] = frame["code"].astype(str)
        frames.append(frame)
    merged = frames[0]
    for extra in frames[1:]:
        merged = merged.merge(extra, on=["date", "code"], how="outer")
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description="选料事前筛选（保留度 + 成本门）")
    ap.add_argument("--cache", action="append", required=True,
                    help="宽表 parquet（date/code/<因子名列>），可传多次")
    ap.add_argument("--panel", default=str(PROJECT_ROOT / "runtime/l2/validation_panel.parquet"))
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs/validation_gates_h20_libs2.yaml"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runtime/l2/preflight.csv"))
    ap.add_argument("--calibrate", action="store_true", help="跟已跑过的八门结果对照")
    ap.add_argument("--only", default="", help="只算这些列（逗号分隔）")
    args = ap.parse_args()

    ctx = load_context(Path(args.panel), Path(args.config))
    _log(f"panel rows {ctx['rows']}")

    cache = load_caches(args.cache)
    columns = [c for c in cache.columns if c not in ("date", "code")]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        columns = [c for c in columns if c in want]
    _log(f"factor columns {len(columns)}")

    index = pd.MultiIndex.from_frame(cache[["date", "code"]])
    rows = []
    for i, col in enumerate(columns, 1):
        values = pd.Series(cache[col].to_numpy(), index=index, name=col)
        try:
            row = screen_one(values, ctx)
        except Exception as exc:  # 单列失败不拖垮整批
            _log(f"  !! {col}: {exc!r}")
            continue
        row["factor"] = col
        rows.append(row)
        if i % 25 == 0:
            _log(f"  screened {i}/{len(columns)}")

    frame = pd.DataFrame(rows)
    order = ["factor", "retention", "raw_ic", "res_ic", "style_r2", "gross", "turnover",
             "net", "pred_net", "coverage_mean", "coverage_min", "direction", "n", "n_days",
             "pass_retention", "pass_cost", "pass_coverage", "pass_all"]
    frame = frame[[c for c in order if c in frame.columns]]

    if args.calibrate:
        calibrate(frame, _truth_runs(), {})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    _log(f"wrote {out} rows={len(frame)}")
    _log(f"pass retention {int(frame['pass_retention'].sum())} / pass cost "
         f"{int(frame['pass_cost'].sum())} / pass coverage {int(frame['pass_coverage'].sum())} "
         f"/ pass all {int(frame['pass_all'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

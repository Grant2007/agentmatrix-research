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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_core.strategy_analytics.performance import analyze_window  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL = Path(r"C:\QuantResearch\qfs\factor-db\exports\qualified_pool.json")
DEFAULT_FACTOR_FILE = REPO_ROOT / "runtime" / "l2" / "gate_inputs" / "factor_values.parquet"
DEFAULT_PANEL = REPO_ROOT / "runtime" / "l2" / "validation_panel.parquet"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "validation_gates.yaml"
DEFAULT_OUT = REPO_ROOT / "runtime" / "l2" / "strategy_run"

MIN_LISTING_DAYS = 120
PANEL_COLUMNS = [
    "date", "code", "close", "volume", "is_st", "is_suspended",
    "limit_up", "limit_down", "listed_date", "de_listed_date", "index_return",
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
    factor_file: Path, names: list[str], panel: pd.DataFrame
) -> pd.DataFrame:
    """宽表：index=(date, code)，列=因子值 + close + index_return + daily_return。"""
    table = pq.read_table(factor_file, filters=[("factor_name", "in", names)])
    long = table.to_pandas()
    long["date"] = pd.to_datetime(long["date"]).dt.normalize().astype("datetime64[ns]")
    wide = long.pivot_table(
        index=["date", "code"], columns="factor_name", values="value", aggfunc="first"
    )
    if wide.index.names != ["date", "code"]:
        wide.index = wide.index.set_names(["date", "code"])

    frame = panel.copy()
    frame["daily_return"] = frame.groupby("code")["close"].pct_change()
    indexed = frame.set_index(["date", "code"])[["close", "index_return", "daily_return"]]
    merged = indexed.join(wide, how="left").sort_index()
    return merged


def orientation(signals: list[dict]) -> dict[str, int]:
    """验证器实际跑的方向：+1 表示因子值越大越该买。"""
    out: dict[str, int] = {}
    for entry in signals:
        used = str(entry.get("direction_used") or entry.get("direction") or "positive").lower()
        out[entry["name"]] = 1 if used.startswith("pos") else -1
    return out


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
    factor_file: Path = DEFAULT_FACTOR_FILE,
    panel_path: Path = DEFAULT_PANEL,
    config_path: Path = DEFAULT_CONFIG,
    out_dir: Path = DEFAULT_OUT,
    top_n: int = 50,
    stride: int | None = None,
    start: str | None = None,
) -> dict:
    entries, near_pass = load_pool(pool_path)
    pool = entries + near_pass
    if not pool:
        raise ValueError("qualified pool is empty")
    config = load_config(config_path)
    stride = int(stride or config["portfolio"]["rebalance_stride"])
    round_trip = float(config["portfolio"]["cost"]["round_trip_total"])
    oos_start = str(config["split"]["oos_start"])

    panel = eligible_panel(pd.read_parquet(panel_path, columns=PANEL_COLUMNS))
    frame = build_signal_frame(factor_file, [e["name"] for e in pool], panel)
    sign = orientation(pool)

    dates = np.array(sorted(frame.index.get_level_values("date").unique()))

    def window(first: str | None) -> np.ndarray:
        if not first:
            return dates
        return np.array([d for d in dates if pd.Timestamp(d) >= pd.Timestamp(first)])

    oriented = cross_section_scores(frame, [e["name"] for e in pool], sign)
    frame = frame.join(oriented.add_prefix("_o_"))

    entry_names = [e["name"] for e in entries]
    signals: list[dict] = []
    for entry in pool:
        name = entry["name"]
        column = f"_o_{name}"
        if column not in frame.columns:
            continue
        frame["_score"] = frame[column]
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
        frame["_score"] = frame[[f"_o_{n}" for n in members]].mean(axis=1, skipna=True)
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

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    headline = next(
        (s for s in signals if s["name"] == "composite_pool"),
        next((s for s in signals if s["kind"] == "composite"), signals[0]),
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
        "factor_file": str(factor_file),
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
        "signals": [{k: v for k, v in s.items() if k != "_backtest"} for s in signals],
        "notes": [
            "因子方向取验证器实跑的 direction_used，不是字典声明值",
            "多头等权 top_n：A 股无融券，不做空；与八门的多空五分位净年化不是同一个组合，两者不可直接比大小",
            "净值按日推进，持股当日无收益（退市/缺失）从当日分母剔除，不补 0",
            "调仓日选股、次日起计收益（t 日新名单从 t+1 才赚钱，成本记在 t 日），防偷看未来",
            "基准为面板 index_return 复利；策略/基准年化都在 summary 里，别拿总收益相减当年化超额",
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
    parser.add_argument("--factor-file", default=str(DEFAULT_FACTOR_FILE))
    parser.add_argument("--panel-file", default=str(DEFAULT_PANEL))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--start", default=None)
    args = parser.parse_args()
    summary = run(
        pool_path=Path(args.pool),
        factor_file=Path(args.factor_file),
        panel_path=Path(args.panel_file),
        config_path=Path(args.config),
        out_dir=Path(args.out),
        top_n=args.top_n,
        stride=args.stride,
        start=args.start,
    )
    print(
        "signals={} headline={} out={}".format(
            len(summary["signals"]), summary["headline_signal"], args.out
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

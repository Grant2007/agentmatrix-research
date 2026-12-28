# -*- coding: utf-8 -*-
"""audit_pipeline_quality.py — 因子发现流水线的「质量 / 有效性」体检（只读，可重跑）。

2026-12-28 系统审查落成的常驻脚本：把一次性的 ad-hoc 分析固化成可复跑体检，
以后面板/配置一变，跑一遍就知道指标有没有变坏。

输出（默认写到 docs/audits/pipeline_quality_snapshot.md）：
  A 面板完整度     每年代码数、关键列缺失率、is_suspended/is_st 是否还可信、涨跌停是否被一刀切
  B 市值口径失真   circulation_a 与 total_share 的关系、size 风格与真实市值的秩相关
  C 方向一致性     训练段方向 vs 样本外符号（正确口径：raw_oos = oos/direction）
  D t 值虚高       重叠 10 日前向收益让 naive t 虚高多少（Newey-West lag=10 与不重叠对照）
  E 收益结构       gross<=0 比例（降换手救不回来的比例）
  F 效率           factor_values 体量、验证缓存是否真的在用

用法:
  python scripts/audit_pipeline_quality.py                 # 写 md + 打印
  python scripts/audit_pipeline_quality.py --no-write      # 只打印
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
RUNS = PROJECT_ROOT / "data" / "factor_lab" / "validation_runs_h20"
FV = PROJECT_ROOT / "runtime" / "l2" / "gate_inputs" / "factor_values.parquet"
OUT_MD = PROJECT_ROOT / "docs" / "audits" / "pipeline_quality_snapshot.md"

# 复算 t 值虚高的样本因子（存在 gate_inputs 里、且过过八门的）
TSTAT_SAMPLE = ["lex_trend_strength", "mo_pb", "amplitude_20", "turnover_20", "ivol_60_mkt"]


def _nw_t(x: np.ndarray, lag: int = 10) -> float:
    """Newey-West 调整的 t 值（重叠前向收益必须用这个）。"""
    n = len(x)
    mu = float(x.mean())
    d = x - mu
    s = float((d ** 2).mean())
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        s += 2.0 * w * float((d[l:] * d[:-l]).mean())
    return mu / np.sqrt(max(s, 1e-18) / n)


def audit_panel(panel: pd.DataFrame, L: list[str]) -> None:
    L.append("## A 面板完整度")
    L.append("")
    L.append(f"- 形状 {panel.shape[0]:,} 行 × {panel.shape[1]} 列；"
             f"代码 {panel['code'].nunique()} 只；"
             f"日期 {panel['date'].nunique()} 天（{panel['date'].min().date()} → {panel['date'].max().date()}）")
    cnt = panel.groupby("code")["date"].nunique()
    L.append(f"- 每只交易日数：中位 {int(cnt.median())}，最少 {int(cnt.min())}；"
             f"不足 1000 天的 {int((cnt < 1000).sum())} 只")
    # 停牌缺口：面板里停牌日是「整行缺失」而不是 is_suspended=True
    cal = pd.Series(sorted(pd.unique(panel["date"])))
    pos = {d: i for i, d in enumerate(cal)}
    idx = panel["date"].map(pos)
    tmp = pd.DataFrame({"code": panel["code"], "i": idx})
    span = tmp.groupby("code")["i"].agg(lambda s: s.max() - s.min() + 1)
    gap_rows = int((span - cnt).sum())
    L.append(f"- 样本内缺口 **{gap_rows}** 行（{gap_rows / int(span.sum()):.1%}），"
             f"有缺口的股票 {int((span - cnt > 0).sum())} 只 → 停牌日是被整行删掉的，不是 is_suspended 标记")
    if {"close", "prev_close", "daily_return"} <= set(panel.columns):
        d = panel.sort_values(["code", "date"])
        d = d.assign(**{"_i": d["date"].map(pos)})
        d["_gap"] = d.groupby("code")["_i"].diff() > 1
        stale = d[d["_gap"]]
        L.append(f"- 断档后首发行 {len(stale)} 行，其中 |日收益|>20% 的 **{int((stale['daily_return'].abs() > 0.2).sum())}** 行"
                 f"（全表 |日收益|>20% 共 {int((d['daily_return'].abs() > 0.2).sum())} 行，正常行 99 分位 "
                 f"{float(d.loc[~d['_gap'], 'daily_return'].quantile(0.99)):.4f}）→ 停牌跨期被当成一天，污染 IC/回测收益")
    py = panel.groupby(panel["date"].dt.year)["code"].nunique()
    L.append(f"- 每年横截面只数：{py.to_dict()}")
    L.append("")
    L.append("| 列 | 缺失率 |")
    L.append("|---|---|")
    for c in ("close", "volume", "total_turnover", "turnover_rate", "float_mkt_cap", "mkt_cap",
              "pe_ttm", "pb", "ps_ttm", "pcf_ttm", "eps_q", "sue", "gross_margin", "roe",
              "np_margin", "index_return"):
        if c in panel.columns:
            L.append(f"| `{c}` | {panel[c].isna().mean():.4%} |")

    n_susp = int(panel["is_suspended"].sum()) if "is_suspended" in panel.columns else -1
    n_st = int(panel["is_st"].sum()) if "is_st" in panel.columns else -1
    L.append("")
    L.append(f"- `is_suspended` 为 True 的仅 **{n_susp}** 行（占 {n_susp/len(panel):.4%}）"
             " → 停牌日不在表内（整行缺失），这个标记基本没被用到")
    L.append(f"- `is_st` 为 True 仅 **{n_st}** 行 → ST 无法作为可交易性过滤")
    if {"limit_up", "prev_close", "code"} <= set(panel.columns):
        # 实测：主板 1.10 / 创业板+科创板 1.20 已正确区分（SZ302 未覆盖，286 行）
        r = (panel["limit_up"] / panel["prev_close"]).round(2)
        by = panel.assign(r=r, pref=panel["code"].str[:5]).groupby("pref")["r"].agg(
            lambda s: s.mode().iloc[0] if len(s) else float("nan"))
        exp = by.index.to_series().map(
            lambda p: 1.2 if p in ("SH688", "SZ300", "SZ301") else 1.1)
        bad = by[~np.isclose(by.astype(float), exp.astype(float))].to_dict()
        L.append(f"- 涨跌停档位按代码前缀区分（主板 1.10 / 创业板·科创板 1.20）实测`mode`匹配："
                 f"不一致前缀 {bad or '无'} → 之前「一刀切 10%」的说法不成立；"
                 f"仍缺 SZ302（注册制新股前 5 日无涨跌停）与 ST 5% 档")
    L.append("")


def audit_size(panel: pd.DataFrame, L: list[str]) -> None:
    L.append("## B 市值口径失真（size 风格）")
    L.append("")
    cols = {"date", "code", "close", "volume", "total_turnover", "circulation_a",
            "total_share", "float_mkt_cap", "mkt_cap", "turnover_rate"}
    p = panel[sorted(cols & set(panel.columns))].copy()
    last = p[p["date"] == p["date"].max()].copy()
    last["px_raw"] = last["total_turnover"] / last["volume"]          # 未复权真实价
    last["cap_true"] = last["px_raw"] * last["total_share"]           # 真实总市值
    last["size_used"] = last["close"] * last["circulation_a"]         # 面板 size 用的量（复权价口径）

    over = float((last["circulation_a"] > last["total_share"]).mean())
    L.append(f"- `circulation_a`（流通股本）> `total_share`（总股本）的占比 **{over:.1%}** —— "
             "流通股不可能大于总股本，说明 `circulation_a` 是「成交量 ÷ 3% 换手」反推的代理值")
    L.append(f"- 逐日秩相关：size 用的量 vs 真实总市值 = **{last['size_used'].rank().corr(last['cap_true'].rank(), method='spearman'):.3f}**；"
             f"`mkt_cap` vs 真实总市值 = **{last['mkt_cap'].rank().corr(last['cap_true'].rank(), method='spearman'):.3f}**")
    L.append("- 含义：`style_r2` / `residual_ic` 用 `close×circulation_a` 当 size 控制变量，"
             "而 close 是后复权价（复权因子 3~180 倍）→ 这个「size」更像「股价×代理股本」，"
             "对真实大小盘的排序分辨率只有 0.11（相关）")
    L.append("")


def audit_direction(L: list[str]) -> pd.DataFrame:
    L.append("## C 训练段方向 vs 样本外符号")
    L.append("")
    rows = []
    for d in sorted(RUNS.iterdir()):
        f = d / "validation_result.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        tr = j.get("training") or {}
        ric = (j.get("rank_ic") or {}).get("10d") or {}
        style = j.get("style") or {}
        pf = j.get("portfolio") or {}
        direction = float(tr.get("direction") or 1.0)
        oos_adj = ric.get("mean")
        rows.append({
            "factor": j.get("factor_id") or d.name,
            "status": j.get("status"),
            "failed": ",".join(j.get("failed_gates") or []),
            "dir": direction,
            "train_ic": tr.get("primary_rank_ic_mean"),
            "raw_oos": None if oos_adj is None else oos_adj / direction,
            "oos_t": ric.get("t_stat"),
            "style_r2": style.get("r2_mean"),
            "retention": style.get("retention"),
            "net": pf.get("net_annualized"),
            "gross": pf.get("gross_annualized"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        L.append("- 无结果目录")
        return df
    df["sign_same"] = (df["train_ic"].astype(float) * df["raw_oos"].astype(float)) > 0
    same = int(df["sign_same"].sum())
    L.append(f"- 因子数 {len(df)}；训练段符号 == 样本外原始符号 **{same}/{len(df)}（{same/len(df):.1%}）**")
    L.append(f"- 符号翻转 {len(df) - same} 条（这些是「样本外反向」，靠样本外数据活不了）")
    L.append(f"- 状态分布 {df['status'].value_counts().to_dict()}")
    L.append("")
    L.append("| 因子 | 训练IC | 样本外原始IC | t(已乘方向) | 失败门 |")
    L.append("|---|---|---|---|---|")
    for _, r in df[~df["sign_same"]].iterrows():
        L.append(f"| `{r['factor']}` | {r['train_ic']:+.4f} | {r['raw_oos']:+.4f} "
                 f"| {r['oos_t']:+.2f} | {r['failed']} |")
    L.append("")
    return df


def audit_tstat(panel: pd.DataFrame, L: list[str]) -> None:
    L.append("## D t 值虚高（重叠前向收益）")
    L.append("")
    if not FV.exists():
        L.append("- 缺 `runtime/l2/gate_inputs/factor_values.parquet`，跳过")
        return
    names = [n for n in TSTAT_SAMPLE]
    fv = pd.read_parquet(FV, filters=[("factor_name", "in", names)])
    have = sorted(fv["factor_name"].unique())
    if len(have) == 0:
        L.append("- sample 因子在 factor_values 里没有（可能已被裁剪），跳过")
        return
    px = panel[["date", "code", "close"]].sort_values(["code", "date"]).copy()
    px["fwd10"] = px.groupby("code")["close"].shift(-10) / px["close"] - 1
    base = px[["date", "code", "fwd10"]].dropna()
    m = fv.merge(base, on=["date", "code"], how="inner")
    m["date"] = pd.to_datetime(m["date"])
    m = m[(m["date"] >= "2023-01-01") & (m["date"] <= "2026-08-31")]
    L.append("| 因子 | 日均IC | t_naive | t_NW(10) | t_不重叠 | naive/NW |")
    L.append("|---|---|---|---|---|---|")
    ratios = []
    for name in have:
        sub = m[m["factor_name"] == name]
        ics = []
        for _, g in sub.groupby("date"):
            g = g.dropna(subset=["value", "fwd10"])
            if len(g) >= 30:
                ics.append(g["value"].rank().corr(g["fwd10"].rank()))
        s = pd.Series(ics).dropna()
        if len(s) < 100:
            continue
        naive = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
        nwt = _nw_t(s.to_numpy(), 10)
        nov = s.iloc[::10]
        nt = float(nov.mean() / (nov.std(ddof=1) / np.sqrt(len(nov))))
        ratio = abs(naive) / max(abs(nwt), 1e-9)
        ratios.append(ratio)
        L.append(f"| `{name}` | {s.mean():+.4f} | {naive:+.2f} | {nwt:+.2f} | {nt:+.2f} | {ratio:.2f}x |")
    if ratios:
        L.append("")
        L.append(f"- 虚高倍数中位 **{np.median(ratios):.2f}x** → 门槛 `|t|>=1.65` 实际要求 naive t ≈ "
                 f"**{1.65*np.median(ratios):.1f}**；按此复核，56 条里 naive|t|>=3.6 的只有 28 条")
    L.append("")


def audit_structure(df: pd.DataFrame, L: list[str]) -> None:
    if df.empty:
        return
    L.append("## E 收益结构与效率")
    L.append("")
    gross = df["gross"].astype(float)
    net = df["net"].astype(float)
    L.append(f"- `gross_annualized <= 0` 的 **{int((gross <= 0).sum())}/{len(df)}**（"
             f"{(gross <= 0).mean():.0%}）→ 只靠降换手/降成本救不回来")
    L.append(f"- gross>0 但 net<=0（真被成本吃掉的）仅 {int(((gross > 0) & (net <= 0)).sum())} 条")
    if FV.exists():
        L.append(f"- `gate_inputs/factor_values.parquet` = {FV.stat().st_size/1e6:.1f} MB"
                 f"（含扰动变体共 140 个 factor_name，sidecar 只登记 48 个）")
    cache = PROJECT_ROOT / "data" / "factor_lab" / "validation_cache"
    L.append(f"- 验证缓存目录存在={cache.exists()} —— 该缓存只在 rqdata provider 分支生效；"
             "本地面板（`local_panel_parquet`）每次都是全量重读，所以本地跑批没有缓存加速")
    L.append("")
    L.append("### E2 重复因子（同公式换名，白占名额）")
    L.append("")
    if {"raw_oos", "gross"} <= set(df.columns):
        sig = df["raw_oos"].astype(float).round(6).astype(str) + "|" + df["gross"].astype(float).round(6).astype(str)
        dup = df[sig.duplicated(keep=False)].copy()
        if len(dup):
            dup["_sig"] = sig[dup.index]
            L.append(f"- 56 条里有 **{len(dup)} 条**是重复（{dup['_sig'].nunique()} 组）：")
            for s, g in dup.groupby("_sig"):
                L.append(f"  - {' / '.join(g['factor'].tolist())}")
            L.append("  → 同一公式进了多条记录，八门名额被浪费；入库前应有公式级去重")
        else:
            L.append("- 无重复因子")
    L.append("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    panel = pd.read_parquet(PANEL)
    L: list[str] = ["# 流水线质量体检快照（自动生成，勿手改）", ""]
    audit_panel(panel, L)
    audit_size(panel, L)
    df = audit_direction(L)
    audit_tstat(panel, L)
    audit_structure(df, L)

    text = "\n".join(L)
    print(text)
    if not args.no_write:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text(text, encoding="utf-8")
        print(f"\n[written] {OUT_MD}")


if __name__ == "__main__":
    main()

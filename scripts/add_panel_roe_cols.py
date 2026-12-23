# -*- coding: utf-8 -*-
"""Add quarterly ROE + net profit margin to the L2 validation panel.

Why: dictionary `mo_roe` (季度 ROE 均值) and `mo_np_margin` (季度销售净利率)
are marked std_in_panel and were "computable", but the 28-column panel carried
no ROE and no net margin column at all — the claim was backed by nothing, and
those two factors could never enter the eight gates.

Source: akshare `stock_yjbb_em(date=<quarter end>)` (东财业绩报表).
    ROE        → `净资产收益率`      (%, quarterly, cumulative YTD)
    净利率     → `净利润-净利润` / `营业总收入-营业总收入` * 100   (computed here;
                 the vendor table has no ready-made 销售净利率 column)
    Both use `最新公告日期` for PIT.

PIT alignment: each quarter row carries 最新公告日期; the daily panel takes the
latest quarter whose announcement date <= the trading date (merge_asof
backward), so no future quarter leaks into a past day.  Same method as
add_panel_gross_margin_cols.py / add_panel_eps_cols.py.

Columns added:
    roe        quarterly ROE in percent (vendor 净资产收益率)
    np_margin  quarterly net profit margin in percent (净利润 / 营业总收入)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "ak_yjbb"

NEW_COLS = ["roe", "np_margin"]
PROVENANCE = {
    "roe": "akshare stock_yjbb_em 净资产收益率(季度，%) — real vendor, PIT by 公告日",
    "np_margin": "akshare stock_yjbb_em 净利润/营业总收入(季度，%) — real vendor, PIT by 公告日",
}

# panel starts 2020-01-02; start a year early so early days inherit a quarter
START_YEAR, END_YEAR = 2019, 2026

REQ = ["股票代码", "净资产收益率", "净利润-净利润", "营业总收入-营业总收入", "最新公告日期"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quarters() -> list[str]:
    out = []
    for year in range(START_YEAR, END_YEAR + 1):
        for md in ("0331", "0630", "0930", "1231"):
            out.append(f"{year}{md}")
    return out


def fetch_quarter(quarter: str) -> pd.DataFrame | None:
    """One akshare call per quarter, cached on disk."""
    import akshare as ak

    path = CACHE / f"{quarter}.csv"
    if path.is_file() and path.stat().st_size > 100:
        df = pd.read_csv(path, dtype=str)
    else:
        try:
            raw = ak.stock_yjbb_em(date=quarter)
        except Exception as exc:  # noqa: BLE001
            print(f"  {quarter}: FAIL {type(exc).__name__} {str(exc)[:80]}")
            return None
        if raw is None or raw.empty or any(c not in raw.columns for c in REQ):
            print(f"  {quarter}: empty")
            return None
        df = raw[REQ].copy()
        df.columns = ["code", "roe", "np", "revenue", "pub_date"]
        df.to_csv(path, index=False, encoding="utf-8")

    df = df.copy()
    df["quarter"] = quarter
    df["stat_date"] = pd.to_datetime(quarter, format="%Y%m%d")
    for c in ("roe", "np", "revenue"):
        df[c] = pd.to_numeric(df[c].astype(str).str.rstrip("%"), errors="coerce")
    df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
    # net margin = 净利润 / 营业总收入; revenue must be non-zero (0 rows exist)
    df["np_margin"] = np.where(
        df["revenue"] > 0, df["np"] / df["revenue"] * 100.0, np.nan,
    )
    return df[df["roe"].notna() | df["np_margin"].notna()]


def build_quarterly() -> pd.DataFrame:
    frames = []
    for q in quarters():
        df = fetch_quarter(q)
        if df is not None:
            frames.append(df)
    if not frames:
        raise SystemExit("no quarterly ROE/margin retrieved")
    q_all = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["code", "quarter"])
    q_all["pub_date"] = q_all["pub_date"].fillna(q_all["stat_date"] + pd.Timedelta(days=60))
    return q_all.dropna(subset=["pub_date"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="inspect N codes only, no write")
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    q = build_quarterly()
    print(f"quarterly rows={len(q)} codes={q['code'].nunique()} in {time.time() - t0:.0f}s")

    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    if args.limit:
        panel = panel[panel["code"].isin(sorted(panel["code"].unique())[: args.limit])].copy()

    q["code_panel"] = np.where(
        q["code"].str.startswith(("6", "9")), "SH" + q["code"],
        np.where(q["code"].str.startswith(("0", "2", "3")), "SZ" + q["code"], "BJ" + q["code"]),
    )
    take = q[["code_panel", "pub_date", "roe", "np_margin"]].sort_values("pub_date")
    take["pub_date"] = take["pub_date"].astype("datetime64[ns]")
    panel["date"] = panel["date"].astype("datetime64[ns]")

    panel = panel.sort_values("date")
    for c in NEW_COLS:
        if c in panel.columns:
            panel = panel.drop(columns=[c])
    merged = pd.merge_asof(
        panel,
        take.rename(columns={"code_panel": "code"}),
        left_on="date", right_on="pub_date", by="code", direction="backward",
    )

    stats = {
        "rows": int(len(merged)),
        "codes": int(merged["code"].nunique()),
        "nonnull_pct": {c: round(float(merged[c].notna().mean() * 100), 1) for c in NEW_COLS},
        "roe_range": f"{merged['roe'].min():.2f} .. {merged['roe'].max():.2f}",
        "np_margin_range": f"{merged['np_margin'].min():.2f} .. {merged['np_margin'].max():.2f}",
        "quarters_covered": f"{q['stat_date'].min().date()} .. {q['stat_date'].max().date()}",
        "limit": args.limit,
    }
    print(json.dumps(stats, ensure_ascii=False))
    if args.limit:
        return

    out = merged.drop(columns=["pub_date"]).sort_values(["date", "code"]).reset_index(drop=True)
    out.to_parquet(PANEL, index=False)

    sc = Path(str(PANEL) + ".json")
    sidecar = json.loads(sc.read_text(encoding="utf-8"))
    sidecar.setdefault("field_provenance", {}).update(PROVENANCE)
    sidecar["row_count"] = int(len(out))
    sidecar["sha256"] = _sha256(PANEL)
    sidecar["columns"] = list(out.columns)
    sc.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written ->", PANEL, "cols:", len(out.columns))


if __name__ == "__main__":
    main()

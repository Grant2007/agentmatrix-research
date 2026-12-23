# -*- coding: utf-8 -*-
"""Add quarterly EPS + SUE to the L2 validation panel (六期 A).

Why: `inter_mom_sue` is marked qualified_candidate but was never gate-tested —
it needs standardized earnings surprise (SUE), and the 22-col panel has no EPS.
Without it the dict claims "no human review needed" for an unvalidated factor.

Source: akshare `stock_yjbb_em(date=<quarter end>)` (东财业绩报表), one call per
quarter, cached under runtime/l2_real/ak_eps/<quarter>.csv.  `每股收益` is the
cumulative YTD figure → differenced within the year to get single-quarter EPS.

PIT alignment: each quarter row carries `最新公告日期`; the daily panel takes the
latest quarter whose announcement date <= the trading date (merge_asof), so no
future quarter leaks into a past day.

Columns added:
    eps_q   single-quarter EPS (RMB/share)
    sue     (eps_q - eps_q[t-4]) / σ(8 quarters of that change, shifted 1)

SUE is computed per code on the quarterly grid, not on the daily grid: the
series is piecewise constant over the daily panel, so a daily rolling std would
collapse to ±1.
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
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "ak_eps"

NEW_COLS = ["eps_q", "sue"]
PROVENANCE = {
    "eps_q": "akshare stock_yjbb_em 季度每股收益(累计值逐年差分) — real vendor, PIT by 公告日",
    "sue": "季度 SUE = (eps_q - eps_q[t-4]) / std(前8季变动)，按公告日 forward-fill",
}

START_YEAR, END_YEAR = 2017, 2026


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
        if raw is None or raw.empty or "每股收益" not in raw.columns:
            print(f"  {quarter}: empty")
            return None
        df = raw[["股票代码", "每股收益", "最新公告日期"]].copy()
        df.columns = ["code", "eps", "pub_date"]
        df.to_csv(path, index=False, encoding="utf-8")

    df = df.copy()
    df["quarter"] = quarter
    df["stat_date"] = pd.to_datetime(quarter, format="%Y%m%d")
    df["eps"] = pd.to_numeric(df["eps"], errors="coerce")
    df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
    return df[df["eps"].notna()]


def build_quarterly() -> pd.DataFrame:
    frames = []
    for q in quarters():
        df = fetch_quarter(q)
        if df is not None:
            frames.append(df)
    if not frames:
        raise SystemExit("no quarterly EPS retrieved")
    q_all = pd.concat(frames, ignore_index=True)
    q_all = q_all.drop_duplicates(subset=["code", "quarter"])

    # cumulative YTD -> single quarter (within the same calendar year)
    q_all["year"] = q_all["stat_date"].dt.year
    q_all["qidx"] = q_all["stat_date"].dt.quarter
    q_all = q_all.sort_values(["code", "stat_date"])
    prev = q_all.groupby(["code", "year"])["eps"].shift(1)
    q_all["eps_q"] = np.where(q_all["qidx"] == 1, q_all["eps"], q_all["eps"] - prev)

    # SUE on the quarterly grid: year-over-year change / its trailing dispersion
    q_all = q_all.sort_values(["code", "stat_date"])
    chg = q_all.groupby("code")["eps_q"].diff(4)
    sigma = chg.groupby(q_all["code"]).rolling(8, min_periods=4).std().shift(1)
    sigma = sigma.reset_index(level=0, drop=True)
    q_all["sue"] = np.where(sigma > 0, chg / sigma, np.nan)
    # PIT: a quarter is only public from its announcement date onward
    q_all["pub_date"] = q_all["pub_date"].fillna(q_all["stat_date"] + pd.Timedelta(days=45))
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

    # panel codes look like SH600000; akshare gives bare 600000
    q["code_panel"] = np.where(
        q["code"].str.startswith(("6", "9")), "SH" + q["code"],
        np.where(q["code"].str.startswith(("0", "2", "3")), "SZ" + q["code"], "BJ" + q["code"]),
    )
    take = q[["code_panel", "pub_date", "eps_q", "sue"]].sort_values("pub_date")
    take["pub_date"] = take["pub_date"].astype("datetime64[ns]")
    panel["date"] = panel["date"].astype("datetime64[ns]")

    panel = panel.sort_values("date")
    merged = pd.merge_asof(
        panel,
        take.rename(columns={"code_panel": "code"}),
        left_on="date", right_on="pub_date", by="code", direction="backward",
    )

    stats = {
        "rows": int(len(merged)),
        "codes": int(merged["code"].nunique()),
        "nonnull_pct": {c: round(float(merged[c].notna().mean() * 100), 1) for c in NEW_COLS},
        "eps_quarters_covered": f"{q['stat_date'].min().date()} .. {q['stat_date'].max().date()}",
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

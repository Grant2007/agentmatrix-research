# -*- coding: utf-8 -*-
"""Audit `runtime/l2_real/bs_min5/*.csv` against the L2 panel before merging.

Why this exists: baostock answers with a partially-truncated stream
(`Error -3/-5 while decompressing data`, `接收数据异常`) while still returning
`error_code == "0"`.  `add_panel_min_vol_std_cols.py` treats ANY existing cache
file as complete (size > 40 bytes), so a silently truncated file is never
re-fetched and `min_vol_std` stays empty for the whole tail of that code —
a gap that only shows up as extra NaN in the merged panel.

Usage:
  python scripts/audit_min_vol_std_cache.py            # report only
  python scripts/audit_min_vol_std_cache.py --delete    # drop bad files so the
                                                       # fetch script refetches them
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "bs_min5"
# a file may stop slightly early (suspensions) but not by months
MIN_BARS_OK = 40


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true", help="remove bad cache files")
    ap.add_argument("--min-coverage", type=float, default=0.98,
                    help="cache days / panel days for that code must reach this")
    ap.add_argument("--max-gap-days", type=int, default=15,
                    help="tolerated lag between cache tail and panel tail (calendar-ish)")
    args = ap.parse_args()

    panel = pd.read_parquet(PANEL, columns=["date", "code"])
    panel["date"] = panel["date"].astype(str).str.replace("-", "")
    span = panel.groupby("code")["date"].agg(["min", "max", "count"])

    files = sorted(glob.glob(str(CACHE / "*.csv")))
    bad, missing, ok = [], [], 0
    for code, row in span.iterrows():
        p = CACHE / f"{code}.csv"
        if not p.is_file():
            missing.append(code)
            continue
        df = pd.read_csv(p, dtype={"date": str})
        if df.empty:
            bad.append({"code": code, "why": "empty", "cache_days": 0})
            continue
        first, last = df["date"].min(), df["date"].max()
        cover = len(df) / max(int(row["count"]), 1)
        med_bars = float(pd.to_numeric(df["n_bars"], errors="coerce").median())
        reasons = []
        if cover < args.min_coverage:
            reasons.append(f"coverage {cover:.2f}")
        # flag a tail that is 2+ calendar months behind the panel's last row
        if (int(row["max"][:6]) - int(last[:6])) >= 2:
            reasons.append(f"tail {last} << panel {row['max']}")
        if med_bars < MIN_BARS_OK:
            reasons.append(f"median n_bars {med_bars:.0f}")
        if reasons:
            bad.append({"code": code, "why": "; ".join(reasons),
                        "cache_days": int(len(df)), "cache_first": first,
                        "cache_last": last, "panel_last": str(row["max"]),
                        "coverage": round(float(cover), 3)})
        else:
            ok += 1

    out = {
        "cache_files": len(files),
        "panel_codes": int(len(span)),
        "ok": ok,
        "bad": bad,
        "missing": missing,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.delete and bad:
        for b in bad:
            (CACHE / f"{b['code']}.csv").unlink(missing_ok=True)
        print(f"deleted {len(bad)} bad cache files -> refetch will pick them up")


if __name__ == "__main__":
    main()

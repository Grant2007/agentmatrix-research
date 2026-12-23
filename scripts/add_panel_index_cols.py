# -*- coding: utf-8 -*-
"""Add `index_return` to the L2 validation panel (① 补面板字段, 2026-12-23 七期 B).

Why: `IVOL_60_MKT` (market-model idiosyncratic vol) is blocked on an index return
series — the panel has only stock columns.

Source: qlib cn_data binaries (no qlib.init, no network):
    C:/QuantResearch/agentmatrix-research/data/qlib/cn_data
      calendars/day.txt
      features/sh000300/adjclose.day.bin     (CSI 300, the market proxy)

`close.day.bin` for the index carries 1.0 padding early on, so `adjclose` is the
series used.  Index levels are not dividend-adjusted per stock — no rescaling.

Idempotent: `index_return` is recomputed on every run (same values).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
QLIB_ROOT = Path(r"C:\QuantResearch\agentmatrix-research\data\qlib\cn_data")
CALENDAR = QLIB_ROOT / "calendars" / "day.txt"
BIN = QLIB_ROOT / "features" / "sh000300" / "adjclose.day.bin"

NEW_COL = "index_return"
PROVENANCE = {
    NEW_COL: "qlib cn_data features/sh000300/adjclose pct_change (CSI 300) — real vendor",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only inspect N codes, do not write")
    args = ap.parse_args()

    calendar = [d.strip() for d in CALENDAR.read_text(encoding="utf-8").splitlines() if d.strip()]
    cal_index = {d: i for i, d in enumerate(calendar)}
    levels = np.fromfile(BIN, dtype="<f4").astype("f8")
    off = len(calendar) - len(levels)
    if off < 0 or len(levels) < 2:
        raise SystemExit(f"index series does not fit the calendar: cal={len(calendar)} bin={len(levels)}")
    # index level per calendar day (NaN before the series starts)
    full = np.full(len(calendar), np.nan)
    full[off:] = levels
    ret = np.full(len(calendar), np.nan)
    ret[1:] = full[1:] / full[:-1] - 1.0
    by_date = pd.Series(ret, index=calendar)

    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    dates = panel["date"].dt.strftime("%Y-%m-%d")
    if dates.map(cal_index).isna().any():
        raise SystemExit("panel dates missing from the qlib calendar")
    panel[NEW_COL] = dates.map(by_date).astype("f8")

    if args.limit:
        panel = panel[panel["code"].isin(sorted(panel["code"].unique())[: args.limit])].copy()

    r = panel[NEW_COL].dropna()
    stats = {
        "rows": int(len(panel)),
        "nonnull_pct": round(float(panel[NEW_COL].notna().mean()) * 100, 1),
        "date_pct": round(
            float(panel.loc[panel[NEW_COL].notna(), "date"].nunique() / panel["date"].nunique() * 100), 1
        ),
        "mean_bp": round(float(r.mean()) * 1e4, 1),
        "min_pct": round(float(r.min()) * 100, 2),
        "max_pct": round(float(r.max()) * 100, 2),
        "offset": int(off),
        "limit": args.limit,
    }
    print(json.dumps(stats, ensure_ascii=False))
    if args.limit:
        return

    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)
    panel.to_parquet(PANEL, index=False)
    sc = Path(str(PANEL) + ".json")
    sidecar = json.loads(sc.read_text(encoding="utf-8"))
    sidecar.setdefault("field_provenance", {}).update(PROVENANCE)
    sidecar["row_count"] = int(len(panel))
    sidecar["sha256"] = _sha256(PANEL)
    sc.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written ->", PANEL)
    print("cols:", len(panel.columns))


if __name__ == "__main__":
    main()

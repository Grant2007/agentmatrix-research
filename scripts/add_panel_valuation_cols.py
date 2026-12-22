# -*- coding: utf-8 -*-
"""Add baostock daily valuation columns to the L2 validation panel.

Why: 30 of 124 factors need valuation/financial fields; `std_in_panel` is all-or-nothing
per factor, so a missing `pe_ttm`/`pb` blocks an otherwise computable factor.

Source: baostock query_history_k_data_plus fields peTTM, pbMRQ, psTTM, pcfNcfTTM
(real vendor data, PIT by publication; cached per code under runtime/l2_real/bs_val).

Usage:
    python scripts/add_panel_valuation_cols.py            # full run (cached after first)
    python scripts/add_panel_valuation_cols.py --limit 5  # smoke test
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
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "bs_val"

FIELDS = "date,peTTM,pbMRQ,psTTM,pcfNcfTTM"
RENAME = {"peTTM": "pe_ttm", "pbMRQ": "pb", "psTTM": "ps_ttm", "pcfNcfTTM": "pcf_ttm"}
NEW_COLS = list(RENAME.values())
PROVENANCE = {
    "pe_ttm": "baostock peTTM (daily, raw vendor)",
    "pb": "baostock pbMRQ (daily, raw vendor)",
    "ps_ttm": "baostock psTTM (daily, raw vendor)",
    "pcf_ttm": "baostock pcfNcfTTM (daily, raw vendor)",
}


def _sym(code: str) -> str:
    return f"{code[:2].lower()}.{code[2:]}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(code: str, start: str, end: str, bs) -> pd.DataFrame | None:
    path = CACHE / f"{_sym(code)}.csv"
    if path.is_file() and path.stat().st_size > 40:
        df = pd.read_csv(path, dtype=str)
    else:
        rs = bs.query_history_k_data_plus(
            _sym(code), FIELDS, start_date=start, end_date=end,
            frequency="d", adjustflag="3",
        )
        if rs.error_code != "0":
            return None
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=rs.fields)
        CACHE.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in RENAME:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.rename(columns=RENAME)[["date"] + NEW_COLS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    panel = pd.read_parquet(PANEL)
    codes = sorted(panel["code"].unique())
    if args.limit:
        codes = codes[: args.limit]
    start = panel["date"].min().strftime("%Y-%m-%d")
    end = panel["date"].max().strftime("%Y-%m-%d")

    import baostock as bs

    bs.login()
    frames, missing = [], []
    t0 = time.time()
    for i, code in enumerate(codes, 1):
        try:
            df = fetch(code, start, end, bs)
        except Exception:
            df = None
        if df is None:
            missing.append(code)
            continue
        df["code"] = code
        frames.append(df)
        if i % 100 == 0:
            print(f"  {i}/{len(codes)} codes  ({time.time()-t0:.0f}s)", flush=True)
    bs.logout()

    val = pd.concat(frames, ignore_index=True)
    merged = panel.merge(val, on=["code", "date"], how="left")
    for c in NEW_COLS:
        merged[c] = merged[c].replace([np.inf, -np.inf], np.nan)

    rows = len(codes)
    print(json.dumps({
        "codes": rows, "codes_missing": len(missing),
        "rows": int(len(merged)),
        "nonnull_pct": {c: round(float(merged[c].notna().mean()) * 100, 1) for c in NEW_COLS},
        "limit": args.limit,
    }, ensure_ascii=False))

    if args.limit:
        return
    merged.to_parquet(PANEL, index=False)
    sidecar_path = Path(str(PANEL) + ".json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar.setdefault("field_provenance", {}).update(PROVENANCE)
    sidecar["row_count"] = int(len(merged))
    sidecar["sha256"] = _sha256(PANEL)
    sidecar["codes_missing_valuation"] = missing
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written ->", PANEL)


if __name__ == "__main__":
    main()

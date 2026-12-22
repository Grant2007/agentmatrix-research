# -*- coding: utf-8 -*-
"""Add `open` and `prev_close` to the L2 validation panel (① 补面板字段).

Why: `dw_rpv` needs (close-open) and (open-prev_close); the panel currently has
only close / volume / turnover_rate / valuation, so `open` is the real blocker.

Source: qlib cn_data binaries, read directly (no qlib.init, no network):
    C:/QuantResearch/agentmatrix-research/data/qlib/cn_data
      calendars/day.txt                (6525 trading days)
      features/<code>/open.day.bin     (float32)

Alignment: each .bin is trimmed to the security's own history, so there is no
global index.  Per code we detect the offset by matching the panel's first
`close` against the `adjclose` bin, then verify the mapping on later rows using
calendar deltas (this is what makes suspended days — gaps in the panel — work;
a naive contiguous slice fails on 94 of 493 codes).

Basis: the panel `close` is the adjclose basis, so `open` is rescaled with the
same-day ratio panel_close / bin_close.  prev_close = panel close shifted one
trading day within code (same basis).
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
FEATURES = QLIB_ROOT / "features"

NEW_COLS = ["open", "prev_close"]
PROVENANCE = {
    "open": "qlib cn_data open x (panel close / qlib close) — same-day adj ratio, real vendor",
    "prev_close": "panel close shifted 1 trading day within code (adjusted basis)",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bin(code: str, field: str) -> np.ndarray | None:
    p = FEATURES / code.lower() / f"{field}.day.bin"
    return np.fromfile(p, dtype="<f4").astype("f8") if p.is_file() else None


def _detect_offset(adj: np.ndarray, tgt: np.ndarray, di: np.ndarray, di0: int) -> int | None:
    """Find the bin offset of the first panel row, verified on later rows."""
    tol = max(1e-3, abs(tgt[0]) * 1e-4)
    for o in np.where(np.abs(adj - tgt[0]) <= tol)[0]:
        probe = np.linspace(0, len(tgt) - 1, min(8, len(tgt))).astype(int)
        pos = o + (di[probe] - di0)
        if (pos < 0).any() or (pos >= len(adj)).any():
            continue
        if np.allclose(adj[pos], tgt[probe], rtol=1e-5, atol=1e-3, equal_nan=True):
            return int(o)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only inspect N codes, do not write")
    args = ap.parse_args()

    calendar = [d.strip() for d in CALENDAR.read_text(encoding="utf-8").splitlines() if d.strip()]
    cal_index = {d: i for i, d in enumerate(calendar)}

    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    codes = sorted(panel["code"].unique())
    if args.limit:
        codes = codes[: args.limit]
        panel = panel[panel["code"].isin(codes)].copy()

    di_all = panel["date"].dt.strftime("%Y-%m-%d").map(cal_index)
    if di_all.isna().any():
        raise SystemExit(f"{int(di_all.isna().sum())} panel dates missing from the qlib calendar")
    panel["_di"] = di_all.astype(int)

    open_adj = pd.Series(np.nan, index=panel.index, dtype="f8")
    missed: list[str] = []

    for code, idx in panel.groupby("code").groups.items():
        sub = panel.loc[idx].sort_values("date")
        tgt = sub["close"].to_numpy(dtype="f8")
        di = sub["_di"].to_numpy(dtype=int)
        adj, opn, cls = _bin(code, "adjclose"), _bin(code, "open"), _bin(code, "close")
        if adj is None or opn is None or cls is None:
            missed.append(code)
            continue
        off = _detect_offset(adj, tgt, di, di[0])
        if off is None:
            missed.append(code)
            continue
        pos = off + (di - di[0])
        if (pos >= len(opn)).any() or (pos >= len(cls)).any():
            missed.append(code)
            continue
        raw_open = opn[pos]
        raw_close = cls[pos]
        ratio = tgt / raw_close
        open_adj.loc[sub.index] = raw_open * ratio

    panel["open"] = open_adj
    panel = panel.drop(columns=["_di"])
    panel = panel.sort_values(["code", "date"])
    panel["prev_close"] = panel.groupby("code")["close"].shift(1)
    for c in NEW_COLS:
        panel[c] = panel[c].replace([np.inf, -np.inf], np.nan)

    stats = {
        "rows": int(len(panel)),
        "codes": len(codes),
        "codes_missing_open": len(missed),
        "nonnull_pct": {c: round(float(panel[c].notna().mean()) * 100, 1) for c in NEW_COLS},
        "open_le_close_pct": round(float((panel["open"] <= panel["close"]).mean() * 100), 1),
        "limit": args.limit,
    }
    print(json.dumps(stats, ensure_ascii=False))
    if missed:
        print("missed:", missed[:10])

    if args.limit:
        return

    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)
    panel.to_parquet(PANEL, index=False)
    sc = Path(str(PANEL) + ".json")
    sidecar = json.loads(sc.read_text(encoding="utf-8"))
    sidecar.setdefault("field_provenance", {}).update(PROVENANCE)
    sidecar["row_count"] = int(len(panel))
    sidecar["sha256"] = _sha256(PANEL)
    sidecar["codes_missing_open"] = missed
    sc.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written ->", PANEL)


if __name__ == "__main__":
    main()

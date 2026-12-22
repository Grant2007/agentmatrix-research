"""④-a: build the 8-gate inputs from the local truth panel for the factors that
can be evaluated on it (std_in_panel=true AND formula expressible in the
compiler's dialect).

Why a separate builder instead of the qlib bridge (scripts/build_l2_inputs.py):
we now have a 20-col local panel; three dictionary factors reduce to a single
column / a rolling window of a column, which is exactly computable here without
touching qlib.

Outputs (default under runtime/l2/):
    gate_inputs/factor_values.parquet + .json   (dataset=factor_values)
    gate_inputs/candidates.csv                  (factor_id + metadata columns)

Only formulas that are (a) declared std_in_panel by qfs and (b) expressible
with MEAN/MAX/negation are emitted — no proxies, no invented formulas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"

# factor_id -> (formula text, window, required field, direction, source)
SPECS: dict[str, dict] = {
    "audit_low_turnover": {
        "formula": "-TURNOVER", "window": 1, "field": "turnover_rate",
        "direction": "positive", "source": "qfs factor_dict (std_status=ok)",
        "how": "negate turnover_rate",
    },
    "mo_pb": {
        "formula": "MEAN(PB, 20)", "window": 20, "field": "pb",
        "direction": "positive", "source": "qfs factor_dict (std_status=ok)",
        "how": "rolling 20-day mean of pb per code",
    },
    "lottery_max": {
        "formula": "MAX(RETURN, 20)", "window": 20, "field": "daily_return",
        "direction": "positive", "source": "qfs factor_dict (std_status=ok)",
        "how": "rolling 20-day max of daily_return per code",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(panel_path: Path, out_dir: Path) -> dict:
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.sort_values(["code", "date"])

    frames = []
    for fid, spec in SPECS.items():
        col = spec["field"]
        if col not in panel.columns:
            raise KeyError(f"{fid}: panel has no column {col!r}")
        g = panel.groupby("code", sort=False)[col]
        if spec["window"] > 1:
            op = spec["formula"].split("(")[0].upper()
            rolling = g.rolling(spec["window"], min_periods=spec["window"])
            values = (rolling.mean() if op == "MEAN" else rolling.max()).reset_index(level=0, drop=True)
        else:
            values = -panel[col] if spec["formula"].startswith("-") else panel[col]
        frames.append(pd.DataFrame({
            "date": panel["date"].to_numpy(),
            "code": panel["code"].astype(str).to_numpy(),
            "factor_name": fid,
            "value": pd.Series(values).to_numpy(),
        }))

    out = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["factor_name", "date", "code"]).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    fv_path = out_dir / "factor_values.parquet"
    out.to_parquet(fv_path, index=False)

    sidecar = {
        "source": "qfs factor_dict -> local 20-col truth panel",
        "dataset": "factor_values",
        "data_start": str(out["date"].min().date()),
        "data_end": str(out["date"].max().date()),
        "row_count": int(len(out)),
        "sha256": _sha256(fv_path),
        "factors": {fid: {"window": s["window"]} for fid, s in SPECS.items()},
        "value_definition": "; ".join(
            f"{fid} = {s['formula']} ({s['how']})" for fid, s in SPECS.items()),
    }
    (out_dir / "factor_values.parquet.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8")

    cand = pd.DataFrame([{
        "factor_id": fid, "name": fid, "formula": s["formula"],
        "category": "value" if fid == "mo_pb" else "liquidity" if "turnover" in fid else "lottery",
        "required_fields": s["field"], "direction": s["direction"],
        "status": "research", "risk_exposure": "false", "window": str(s["window"]),
    } for fid, s in SPECS.items()])
    cand.to_csv(out_dir / "candidates.csv", index=False, encoding="utf-8")
    return sidecar


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runtime" / "l2" / "gate_inputs"))
    args = ap.parse_args()
    sc = build(Path(args.panel), Path(args.out))
    print("factor_values:", sc["row_count"], "rows", sc["data_start"], "->", sc["data_end"])
    print("factors:", ", ".join(sc["factors"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

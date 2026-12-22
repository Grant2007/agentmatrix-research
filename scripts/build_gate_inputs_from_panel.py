"""④-a/b: build the 8-gate inputs from the local truth panel.

Now goes through the upstream ``compile_formula`` for every factor, so the
formulas in ``SPECS`` are the real dictionary formulas rather than hand-rolled
pandas (which is what let ④-b's DELAY / SAFE_DIV gaps hide: they were never
exercised by the builder).

④-b (2026-12-22) registered two operators that operators.py already had but the
compiler never exposed, which unblocked three more dictionary factors:
    DELAY(x, n)      -> ts_delay        (momentum_12_1, reversal_1m)
    SAFE_DIV(a, b)   -> safe_div        (audit_book_to_price)

Outputs (default under runtime/l2/):
    gate_inputs/factor_values.parquet + .json   (dataset=factor_values)
    gate_inputs/candidates.csv                  (factor_id + metadata columns)

Only factors that are (a) declared std_in_panel by qfs and (b) expressible in
the compiler's dialect are emitted — no proxies, no invented formulas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:          # run as `python scripts/<this>.py`
    sys.path.insert(0, str(_PKG_ROOT))

from research_core.factor_lab.formula_compiler import compile_formula

PROJECT_ROOT = _PKG_ROOT
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"

# Panel column names for the dictionary's std_fields (compiler maps names to
# df columns through this dict; keys are the uppercase formula identifiers).
FIELD_MAP = {
    "CLOSE": "close",
    "TURNOVER": "turnover_rate",
    "PB": "pb",
    "RETURN": "daily_return",
}

# factor_id -> (compile_formula formula, window, required fields, direction,
#               derivation note — how the dictionary formula became this string)
SPECS: dict[str, dict] = {
    "audit_low_turnover": {
        "formula": "-TURNOVER", "window": 1,
        "fields": ["turnover_rate"], "direction": "positive",
        "how": "negate turnover_rate (dictionary: LOWTO = -turnover_t)",
    },
    "mo_pb": {
        "formula": "MEAN(PB, 20)", "window": 20,
        "fields": ["pb"], "direction": "positive",
        "how": "rolling 20d mean of pb (dictionary: P/B monthly_mean → 20 交易日窗口)",
    },
    "lottery_max": {
        "formula": "MAX(RETURN, 20)", "window": 20,
        "fields": ["daily_return"], "direction": "positive",
        "how": "rolling 20d max of daily return (dictionary: MAX = max(r_d) past_20d)",
    },
    # ── ④-b additions: only expressible now that DELAY / SAFE_DIV compile ──
    "momentum_12_1": {
        "formula": "DELAY(CLOSE, 21) / DELAY(CLOSE, 252) - 1", "window": 252,
        "fields": ["close"], "direction": "positive",
        "how": "MOM12_1 = close_{t-21} / close_{t-252} - 1",
    },
    "reversal_1m": {
        "formula": "-(CLOSE / DELAY(CLOSE, 21) - 1)", "window": 21,
        "fields": ["close"], "direction": "positive",
        "how": "REV1M = -(close_t / close_{t-21} - 1)",
    },
    "audit_book_to_price": {
        # dictionary says "1 / PB (only_if PB>0)"; the local panel has no pb<=0
        # rows (verified: 0 of 483,903), so SAFE_DIV(1, PB) is exact here.
        "formula": "SAFE_DIV(1, PB)", "window": 1,
        "fields": ["pb"], "direction": "positive",
        "how": "BP = 1 / PB with PB>0 guard (SAFE_DIV; panel has 0 non-positive pb)",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(panel_path: Path, out_dir: Path) -> dict:
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)

    frames = []
    for fid, spec in SPECS.items():
        missing = [c for c in spec["fields"] if c not in panel.columns]
        if missing:
            raise KeyError(f"{fid}: panel has no column(s) {missing!r}")
        fn = compile_formula(spec["formula"], field_map=FIELD_MAP, alpha_name=f"_{fid}")
        values = fn(panel)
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
        "source": "qfs factor_dict -> local 20-col truth panel (via compile_formula)",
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
        "category": "value" if "pb" in fid or "book" in fid else
                    "liquidity" if "turnover" in fid else
                    "momentum" if "momentum" in fid or "reversal" in fid else "lottery",
        "required_fields": ",".join(s["fields"]), "direction": s["direction"],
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

# -*- coding: utf-8 -*-
"""Add the 4 derived columns that qfs/config/field_map.yaml declares `in_panel: true`.

field_map declares these as "可得（可由面板列算出）" but the parquet only carries the
raw baostock/qlib columns, so 7 of 11 `std_in_panel=true` factor records pointed at
columns that did not exist (turnover_rate / daily_return).

Derivations (deterministic, no proxies, unit-honest):
  turnover_rate = volume / circulation_a * 100   (percent, same unit as baostock `turn`)
  float_mkt_cap = close * circulation_a          (CNY, adjusted-basis price)
  daily_return  = close / close.shift(1) - 1     (per code, adjusted close)
  stock_return  = daily_return                   (r_i alias used by market_beta)

Idempotent: re-running with identical inputs leaves the parquet bytes untouched.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"

DERIVED = ("turnover_rate", "float_mkt_cap", "daily_return", "stock_return")
PROVENANCE = {
    "turnover_rate": "volume / circulation_a * 100 (percent; matches baostock turn unit)",
    "float_mkt_cap": "close * circulation_a (adjusted-basis price, CNY)",
    "daily_return": "close / close.shift(1) - 1 per code (adjusted close)",
    "stock_return": "alias of daily_return (r_i)",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["code", "date"]).reset_index(drop=True)
    shares = df["circulation_a"].astype("float64")
    df["turnover_rate"] = df["volume"].astype("float64") / shares * 100.0
    df["float_mkt_cap"] = df["close"].astype("float64") * shares
    ret = df.groupby("code", sort=False)["close"].pct_change()
    df["daily_return"] = ret.astype("float64")
    df["stock_return"] = df["daily_return"]
    for col in DERIVED:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    return df.sort_values(["date", "code"]).reset_index(drop=True)


def main() -> None:
    panel = pd.read_parquet(PANEL)
    new = derive(panel)

    if all(c in panel.columns for c in DERIVED) and new.equals(panel[list(new.columns)]):
        print("unchanged", len(new), "rows")
        return

    new.to_parquet(PANEL, index=False)
    sidecar_path = Path(str(PANEL) + ".json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar.setdefault("field_provenance", {}).update(PROVENANCE)
    sidecar["row_count"] = int(len(new))
    sidecar["sha256"] = _sha256(PANEL)
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "rows": int(len(new)),
        "codes": int(new["code"].nunique()),
        "cols": len(new.columns),
        "turnover_rate_nan_pct": round(float(new["turnover_rate"].isna().mean()) * 100, 2),
        "daily_return_nan_pct": round(float(new["daily_return"].isna().mean()) * 100, 2),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

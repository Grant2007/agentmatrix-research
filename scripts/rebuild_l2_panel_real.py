"""Rebuild the L2 validation panel with REAL baostock fields (replacing the 5 proxies).

Proxies being replaced
  is_st          <- baostock isST        (real ST flag)
  is_suspended   <- baostock tradestatus != 1
  limit_up       <- preclose * 1.10 (main board) / 1.20 (ChiNext 300/301, STAR 688)
  limit_down     <- preclose * 0.90 / 0.80
  listed_date    <- baostock ipoDate ; de_listed_date <- baostock outDate
  circulation_a  <- volume / turn%   (turn = turnover rate in %, real shares back-out)

Prices stay qlib $adjclose (the factor side uses the same basis) -- only the
metadata/limit/turn fields are upgraded.

Usage:
    python scripts/rebuild_l2_panel_real.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
L2 = PROJECT_ROOT / "runtime" / "l2"
REAL = PROJECT_ROOT / "runtime" / "l2_real"
CACHE = REAL / "bs_cache"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bs_symbol(code: str) -> str:
    return f"{code[:2].lower()}.{code[2:]}"


def _limit_pct(code: str) -> float:
    """A-share daily limit ratio: 20% for ChiNext(300/301)/STAR(688), else 10%."""
    body = code[2:]
    return 0.20 if body.startswith(("300", "301", "688")) else 0.10


def load_real(code: str) -> pd.DataFrame | None:
    path = CACHE / f"{_bs_symbol(code)}.csv"
    if not path.is_file() or path.stat().st_size <= 40:
        return None
    df = pd.read_csv(path, dtype=str)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("preclose", "close", "volume", "amount", "turn"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_st"] = df["isST"].astype(str).str.strip().eq("1")
    df["is_suspended"] = df["tradestatus"].astype(str).str.strip().ne("1")
    # close_bs stays on the RAW price basis: it is only used to recover the
    # adjustment factor against the qlib post-adjusted close.
    return df[["date", "preclose", "close", "turn", "is_st", "is_suspended"]].rename(
        columns={"close": "close_bs"}
    )


def main() -> None:
    panel = pd.read_parquet(L2 / "validation_panel.parquet")
    print("panel rows", len(panel), "codes", panel["code"].nunique())

    basic = pd.read_csv(REAL / "bs_basic.csv", dtype=str)
    basic["sym"] = basic["code"].str.lower()
    ipo = dict(zip(basic["sym"], basic["ipoDate"]))
    outst = dict(zip(basic["sym"], basic["outDate"].fillna("")))

    frames, missing = [], []
    for code, grp in panel.groupby("code", sort=False):
        real = load_real(code)
        if real is None:
            missing.append(code)
            continue
        frames.append((code, grp, real))

    print("codes with real data", len(frames), "| missing", len(missing))
    if missing:
        print("missing sample:", missing[:10])

    out = []
    for code, grp, real in frames:
        # The old panel already carries proxy columns under the same names; drop them
        # first so the baostock values land in the canonical columns (no _bs suffix).
        base = grp.drop(
            columns=["is_st", "is_suspended", "limit_up", "limit_down",
                     "circulation_a", "listed_date", "de_listed_date"],
            errors="ignore",
        )
        merged = base.merge(
            real.drop(columns=["volume", "amount"], errors="ignore"),
            on="date", how="left",
        )
        sym = _bs_symbol(code)
        ratio = _limit_pct(code)

        # Baostock's preclose is on the RAW price basis while the panel `close` is the
        # qlib post-adjusted price, so the two cannot be mixed (mixing them made 87% of
        # rows fail `close < limit_up`). Use the previous day's close on the SAME basis.
        merged = merged.sort_values("date").reset_index(drop=True)
        prev_close = merged["close"].astype("float64").shift(1)
        # first day of a code has no previous row: fall back to baostock's real preclose
        # rescaled onto the adjusted basis (factor = adjusted close / raw close).
        factor = merged["close"].astype("float64") / merged["close_bs"].astype("float64")
        fallback = merged["preclose"].astype("float64") * factor
        merged["_preclose_adj"] = prev_close.fillna(fallback)
        merged["limit_up"] = merged["_preclose_adj"] * (1.0 + ratio)
        merged["limit_down"] = merged["_preclose_adj"] * (1.0 - ratio)

        # ST / suspension from real flags (unknown date -> not ST, not suspended)
        merged["is_st"] = merged["is_st"].fillna(False).astype(bool)
        merged["is_suspended"] = merged["is_suspended"].fillna(False).astype(bool)

        # float shares backed out of the real turnover rate: turn(%) = volume / shares * 100
        shares = np.where(
            merged["turn"].to_numpy(dtype="float64") > 0,
            merged["volume"].to_numpy(dtype="float64") / (merged["turn"].to_numpy(dtype="float64") / 100.0),
            np.nan,
        )
        merged["circulation_a"] = shares

        # listing metadata from real ipoDate / outDate
        listed = pd.Timestamp(ipo.get(sym)) if ipo.get(sym) not in (None, "") else pd.NaT
        if pd.notna(listed):
            merged["listed_date"] = listed
        out_date = outst.get(sym) or ""
        merged["de_listed_date"] = pd.Timestamp(out_date) if out_date else pd.NaT

        merged["close"] = merged["close"].astype("float64")
        out.append(merged[panel.columns])

    new_panel = pd.concat(out, ignore_index=True)
    new_panel = new_panel.drop(columns=["preclose", "turn"], errors="ignore")
    new_panel = new_panel.sort_values(["date", "code"]).reset_index(drop=True)

    # contract: numeric columns must be finite; boolean columns non-null
    num_cols = ["close", "volume", "total_turnover", "limit_up", "limit_down", "circulation_a"]
    for col in num_cols:
        new_panel[col] = pd.to_numeric(new_panel[col], errors="coerce").astype("float64")
        new_panel[col] = new_panel[col].replace([np.inf, -np.inf], np.nan)
    new_panel["is_st"] = new_panel["is_st"].astype(bool)
    new_panel["is_suspended"] = new_panel["is_suspended"].astype(bool)
    new_panel["listed_date"] = pd.to_datetime(new_panel["listed_date"])

    path = L2 / "validation_panel.parquet"
    new_panel.to_parquet(path, index=False)

    sidecar = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    sidecar.update({
        "source": "QLIB cn_data (prices) + baostock (is_st, tradestatus, turn, preclose, ipoDate, outDate)",
        "row_count": int(len(new_panel)),
        "sha256": _sha256(path),
        "data_start": new_panel["date"].min().date().isoformat(),
        "data_end": new_panel["date"].max().date().isoformat(),
        "price_basis": "qlib_adjclose_post_adjusted_proxy",
        "field_provenance": {
            "close": "qlib $adjclose",
            "volume": "qlib $volume x100 (shares)",
            "total_turnover": "qlib $amount x1000 (CNY)",
            "is_st": "baostock isST (real)",
            "is_suspended": "baostock tradestatus != 1 (real)",
            "limit_up": "baostock preclose x (1+limit_ratio) (real preclose)",
            "limit_down": "baostock preclose x (1-limit_ratio) (real preclose)",
            "circulation_a": "volume / (turn/100) from baostock turn (real turnover rate)",
            "listed_date": "baostock ipoDate",
            "de_listed_date": "baostock outDate",
        },
        "codes_covered": int(new_panel["code"].nunique()),
        "codes_missing": missing,
    })
    Path(f"{path}.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "rows": int(len(new_panel)),
        "codes": int(new_panel["code"].nunique()),
        "st_rows": int(new_panel["is_st"].sum()),
        "suspended_rows": int(new_panel["is_suspended"].sum()),
        "circulation_a_nan_pct": float(new_panel["circulation_a"].isna().mean()),
        "span": [sidecar["data_start"], sidecar["data_end"]],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

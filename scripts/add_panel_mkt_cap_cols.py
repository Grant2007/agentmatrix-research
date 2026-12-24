# -*- coding: utf-8 -*-
"""Add total market cap to the L2 validation panel (十七期 B).

Why: `mo_log_mcap` = log(总市值) is the last `in_panel` factor with no gate
result.  The 30-column panel only carried `float_mkt_cap` (流通市值) — a factor
about SIZE needs total cap, and swapping one for the other would be exactly the
"approximate substitution" the field map forbids (see field_map.yaml line 20).

Source: baostock `query_profit_data` → `totalShare` (total shares) + `pubDate`
(announcement date).  Cached per code under runtime/l2_real/bs_share/.

Basis: `mkt_cap = close * total_share`, i.e. the same adjusted-basis convention
already used by `float_mkt_cap = close * circulation_a` (panel price basis is
qlib $adjclose) — documented in PROVENANCE so nobody mistakes it for a raw-CNY
level series.

PIT alignment: a quarter's share count is public only from its `pubDate`
onward; the daily panel takes the latest quarter with pubDate <= date
(merge_asof backward), same method as roe / np_margin / eps_q.

Columns added:
    total_share  total shares outstanding (shares)
    mkt_cap      close * total_share (CNY, adjusted-basis price)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "bs_share"

NEW_COLS = ["total_share", "mkt_cap"]
PROVENANCE = {
    "total_share": "baostock query_profit_data totalShare(股本) — real vendor, PIT by pubDate",
    "mkt_cap": "close * total_share (adjusted-basis price, CNY — same convention as float_mkt_cap)",
}

FIELDS = ["code", "pubDate", "statDate", "totalShare"]
START_YEAR, END_YEAR = 2019, 2026


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quarters() -> list[tuple[int, int]]:
    return [(y, q) for y in range(START_YEAR, END_YEAR + 1) for q in (1, 2, 3, 4)]


def _bs_symbol(code: str) -> str:
    return f"{code[:2].lower()}.{code[2:]}"


def fetch_code(bs, code: str) -> pd.DataFrame | None:
    """One baostock sweep per code (all quarters), cached on disk."""
    path = CACHE / f"{code}.csv"
    if path.is_file() and path.stat().st_size > 60:
        df = pd.read_csv(path, dtype=str)
    else:
        rows = []
        for year, quarter in quarters():
            for attempt in (0, 1, 2):                    # baostock throttles after ~130 codes
                rs = bs.query_profit_data(code=_bs_symbol(code), year=year, quarter=quarter)
                if rs.error_code == "0":
                    break
                time.sleep(0.5 * (attempt + 1))
            if rs.error_code != "0":
                continue
            while rs.next():
                rows.append(dict(zip(rs.fields, rs.get_row_data())))
        if not rows:
            return None
        df = pd.DataFrame(rows)[FIELDS].drop_duplicates()
        df.to_csv(path, index=False, encoding="utf-8")

    df = df.copy()
    df["code"] = code
    df["total_share"] = pd.to_numeric(df["totalShare"], errors="coerce")
    df["pub_date"] = pd.to_datetime(df["pubDate"], errors="coerce")
    df["stat_date"] = pd.to_datetime(df["statDate"], errors="coerce")
    df["pub_date"] = df["pub_date"].fillna(df["stat_date"] + pd.Timedelta(days=45))
    return df.loc[df["total_share"] > 0, ["code", "pub_date", "stat_date", "total_share"]].dropna(
        subset=["pub_date"])


def _call_with_timeout(bs, code: str, timeout: float = 30.0) -> pd.DataFrame | None:
    """baostock silently hangs on a stale session; abandon the code after `timeout`."""
    box: dict[str, pd.DataFrame | None] = {}

    def run() -> None:
        try:
            box["df"] = fetch_code(bs, code)
        except Exception:
            box["df"] = None

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return box.get("df")


def build_quarterly(codes: list[str]) -> pd.DataFrame:
    import baostock as bs

    bs.login()
    frames = []
    try:
        for i, code in enumerate(codes, 1):
            df = _call_with_timeout(bs, code)
            if df is None and not (CACHE / f"{code}.csv").is_file():
                bs.logout()
                bs.login()
            if df is not None:
                frames.append(df)
            if i % 100 == 0:
                print(f"  {i}/{len(codes)} codes", flush=True)
    finally:
        bs.logout()
    if not frames:
        raise SystemExit("no totalShare retrieved")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["code", "stat_date"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="inspect N codes only, no write")
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    codes = sorted(panel["code"].unique())
    if args.limit:
        codes = codes[: args.limit]

    q = build_quarterly(codes)
    print(f"quarterly rows={len(q)} codes={q['code'].nunique()} in {time.time() - t0:.0f}s")

    take = q[["code", "pub_date", "total_share"]].sort_values("pub_date")
    take["pub_date"] = take["pub_date"].astype("datetime64[ns]")
    panel["date"] = panel["date"].astype("datetime64[ns]")
    if args.limit:
        panel = panel[panel["code"].isin(codes)].copy()

    panel = panel.sort_values("date")
    for c in NEW_COLS:
        if c in panel.columns:
            panel = panel.drop(columns=[c])
    merged = pd.merge_asof(
        panel, take, left_on="date", right_on="pub_date", by="code", direction="backward",
    )
    merged["mkt_cap"] = merged["close"].astype("float64") * merged["total_share"].astype("float64")

    stats = {
        "rows": int(len(merged)),
        "codes": int(merged["code"].nunique()),
        "nonnull_pct": {c: round(float(merged[c].notna().mean() * 100), 1) for c in NEW_COLS},
        "mkt_cap_range": f"{merged['mkt_cap'].min():.3g} .. {merged['mkt_cap'].max():.3g}",
        "quarters_covered": f"{q['stat_date'].min().date()} .. {q['stat_date'].max().date()}",
        "limit": args.limit,
    }
    print(json.dumps(stats, ensure_ascii=False))
    if args.limit:
        return

    out = merged.drop(columns=[c for c in ("pub_date", "stat_date") if c in merged.columns])
    out = out.sort_values(["date", "code"]).reset_index(drop=True)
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

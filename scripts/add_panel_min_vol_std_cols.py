# -*- coding: utf-8 -*-
"""Add `min_vol_std` (daily std of intraday volume) to the L2 panel.

Why: `dw_utd` = std_20d(TurnVol_daily)/mean_20d(TurnVol_daily) with
TurnVol_daily = std(分钟volume / circulation_a) — the only blocker was that the
panel is daily-only.  circulation_a is constant within a day, so
std(分钟volume / circulation_a) = std(分钟volume) / circulation_a and we only need
one number per (code, date).

Source: baostock `query_history_k_data_plus` frequency='5' (the finest grid the
vendor offers; 1-min would need eastmoney which is behind a dead proxy here).
DOCUMENTED SUBSTITUTION: the paper says 分钟 (1-min) bars — 5-min bars are the
closest available, noted in field_provenance so nobody reads it as the original.

Cache: runtime/l2_real/bs_min5/<code>.csv  (small — one row per trading day),
so a run can resume code-by-code (baostock hangs on long sessions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "bs_min5"

START, END = "2020-01-01", "2026-08-31"
NEW_COL = "min_vol_std"
PROVENANCE = {
    NEW_COL: "baostock query_history_k_data_plus frequency=5 std(volume) per day — 5-min grid instead of the paper's 1-min (vendor finest); PIT-free (same-day intraday only)",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_code(bs, code: str) -> pd.DataFrame | None:
    path = CACHE / f"{code}.csv"
    if path.is_file() and path.stat().st_size > 40:
        return pd.read_csv(path, dtype={"date": str})
    sym = f"{code[:2].lower()}.{code[2:]}"
    rs = bs.query_history_k_data_plus(sym, "time,volume", start_date=START, end_date=END,
                                      frequency="5", adjustflag="3")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0" or not rows:
        return None
    df = pd.DataFrame(rows, columns=["time", "volume"])
    df["date"] = df["time"].str[:8]
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    g = df.groupby("date", sort=True)["volume"].agg(vol_std="std", n_bars="count")
    out = g.reset_index()
    out["code"] = code
    out.to_csv(path, index=False, encoding="utf-8")
    return out


def _call(bs, code: str, timeout: float = 300.0) -> pd.DataFrame | None:
    """120s was too tight: a full 2020→2026 5-min fetch takes ~134s per code."""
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


def _relogin(bs, tries: int = 5) -> bool:
    """baostock sessions die silently mid-run; login can also fail transiently."""
    for k in range(tries):
        bs.logout()
        r = bs.login()
        if getattr(r, "error_code", "1") == "0":
            return True
        time.sleep(2 * (k + 1))
    return False


def build(codes: list[str]) -> pd.DataFrame:
    import baostock as bs

    bs.login()
    frames = []
    try:
        for i, code in enumerate(codes, 1):
            df = None
            relogin_ok = True
            for attempt in range(3):
                df = _call(bs, code)
                if df is not None:
                    break
                relogin_ok = _relogin(bs)
                if not relogin_ok:
                    break
            if df is None:
                print(f"  !! {code} gave up", flush=True)
                if not relogin_ok:
                    # 重登已经不通（多半又被拉黑）：继续遍历剩下几百只只会再砸几百次
                    # login，把刚解封的窗口又砸回黑名单。2026-12-28 09:00 实测：一拍跑满
                    # 19 分钟、166 次 login failed、新增 0 只。故直接收工，等下一拍。
                    print(f"  !! login dead, stop at {code} (i={i}/{len(codes)})", flush=True)
                    break
                continue
            frames.append(df)
            if i % 10 == 0:
                print(f"  {i}/{len(codes)} codes", flush=True)
    finally:
        bs.logout()
    if not frames:
        raise SystemExit("no intraday volume retrieved")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="N codes only, no write")
    ap.add_argument("--shard", type=int, default=0, help="0-based shard index (parallel fetch)")
    ap.add_argument("--shards", type=int, default=1, help="total shards")
    ap.add_argument("--no-write", action="store_true", help="cache only; merge later")
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y%m%d")
    codes = sorted(panel["code"].unique())
    if args.limit:
        codes = codes[: args.limit]
    if args.shards > 1:
        codes = codes[args.shard :: args.shards]

    q = build(codes)
    print(f"daily rows={len(q)} codes={q['code'].nunique()} in {time.time() - t0:.0f}s")
    if args.no_write:
        return

    take = q[["code", "date", "vol_std"]].rename(columns={"vol_std": NEW_COL})
    merged = panel.drop(columns=[NEW_COL], errors="ignore").merge(
        take, on=["code", "date"], how="left")
    merged["date"] = pd.to_datetime(merged["date"])

    stats = {
        "rows": int(len(merged)),
        "codes": int(merged["code"].nunique()),
        "nonnull_pct": round(float(merged[NEW_COL].notna().mean() * 100), 1),
        "limit": args.limit,
    }
    print(json.dumps(stats, ensure_ascii=False))
    if args.limit:
        return

    out = merged.sort_values(["date", "code"]).reset_index(drop=True)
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

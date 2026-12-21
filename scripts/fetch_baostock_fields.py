"""Fetch REAL per-security fields from baostock for the L2 validation panel.

Why: the first L2 gate run filled 5 fields with proxies (is_st, circulation_a,
limit_up, limit_down, listed_date). This script replaces them with real data.

Outputs (cache, resume-friendly, one CSV per code):
    runtime/l2_real/bs_cache/<sh.600519>.csv
    runtime/l2_real/bs_basic.csv        (ipoDate / outDate / status for all securities)

Usage:
    python scripts/fetch_baostock_fields.py --codes-csv runtime/l2/panel_codes.csv
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "bs_cache"
FIELDS = "date,code,preclose,close,volume,amount,turn,tradestatus,isST"


def _bs_symbol(code: str) -> str:
    """SH600000 -> sh.600000"""
    return f"{code[:2].lower()}.{code[2:]}"


def _fetch_one(args: tuple[str, str, str]) -> tuple[str, int, str]:
    code, start, end = args
    import baostock as bs

    target = CACHE / f"{_bs_symbol(code)}.csv"
    if target.is_file() and target.stat().st_size > 40:
        return code, len(pd.read_csv(target)), "cached"

    lg = bs.login()
    try:
        if lg.error_code != "0":
            return code, 0, f"login_fail:{lg.error_msg}"
        rs = bs.query_history_k_data_plus(
            _bs_symbol(code), FIELDS, start_date=start, end_date=end,
            frequency="d", adjustflag="3",
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if rs.error_code != "0":
            return code, 0, f"query_fail:{rs.error_code}"
        frame = pd.DataFrame(rows, columns=rs.fields)
        frame.to_csv(target, index=False)
        return code, len(frame), "ok"
    finally:
        try:
            bs.logout()
        except Exception:
            pass


def _worker(chunk: list[tuple[str, str, str]]) -> list[tuple[str, int, str]]:
    import baostock as bs

    out = []
    bs.login()
    try:
        for code, start, end in chunk:
            target = CACHE / f"{_bs_symbol(code)}.csv"
            if target.is_file() and target.stat().st_size > 40:
                out.append((code, -1, "cached"))
                continue
            rs = bs.query_history_k_data_plus(
                _bs_symbol(code), FIELDS, start_date=start, end_date=end,
                frequency="d", adjustflag="3",
            )
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code != "0":
                out.append((code, 0, f"query_fail:{rs.error_code}"))
                continue
            pd.DataFrame(rows, columns=rs.fields).to_csv(target, index=False)
            out.append((code, len(rows), "ok"))
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    return out


def fetch_basic() -> pd.DataFrame:
    """ipoDate / outDate / status for every security (needed for listed/de_listed dates)."""
    target = CACHE.parent / "bs_basic.csv"
    if target.is_file() and target.stat().st_size > 40:
        return pd.read_csv(target)
    import baostock as bs

    bs.login()
    try:
        rs = bs.query_stock_basic()
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        frame = pd.DataFrame(rows, columns=rs.fields)
    finally:
        bs.logout()
    frame.to_csv(target, index=False)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes-csv", required=True)
    ap.add_argument("--start", default="2020-01-02")
    ap.add_argument("--end", default="2026-08-31")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    codes = pd.read_csv(args.codes_csv)["code"].astype(str).tolist()
    jobs = [(c, args.start, args.end) for c in codes]

    t0 = time.time()
    size = max(1, (len(jobs) + args.workers - 1) // args.workers)
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]

    results: list[tuple[str, int, str]] = []
    if args.workers <= 1:
        results = _worker(jobs)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for part in pool.map(_worker, chunks):
                results.extend(part)

    ok = sum(1 for _, n, s in results if s == "ok")
    cached = sum(1 for _, n, s in results if s == "cached")
    failed = [(c, s) for c, n, s in results if s.startswith(("login_fail", "query_fail"))]
    print(f"codes={len(codes)} fetched={ok} cached={cached} failed={len(failed)} "
          f"elapsed={time.time() - t0:.1f}s")
    for c, s in failed[:10]:
        print("  FAIL", c, s)

    basic = fetch_basic()
    print(f"bs_basic rows={len(basic)} cols={list(basic.columns)}")


if __name__ == "__main__":
    main()

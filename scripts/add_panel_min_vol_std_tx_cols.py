# -*- coding: utf-8 -*-
"""方案三：腾讯 ifzq 5 分钟线 -> 每日 `min_vol_std`（日内分钟成交量标准差）。

背景：`dw_utd = std_20d(TurnVol)/mean_20d(TurnVol)`，`TurnVol = std(分钟 volume)/circulation_a`。
`circulation_a` 日内是常数 → `std(分钟volume/circ) = std(分钟volume)/circ`，所以每天只要一个数。

为什么用腾讯而不是 baostock：baostock 账号被记黑名单（10001011），eastmoney 长区间断连，
sina 硬顶 1970 根。腾讯 ifzq 免登录、`end` 用 **13 位时间戳 YYYYMMDDHHMM**（不是 8 位日期）
才能往回翻页 —— 实测最早可回到 2026-06-24（约 49 个交易日，仅覆盖面板末日窗口）。

⚠️ 口径记账（必须显式写进 field_provenance，不能当原文口径读）：
  1) 论文写 1 分钟线，这里用 5 分钟线（免费源最细）。
  2) 只覆盖 2026-06-24..2026-08-31（近端窗口），不是 2020 年起的全历史。
  3) 腾讯 `vol` 单位是「手」、面板 `volume` 是「股」；但 UTD 用的是
     std_20d(TurnVol)/mean_20d(TurnVol) 比值，全局常数倍会约掉 → 单位不影响。
  4) 只保留当日 bar 数 == 48 的交易日（半日/截断日子 std 会偏小）。

Cache: runtime/l2_real/tx_min5/<code>.csv  → 支持断点续跑（逐只写盘）。
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / "runtime" / "l2" / "validation_panel.parquet"
CACHE = PROJECT_ROOT / "runtime" / "l2_real" / "tx_min5"

NEW_COL = "min_vol_std"
BARS_PER_DAY = 48
PAGE = 320
URL = "http://ifzq.gtimg.cn/appstock/app/kline/mkline?param={sym},m5,{end},{n}"

PROVENANCE = {
    NEW_COL: ("tencent ifzq m5 (5-min bars) std(volume) per day, only days with 48 bars; "
              "window 2026-06-24..2026-08-31 only (near-end trial, NOT full history); "
              "unit = 手 (constant factor cancels in the std/mean ratio); "
              "5-min grid instead of the paper's 1-min"),
}


def _session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # 本机系统代理会打断直连抓取
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def _sym(code: str) -> str:
    return ("sh" if code.upper().startswith("SH") else "sz") + code[2:].lower()


def fetch_code(code: str, start: str, end_ts: str, retries: int = 3) -> pd.DataFrame | None:
    """抓一只票的 5 分钟线（按 end 往回翻页），返回 date/vol_std/n_bars。"""
    path = CACHE / f"{code}.csv"
    if path.is_file() and path.stat().st_size > 20:
        return pd.read_csv(path, dtype={"date": str})

    sym = _sym(code)
    sess = _session()
    bars: dict[str, float] = {}
    end = end_ts
    for _ in range(60):
        arr = None
        for k in range(retries):
            try:
                r = sess.get(URL.format(sym=sym, end=end, n=PAGE), timeout=20)
                data = (r.json().get("data") or {}).get(sym) or {}
                arr = data.get("m5") or []
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.5 * (k + 1))
        if not arr:
            break
        for b in arr:
            bars[b[0]] = float(b[5])
        oldest = arr[0][0]
        if oldest[:8] <= start:
            break
        if oldest == end:
            break
        end = oldest

    if not bars:
        return None
    df = pd.DataFrame({"dt": list(bars.keys()), "vol": list(bars.values())})
    df["date"] = df["dt"].str[:8]
    g = df.groupby("date", sort=True)["vol"].agg(vol_std="std", n_bars="count").reset_index()
    g = g[g["date"] >= start]
    g.loc[g["n_bars"] < BARS_PER_DAY, "vol_std"] = float("nan")  # 半日/截断日不算
    out = g[["date", "vol_std", "n_bars"]].copy()
    out["code"] = code
    out.to_csv(path, index=False, encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--out", default="", help="写到另一个面板文件（默认就地写）")
    ap.add_argument("--start", default="20260624")
    ap.add_argument("--end", default="202608311500")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(args.panel)
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y%m%d")

    win = panel[panel["date"] >= args.start]
    codes = sorted(win["code"].unique())
    if args.limit:
        codes = codes[: args.limit]
    print(f"codes={len(codes)} window={args.start}..{args.end[:8]}", flush=True)

    frames, done = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_code, c, args.start, args.end): c for c in codes}
        for f in as_completed(futs):
            done += 1
            c = futs[f]
            try:
                df = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"  !! {c} {type(e).__name__} {e}", flush=True)
                continue
            if df is None:
                print(f"  !! {c} empty", flush=True)
                continue
            frames.append(df)
            if done % 25 == 0:
                print(f"  {done}/{len(codes)} ({time.time() - t0:.0f}s)", flush=True)

    if not frames:
        raise SystemExit("no 5-min data retrieved")
    q = pd.concat(frames, ignore_index=True)
    print(f"fetched rows={len(q)} codes={q['code'].nunique()} in {time.time() - t0:.0f}s",
          flush=True)

    take = q[["code", "date", NEW_COL if NEW_COL in q else "vol_std"]].rename(
        columns={"vol_std": NEW_COL})
    base = panel.drop(columns=[NEW_COL], errors="ignore")
    merged = base.merge(take, on=["code", "date"], how="left")
    merged["date"] = pd.to_datetime(merged["date"])

    stats = {
        "rows": int(len(merged)),
        "codes": int(merged["code"].nunique()),
        "nonnull_pct": round(float(merged[NEW_COL].notna().mean() * 100), 2),
        "window_nonnull_pct": round(float(merged.loc[merged["date"] >= "2026-06-24", NEW_COL]
                                         .notna().mean() * 100), 2),
        "limit": args.limit,
    }
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    if args.no_write or args.limit:
        return

    out_path = Path(args.out) if args.out else Path(args.panel)
    out = merged.sort_values(["date", "code"]).reset_index(drop=True)
    out.to_parquet(out_path, index=False)
    print(f"written -> {out_path} cols={len(out.columns)}", flush=True)


if __name__ == "__main__":
    main()

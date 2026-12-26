#!/usr/bin/env bash
# 无人值守续跑 `min_vol_std` 缓存。
#
# 为什么需要它：baostock 会话会**静默挂死**（已实测两次：43 只、52 只时，
# 既不写新文件、日志也不再更新，`_relogin()` 救不回来）。而
# `add_panel_min_vol_std_cols.py` 里「缓存文件存在就跳过」，所以掐断重启零成本。
# 单会话、不并行 —— 并行分片会互相踢登录，把账号再吃一次黑名单。
#
# 用法:  bash scripts/fetch_min_vol_std_loop.sh
#   BUDGET=3300  每轮最多跑多久（秒），超时即掐断重开
#   ROUNDS=30    最多重启几轮
set -u

AM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="$AM/runtime/l2_real/bs_min5"
PY="${PY:-C:/QuantResearch/agentmatrix-research/.venv/Scripts/python.exe}"
LOG="${LOG:-$AM/runtime/l2_real/fetch_min_vol_std_loop.log}"
BUDGET="${BUDGET:-3300}"
ROUNDS="${ROUNDS:-30}"
TOTAL=493          # = validation_panel 里的股票只数

cd "$AM" || exit 1
: > "$LOG"

for round in $(seq 1 "$ROUNDS"); do
  n=$(ls "$CACHE" | wc -l)
  if [ "$n" -ge "$TOTAL" ]; then
    echo "DONE n=$n rounds=$((round - 1))" >> "$LOG"
    exit 0
  fi
  echo "== round$round start n=$n $(date +%H:%M:%S)" >> "$LOG"
  NO_PROXY=* timeout -k 30 "$BUDGET" \
    "$PY" scripts/add_panel_min_vol_std_cols.py --no-write >> "$LOG" 2>&1
  echo "== round$round end rc=$? n=$(ls "$CACHE" | wc -l) $(date +%H:%M:%S)" >> "$LOG"
  sleep 5
done

echo "GAVE_UP n=$(ls "$CACHE" | wc -l)" >> "$LOG"

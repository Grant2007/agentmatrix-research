#!/usr/bin/env bash
# 无人值守续跑 `min_vol_std` 缓存，直到 493 只齐。
#
# 为什么需要它（三条都是实测踩的坑）：
#   1) baostock 会话会**静默挂死**：既不写新文件、日志也不再更新，
#      `_relogin()` 救不回来。所以每轮最多跑 BUDGET 秒，到点就掐断重开。
#   2) `add_panel_min_vol_std_cols.py` 是「缓存文件存在就跳过」，
#      所以掐断重启零成本，不会重抓已完成的股票。
#   3) 账号会被拉黑（`10001011 黑名单用户`），表现是日志刷 `login failed!`
#      且一只也不增长。黑名单隔天自愈，所以零增长时**长睡等自愈**，
#      而不是把轮次烧光。
#
# 单会话、不并行 —— 并行分片会互相踢登录，把账号再吃一次黑名单。
#
# 用法:  bash scripts/fetch_min_vol_std_loop.sh
#   BUDGET=3300         每轮最多跑多久（秒）
#   ROUNDS=60           最多轮数（含零增长的等待轮）
#   BLACKLIST_WAIT=1800 零增长时睡多久再试（秒）
#   STAGNANT_MAX=4      零增长最多容忍几次（默认 4 次 ≈ 2 小时）
set -u

AM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="$AM/runtime/l2_real/bs_min5"
PY="${PY:-C:/QuantResearch/agentmatrix-research/.venv/Scripts/python.exe}"
LOG="${LOG:-$AM/runtime/l2_real/fetch_min_vol_std_loop.log}"
BUDGET="${BUDGET:-3300}"
ROUNDS="${ROUNDS:-60}"
BLACKLIST_WAIT="${BLACKLIST_WAIT:-1800}"
STAGNANT_MAX="${STAGNANT_MAX:-4}"
TOTAL=493          # = validation_panel 里的股票只数

cd "$AM" || exit 1
: > "$LOG"

round=0
stagnant=0
while [ "$round" -lt "$ROUNDS" ]; do
  n=$(ls "$CACHE" | wc -l)
  if [ "$n" -ge "$TOTAL" ]; then
    echo "DONE n=$n rounds=$round $(date +%H:%M:%S)" >> "$LOG"
    exit 0
  fi
  round=$((round + 1))
  echo "== round$round start n=$n $(date +%H:%M:%S)" >> "$LOG"

  # 先探一次登录：被拉黑时别再让 fetch 脚本往里砸上百次 login（会把封禁续命）。
  if ! NO_PROXY=* "$PY" scripts/probe_baostock_login.py >> "$LOG" 2>&1; then
    echo "== blacklisted at $(date +%H:%M:%S), sleeping $BLACKLIST_WAIT s" >> "$LOG"
    sleep "$BLACKLIST_WAIT"
    continue
  fi

  NO_PROXY=* timeout -k 30 "$BUDGET" \
    "$PY" scripts/add_panel_min_vol_std_cols.py --no-write >> "$LOG" 2>&1
  rc=$?
  n2=$(ls "$CACHE" | wc -l)
  echo "== round$round end rc=$rc n=$n2 $(date +%H:%M:%S)" >> "$LOG"
  if [ "$n2" -gt "$n" ]; then
    stagnant=0
  else
    stagnant=$((stagnant + 1))
    if [ "$stagnant" -ge "$STAGNANT_MAX" ]; then
      echo "== no progress $stagnant times, sleeping $BLACKLIST_WAIT s (blacklist?) $(date +%H:%M:%S)" >> "$LOG"
      sleep "$BLACKLIST_WAIT"
      stagnant=0
    fi
  fi
  sleep 5
done

echo "GAVE_UP n=$(ls "$CACHE" | wc -l) rounds=$round" >> "$LOG"

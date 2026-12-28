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

import numpy as np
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
    # 2026-12-22 ① add_panel_open_cols.py -> panel now carries open/prev_close
    "OPEN": "open",
    "PREV_CLOSE": "prev_close",
    "FLOAT_MKT_CAP": "float_mkt_cap",
    # 2026-12-24 十八期: total market cap (baostock totalShare, PIT by pubDate)
    "MKT_CAP": "mkt_cap",
    "TOTAL_TURNOVER": "total_turnover",
    # 2026-12-22 六期 A: quarterly standardized earnings surprise (akshare EPS)
    "SUE": "sue",
    # 2026-12-23 七期: high/low (4 条 K 线微结构因子)
    "HIGH": "high",
    "LOW": "low",
    # 2026-12-23 七期 B: index_return (CSI 300) -> IVOL_60_MKT
    "INDEX_RETURN": "index_return",
    # 2026-12-23 七期 D: LEXICON descriptors need volume
    "VOLUME": "volume",
    # 2026-12-23 七期 F: quarterly gross margin (akshare 销售毛利率) -> inter_gm_turnover
    "GROSS_MARGIN": "gross_margin",
    # 2026-12-24 十六期: quarterly ROE / net margin (akshare 业绩报表, PIT by 公告日)
    "ROE": "roe",
    "NP_MARGIN": "np_margin",
    # 2026-12-24 十七期: panel only carries TTM quotes (pe_ttm/ps_ttm/pcf_ttm)
    "PE_TTM": "pe_ttm",
    "PS_TTM": "ps_ttm",
    "PCF_TTM": "pcf_ttm",
    # 2026-12-24 二十期（方案三试点）: dw_utd 需要日内分钟成交量标准差
    # 只有试点面板（validation_panel_utd.parquet）带这列，正式面板会跳过 dw_utd
    "CIRCULATION_A": "circulation_a",
    "MIN_VOL_STD": "min_vol_std",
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
    # ── ① 2026-12-22: computable now that the panel carries open/prev_close ──
    "dw_gtr": {
        # dictionary: GTR = neutralize_mv( std_20d( turnover_t / turnover_{t-1} - 1 ) )
        # (month_end, cs_industry_mv_neutralize)
        # NOT approximated: the inner core is exact; the outer
        # cs_industry_mv_neutralize (industry dummies + log mv regression
        # residual) is a cross-sectional transform that the 8-gate style
        # regression already tests, and the panel has no industry column.
        # Recorded as the raw core, with neutralize_mv flagged in open_issues.
        "formula": "STD(TURNOVER / DELAY(TURNOVER, 1) - 1, 20)", "window": 20,
        "fields": ["turnover_rate"], "direction": "positive",
        "how": "GTR core = std_20d(turnover_t/turnover_{t-1} - 1); outer neutralize_mv not applied (panel lacks industry)",
    },
    # ── 2026-12-22 五期: the 6 computable cross-source gaps (catalog) ──────
    # Same formulas as qfs factor_dict calc_expr, no proxies.
    "amihud_20": {
        "formula": "MEAN(ABS(RETURN) / TOTAL_TURNOVER, 20)", "window": 20,
        "fields": ["daily_return", "total_turnover"], "direction": "positive",
        "how": "AMIHUD_20 = mean_20d(|r_d| / total_turnover) (illiquidity)",
    },
    "turnover_20": {
        "formula": "MEAN(TURNOVER, 20)", "window": 20,
        "fields": ["turnover_rate"], "direction": "negative",
        "how": "TURNOVER_20 = mean_20d(turnover_rate)",
    },
    "turnover_change": {
        # dictionary: mean_20d(t) / mean_252d(t) - 1; the long leg is fixed at
        # 252 by the definition, so only the short window is perturbed below.
        "formula": "MEAN(TURNOVER, 20) / MEAN(TURNOVER, 252) - 1", "window": 20,
        "fields": ["turnover_rate"], "direction": "negative",
        "how": "TURNOVER_CHANGE = mean_20d/mean_252d - 1 (turnover expansion)",
    },
    "turnover_vol_60": {
        "formula": "STD(TURNOVER, 60) / MEAN(TURNOVER, 60)", "window": 60,
        "fields": ["turnover_rate"], "direction": "negative",
        "how": "TURNOVER_VOL_60 = std_60d/mean_60d (turnover coefficient of variation)",
    },
    "nret_20": {
        "formula": "MEAN(OPEN / PREV_CLOSE - 1, 20)", "window": 20,
        "fields": ["open", "prev_close"], "direction": "negative",
        "how": "NRET_20 = mean_20d(overnight return) = open/prev_close - 1",
    },
    "intraday_rev_20": {
        "formula": "-MEAN(CLOSE / OPEN - 1, 20)", "window": 20,
        "fields": ["close", "open"], "direction": "positive",
        "how": "INTRADAY_REV_20 = -mean_20d(intraday return open->close)",
    },
    # ── 2026-12-22 六期 A: the interaction candidate that is computable now ──
    # dictionary: z(lottery_max × reversal_1m) — both legs already in SPECS above,
    # expanded inline (a factor cannot reference another factor's series).
    # inter_mom_sue still needs EPS (panel has no eps column) -> left out.
    "inter_max_strev": {
        "formula": "ZSCORE(MAX(RETURN, 20) * -(CLOSE / DELAY(CLOSE, 21) - 1))",
        "window": 20,
        "fields": ["daily_return", "close"], "direction": "positive",
        "how": "INTER_MAX_STREV = cs_zscore(max_20d(r) * rev_1m); legs expanded inline, ZSCORE = cross-sectional z",
    },
    # 六期 A: needs the quarterly SUE column (add_panel_eps_cols.py -> panel 22→24 cols)
    "inter_mom_sue": {
        "formula": "ZSCORE((DELAY(CLOSE, 21) / DELAY(CLOSE, 252) - 1) * SUE)",
        "window": 252,
        "fields": ["close", "sue"], "direction": "positive",
        "how": "INTER_MOM_SUE = cs_zscore(mom_12_1 * SUE); legs expanded inline",
    },
    # ── 2026-12-23 七期: the 4 K-line microstructure gaps (high/low now in panel) ──
    # Directions follow the sign of the catalog's self-reported reproduction IC.
    "amplitude_20": {
        "formula": "MEAN((HIGH - LOW) / PREV_CLOSE, 20)", "window": 20,
        "fields": ["high", "low", "prev_close"], "direction": "positive",
        "how": "AMPLITUDE_20 = mean_20d((high-low)/prev_close) (intraday range width)",
    },
    "shadow_ratio_20": {
        "formula": "MEAN((CLOSE - LOW) / (HIGH - LOW), 20)", "window": 20,
        "fields": ["high", "low", "close"], "direction": "positive",
        "how": "SHADOW_RATIO_20 = mean_20d((close-low)/(high-low)) (close position in range)",
    },
    "plus_20": {
        "formula": "MEAN((2 * CLOSE - HIGH - LOW) / PREV_CLOSE, 20)", "window": 20,
        "fields": ["high", "low", "close", "prev_close"], "direction": "positive",
        "how": "PLUS_20 = mean_20d((2*close-high-low)/prev_close) (lower minus upper shadow)",
    },
    "kplus_20": {
        "formula": "MEAN((2 * CLOSE - HIGH - LOW) / PREV_CLOSE - (OPEN / PREV_CLOSE - 1), 20)",
        "window": 20,
        "fields": ["high", "low", "open", "close", "prev_close"], "direction": "negative",
        "how": "KPLUS_20 = mean_20d(PLUS - NRet) (shadow vs overnight gap)",
    },
    # ── 2026-12-24 十期: dw_candle_five_price_proxy 与 kplus_20 是**同一表达式两种写法** ──
    # （它用 C_t/H_t/L_t 记号 → normalize 之前认不出字段；登记记号后 std_fields 补齐）。
    # 故意照同样口径再跑一遍：八门应给出与 kplus_20 相同的结论，等于用验证器确认「疑似重复」。
    "dw_candle_five_price_proxy": {
        "formula": "MEAN((2 * CLOSE - HIGH - LOW) / PREV_CLOSE - (OPEN / PREV_CLOSE - 1), 20)",
        "window": 20,
        "fields": ["high", "low", "open", "close", "prev_close"], "direction": "negative",
        "how": "KPLUS 月度因子 = neutralize_mv(mean_20d(KPLUS))；与 kplus_20 同式（去中性化差异）",
    },
    # ── 2026-12-23 七期 B: market-model idiosyncratic vol (index_return now in panel) ──
    "ivol_60_mkt": {
        "formula": "STD(RESIDUAL(RETURN, INDEX_RETURN, 60), 60) * 252 ^ 0.5",
        "window": 60,
        "fields": ["daily_return", "index_return"], "direction": "positive",
        "how": "IVOL_60_MKT = std_60(OLS residual of stock return on CSI300 return) * sqrt(252)",
    },
    # ── 2026-12-23 七期 C: 字典里已 in_panel 但从没进过八门的两条 (macd/kdj) ──
    # 两条字典公式都是「多腿」的（MACD/SIGNAL/HIST、K/D/J），八门只能跑一条：
    # 取最常用的振荡线，取值口径写在这里，避免以后又要猜。
    "macd": {
        "formula": "EMA(CLOSE, 12) - EMA(CLOSE, 26) - EMA(EMA(CLOSE, 12) - EMA(CLOSE, 26), 9)",
        "window": 20,                    # 基准 = 12/26/9 的中位尺度，扰动时按比例缩放三条腿
        "fields": ["close"], "direction": "positive",
        "how": "MACD HIST = MACD - SIGNAL (柱状线；字典另列 MACD/SIGNAL 两条腿未单独跑)",
    },
    "kdj": {
        "formula": "SMA((CLOSE - MIN(LOW, 9)) / (MAX(HIGH, 9) - MIN(LOW, 9)) * 100, 3, 1)",
        "window": 9,                     # RSV 窗口；SMA(·,3,1) 是定义写死的递归平滑
        "fields": ["close", "high", "low"], "direction": "positive",
        "how": "KDJ 的 K 线（RSV 的 3 期递归平滑，即 SMA(RSV,3,1)；字典另列 D/J 未单独跑）",
    },
    # ── 2026-12-23 七期 D: LEXICON 描述符 8 条（in_panel 但从没进过八门）──
    # 字典允许 h∈{5,10,20,30,60}（一条 dict 记录 = 5 个窗口的变体），八门只能跑一条：
    # 统一取 h=20（与既有 momentum_12_1 / turnover_20 一族的基准窗口一致）。
    "lex_momentum": {
        "formula": "DELAY(CLOSE, 20) / CLOSE - 1", "window": 20,
        "fields": ["close"], "direction": "positive",
        "how": "ROC_h = Ref(close,h)/close - 1，h=20（字典 h∈{5,10,20,30,60}）",
    },
    "lex_realized_vol": {
        "formula": "STD(CLOSE, 20) / CLOSE", "window": 20,
        "fields": ["close"], "direction": "positive",
        "how": "STD_h = std(close,h)/close，h=20",
    },
    "lex_trend_slope": {
        "formula": "TS_SLOPE(CLOSE, 20) / CLOSE", "window": 20,
        "fields": ["close"], "direction": "positive",
        "how": "BETA_h = slope(close_t ~ t, h)/close，h=20（新算子 TS_SLOPE）",
    },
    "lex_trend_strength": {
        "formula": "TS_RSQ(CLOSE, 20)", "window": 20,
        "fields": ["close"], "direction": "positive",
        "how": "RSQR_h = R²(close ~ t) over h，h=20（新算子 TS_RSQ）",
    },
    "lex_range_position": {
        "formula": "(CLOSE - MIN(LOW, 20)) / (MAX(HIGH, 20) - MIN(LOW, 20))", "window": 20,
        "fields": ["close", "high", "low"], "direction": "positive",
        "how": "RSV_h = (close - min(low,h)) / (max(high,h) - min(low,h))，h=20",
    },
    "lex_return_balance": {
        # sum(gains) - sum(losses) == sum(all deltas) identically -> no elementwise MAX
        "formula": "SUM(DELTA(CLOSE, 1), 20) / SUM(ABS(DELTA(CLOSE, 1)), 20)", "window": 20,
        "fields": ["close"], "direction": "positive",
        "how": "SUMD_h = (sum(gains)-sum(losses))/sum(|Δclose|) 化简为 sum(Δ)/sum(|Δ|)，h=20",
    },
    "lex_relative_volume": {
        "formula": "MEAN(VOLUME, 20) / VOLUME", "window": 20,
        "fields": ["volume"], "direction": "positive",
        "how": "VMA_h = mean(volume,h)/volume，h=20",
    },
    "lex_volume_variability": {
        "formula": "STD(VOLUME, 20) / VOLUME", "window": 20,
        "fields": ["volume"], "direction": "positive",
        "how": "VSTD_h = std(volume,h)/volume，h=20",
    },
    # ── 2026-12-24 九期: LEXICON 剩余 3 条（字段本就在面板，之前 std_fields 空→漏登记）──
    "lex_updown_balance": {
        # mean(up_day) - mean(down_day) == mean(sign(Δclose)) over h
        "formula": "SUM(SIGN(DELTA(CLOSE, 1)), 20) / 20", "window": 20,
        "fields": ["close"], "direction": "positive",
        "how": "CNTD_h = mean(up_day)-mean(down_day) 化简为 mean(sign(Δclose))，h=20",
    },
    "lex_volume_trend": {
        "formula": "SUM(DELTA(VOLUME, 1), 20) / SUM(ABS(DELTA(VOLUME, 1)), 20)", "window": 20,
        "fields": ["volume"], "direction": "positive",
        "how": "VSUMD_h = (ΣΔv gains − ΣΔv losses)/Σ|Δv| = ΣΔv/Σ|Δv|，h=20",
    },
    "lex_price_volume_confirmation": {
        "formula": "CORR(CLOSE / DELAY(CLOSE, 1), LOG(1 + VOLUME / DELAY(VOLUME, 1)), 20)", "window": 20,
        "fields": ["close", "volume"], "direction": "positive",
        "how": "CORD_h = corr(close_t/close_{t-1}, log(1+volume_t/volume_{t-1}))，h=20",
    },
    # ── 2026-12-23 七期 E: mo_turnover —— 剩余 6 条 in_panel 里唯一真能算的 ──
    # 口径同 mo_pb：字典「月度平均换手率」→ 20 交易日滚动均值。
    # 注意字典 direction=positive，但 definition 写「高换手伴随后续低收益」，
    # 两处自相矛盾；八门的方向取训练段 IC 符号，故此处不影响结果，仅记录。
    "mo_turnover": {
        "formula": "MEAN(TURNOVER, 20)", "window": 20,
        "fields": ["turnover_rate"], "direction": "positive",
        "how": "月度平均换手率 → MEAN(turnover_rate, 20)；字典 direction 与 definition 符号不一致",
    },
    # ── 2026-12-23 七期 F: inter_gm_turnover —— 补 gross_margin 列后才能算 ──
    # 字典 z(gross_margin × turnover) = 横截面 z(gross_margin × turnover_rate)。
    # 无滚动窗口（z 是截面的），窗口参数记 1；direction 按字典 positive。
    "inter_gm_turnover": {
        "formula": "ZSCORE(GROSS_MARGIN * TURNOVER)", "window": 1,
        "fields": ["gross_margin", "turnover_rate"], "direction": "positive",
        "how": "z_a × z_b 的等价写法：先乘积再截面 z；字典原文 z(gross_margin × turnover)",
    },
    # ── 2026-12-24 九期: 4 条 mo_* 月频收益因子（短语表补「累计收益」后才进 in_panel）──
    # 字典是月频面板，本地面板是日频 → 沿用 mo_pb 的约定：1 个月 ≈ 21 交易日。
    "mo_return": {
        "formula": "CLOSE / DELAY(CLOSE, 21) - 1", "window": 21,
        "fields": ["close"], "direction": "positive",
        "how": "月内累计收益率 → close_t/close_{t-21}-1（月≈21 交易日）",
    },
    "mo_mom_3m": {
        "formula": "CLOSE / DELAY(CLOSE, 63) - 1", "window": 63,
        "fields": ["close"], "direction": "positive",
        "how": "过去3个月累计收益 → close_t/close_{t-63}-1（3 月≈63 交易日）",
    },
    "mo_mom_6m": {
        "formula": "CLOSE / DELAY(CLOSE, 126) - 1", "window": 126,
        "fields": ["close"], "direction": "positive",
        "how": "过去6个月累计收益 → close_t/close_{t-126}-1（6 月≈126 交易日）",
    },
    "mo_mom_12m": {
        "formula": "CLOSE / DELAY(CLOSE, 252) - 1", "window": 252,
        "fields": ["close"], "direction": "positive",
        "how": "过去12个月累计收益 → close_t/close_{t-252}-1（12 月≈252 交易日）",
    },
    # ── 2026-12-24 九期: delta_gross_margin —— normalize 把 毛利率 改成 in_panel 后才可算 ──
    # 字典 ΔGM = 毛利率_t − 毛利率_{t-4}（t−4 为 4 个季度）。面板 gross_margin 是按公告日
    # PIT 的季度值前向填充（实测同一代码 ~93 天才变一次），故 4 季度 ≈ 252 交易日。
    "delta_gross_margin": {
        "formula": "GROSS_MARGIN - DELAY(GROSS_MARGIN, 252)", "window": 252,
        "fields": ["gross_margin"], "direction": "positive",
        "how": "ΔGM = 毛利率_t − 毛利率_{t-4}（4 季度）；季度值日频前向填充 → 252 交易日近似",
    },
    # ── 2026-12-24 十四期：mo_volatility = 月内日收益率标准差 ──
    # 面板有 daily_return（RETURN 已映射），按月 ≈ 21 交易日取 STD；口径与 mo_* 同族的
    # 月度窗口约定一致（1 月 ≈ 21 交易日）。
    "mo_volatility": {
        "formula": "STD(RETURN, 21)", "window": 21,
        "fields": ["daily_return"], "direction": "positive",
        "how": "月内日收益率标准差 → STD(RETURN, 21)（月 ≈ 21 交易日）",
    },
    # ── 2026-12-24 十六期：mo_roe / mo_np_margin —— 面板补 roe、np_margin 两列后才可算 ──
    # 字典「季度 ROE 均值 / 季度销售净利率，滞后一季度前向填充」。面板这两列已是按
    # 公告日 PIT 的季度值前向填充，字典要的「滞后一季度」用 DELAY 表达：沿用
    # delta_gross_margin 的换算约定（4 季度 ≈ 252 交易日 → 1 季度 ≈ 63 交易日）。
    "mo_roe": {
        "formula": "DELAY(ROE, 63)", "window": 63,
        "fields": ["roe"], "direction": "positive",
        "how": "季度 ROE 滞后一季度前向填充 → DELAY(ROE, 63)（季度值日频前向填充，1 季≈63 交易日）",
    },
    "mo_np_margin": {
        "formula": "DELAY(NP_MARGIN, 63)", "window": 63,
        "fields": ["np_margin"], "direction": "positive",
        "how": "季度销售净利率滞后一季度前向填充 → DELAY(NP_MARGIN, 63)（1 季≈63 交易日）",
    },
    # ── 2026-12-24 十七期：mo_pe / mo_ps / mo_pcf —— 字典静态估值，面板只有 TTM 报价 ──
    # 口径同 mo_pb（「月度均值」→ 20 交易日滚动均值）。字典写 P/E、P/S、P/CF（未标 TTM），
    # 面板仅有 pe_ttm / ps_ttm / pcf_ttm，按 TTM 口径代算；已在 factor_dict 的 open_issues 记明。
    "mo_pe": {
        "formula": "MEAN(PE_TTM, 20)", "window": 20,
        "fields": ["pe_ttm"], "direction": "positive",
        "how": "P/E 月度均值 → MEAN(pe_ttm, 20)；面板无静态 pe，用 TTM 口径（同 mo_pb 的 20 日窗口约定）",
    },
    "mo_ps": {
        "formula": "MEAN(PS_TTM, 20)", "window": 20,
        "fields": ["ps_ttm"], "direction": "positive",
        "how": "P/S 月度均值 → MEAN(ps_ttm, 20)；面板无静态 ps，用 TTM 口径",
    },
    "mo_pcf": {
        "formula": "MEAN(PCF_TTM, 20)", "window": 20,
        "fields": ["pcf_ttm"], "direction": "positive",
        "how": "P/CF 月度均值 → MEAN(pcf_ttm, 20)；面板无静态 pcf，用 TTM 口径",
    },
    # ── 2026-12-24 十八期：mo_log_mcap —— log(总市值)，补 mkt_cap 列后才可测 ──
    "mo_log_mcap": {
        "formula": "LOG(MKT_CAP)", "window": 1,
        "fields": ["mkt_cap"], "direction": "positive",
        "how": "log(总市值) → LOG(mkt_cap)；mkt_cap = close * total_share（baostock totalShare，按 pubDate PIT），"
               "不再用流通市值冒充（field_map 明令不做近似替换）",
    },
    # ── 2026-12-24 二十期（方案三）: dw_utd 换手率分布均匀度 ──
    # 字典原文: UTD = neutralize_mv( std_20d(TurnVol)/mean_20d(TurnVol) )
    #           TurnVol_daily = std(分钟volume / circulation_a)
    # circulation_a 日内是常数 → std(分钟vol/circ) = std(分钟vol)/circ = min_vol_std/circulation_a
    # 只保留 core（外层 neutralize_mv 与 dw_gtr 同样未做，理由一致：面板无行业列）
    "dw_utd": {
        "formula": "STD(MIN_VOL_STD / CIRCULATION_A, 20) / MEAN(MIN_VOL_STD / CIRCULATION_A, 20)",
        "window": 20,
        "fields": ["min_vol_std", "circulation_a"], "direction": "negative",
        "how": "UTD core = std_20d(TurnVol)/mean_20d(TurnVol), TurnVol=min_vol_std/circulation_a "
               "（min_vol_std 来自腾讯 ifzq 5 分钟线、仅 2026-06-24..08-31 近端窗口）；"
               "外层 neutralize_mv 未做（面板无行业列，与 dw_gtr 同一处理）",
    },
    # ── 2026-12-25 三十一期：dw_rpv 收复失地（字典 4 条「能算但没跑」里唯一
    #    只依赖面板 32 列的）。公式完整、无改写结构，仅两处降级写在 how 里 ──
    "dw_rpv": {
        "formula": ("ZSCORE(CORR(CLOSE - OPEN, TURNOVER, 20))"
                    " - ZSCORE(CORR(OPEN - PREV_CLOSE, DELAY(TURNOVER, 1), 20))"),
        "window": 20,
        "fields": ["turnover_rate", "close", "open", "prev_close"], "direction": "positive",
        "how": "RPV = z(CCOIV) - z(COV); CCOIV = corr_20d(close-open, intraday_turnover) → TURNOVER; "
               "COV = corr_20d(open-prev_close, prev_turnover) → DELAY(TURNOVER,1); "
               "面板无 call_auction_turnover 列 → 集合竞价部分按 0 处理（近似，已在 open_issues 记录）; "
               "外层 neutralize_mv 未做（面板无行业列，与 dw_gtr / dw_utd 同处理）",
    },
}

# ── 2026-12-24 廿二期：抓新因子补位（5 条 WorldQuant Alpha101 + 1 条长期动量）──
# 库存 4 条未过八门的都是自研/自抓（dw_rpv / dw_utd / dw_momentum_volume_adjusted /
# hibor_6cebfdfe），用户明确「不行就换新的」。这 6 条来自已入库的外部因子库
# catalog_dictionary_1125.csv，公式只依赖面板 32 列，且与现有 135 条**不同族**
# （量价秩相关族，原有 lex_* / inter_* 都不做 rank-corr）。零新数据、零新列。
SPECS.update({
    "wq_alpha3": {
        "formula": "-1 * RANK(CORR(RANK(OPEN), RANK(VOLUME), 10))", "window": 10,
        "fields": ["open", "volume"], "direction": "negative",
        "how": "Alpha#3 原文 -1*rank(corr(rank(open), rank(volume), 10))；秩相关与取值区间无关",
    },
    "wq_alpha13": {
        "formula": "-1 * RANK(COV(RANK(CLOSE), RANK(VOLUME), 5))", "window": 5,
        "fields": ["close", "volume"], "direction": "negative",
        "how": "Alpha#13 原文 -1*rank(cov(rank(close), rank(volume), 5))",
    },
    "wq_alpha16": {
        "formula": "-1 * RANK(COV(RANK(HIGH), RANK(VOLUME), 5))", "window": 5,
        "fields": ["high", "volume"], "direction": "negative",
        "how": "Alpha#16 原文 -1*rank(cov(rank(high), rank(volume), 5))",
    },
    "wq_alpha44": {
        "formula": "-1 * CORR(HIGH, RANK(VOLUME), 5)", "window": 5,
        "fields": ["high", "volume"], "direction": "negative",
        "how": "Alpha#44 原文 -1*corr(high, rank(volume), 5)",
    },
    "wq_alpha15": {
        "formula": "-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3)", "window": 3,
        "fields": ["high", "volume"], "direction": "negative",
        "how": "Alpha#15 原文 -1*sum(rank(corr(rank(high), rank(volume), 3)), 3)",
    },
    "mom_24_1": {
        "formula": "DELAY(CLOSE, 21) / DELAY(CLOSE, 504) - 1", "window": 504,
        "fields": ["close"], "direction": "positive",
        "how": "24 个月动量、跳过最近 1 个月：close(t-21)/close(t-504)-1（24 月≈504 交易日）",
    },
    # ── 2026-12-28 廿八期: GTJA191 alpha1-20 里实测达标（|IC|≥0.02 且 |t|≥2）的 4 条 ──
    # 公式与 libraries/gtja191/factors.py 逐位一致（已核对秩相关 1.0000）。
    # VWAP 用 TOTAL_TURNOVER/VOLUME（= 库内 compute_vwap，amount 缺列时用 total_turnover）。
    "gtja_alpha5": {
        "formula": "-MAX(CORR(TS_RANK(VOLUME, 5), TS_RANK(HIGH, 5), 5), 3)", "window": 5,
        "fields": ["volume", "high"], "direction": "positive",
        "how": "GTJA191 alpha5 = -tsmax(corr(tsrank(vol,5), tsrank(high,5), 5), 3)；实测 IC +0.030 t=9.5",
    },
    "gtja_alpha10": {
        "formula": "RANK(MAX(IF(RETURN < 0, STD(RETURN, 20) * STD(RETURN, 20), CLOSE * CLOSE), 5))",
        "window": 20,
        "fields": ["daily_return", "close"], "direction": "negative",
        "how": "GTJA191 alpha10 = rank(tsmax(if(ret<0, std(ret,20)^2, close^2), 5))；实测 IC -0.028 t=-6.0",
    },
    "gtja_alpha12": {
        "formula": "RANK(OPEN - MEAN(TOTAL_TURNOVER / VOLUME, 10)) * (-1 * RANK(ABS(CLOSE - TOTAL_TURNOVER / VOLUME)))",
        "window": 10,
        "fields": ["open", "total_turnover", "volume", "close"], "direction": "positive",
        "how": "GTJA191 alpha12 = rank(open-mean(vwap,10)) * -rank(abs(close-vwap))；实测 IC +0.028 t=5.8",
    },
    "gtja_alpha16": {
        "formula": "-MAX(CORR(RANK(VOLUME), RANK(TOTAL_TURNOVER / VOLUME), 5), 5)", "window": 5,
        "fields": ["volume", "total_turnover"], "direction": "positive",
        "how": "GTJA191 alpha16 = -tsmax(corr(rank(vol), rank(vwap), 5), 5)；实测 IC +0.022 t=9.5",
    },
    # ── 2026-12-28 廿八期: Alpha101 首次全量筛查（83 条）里「低换手+与市值正交」的 4 条 ──
    # 公式与 libraries/alpha101/factors.py 逐位一致（已核对秩相关 1.0000）。
    # 不含 alpha26：它与已过八门的 gtja_alpha5 是同一公式（corr=1.0），不重复占名额。
    "wq_alpha40": {
        "formula": "-1 * RANK(STD(HIGH, 10)) * CORR(HIGH, VOLUME, 10)", "window": 10,
        "fields": ["high", "volume"], "direction": "negative",
        "how": "Alpha#40 原文 -1*rank(std(high,10))*corr(high,volume,10)；初筛 IC +0.042 t=7.4 换手0.12",
    },
    "wq_alpha24": {
        "formula": ("IF(SAFE_DIV(DELTA(MEAN(CLOSE, 100), 100), DELAY(CLOSE, 100)) <= 0.05,"
                    " -(CLOSE - MIN(CLOSE, 100)), -DELTA(CLOSE, 3))"), "window": 100,
        "fields": ["close"], "direction": "positive",
        "how": "Alpha#24 原文：100 日均线变化率 ≤0.05 时取 -(close-min(close,100))，否则 -delta(close,3)；初筛 IC +0.037 t=6.7",
    },
    "wq_alpha50": {
        "formula": "-1 * MAX(RANK(CORR(RANK(VOLUME), RANK(TOTAL_TURNOVER / VOLUME), 5)), 5)", "window": 5,
        "fields": ["volume", "total_turnover"], "direction": "negative",
        "how": "Alpha#50 原文 -1*max(rank(corr(rank(vol),rank(vwap),5)),5)，vwap=TOTAL_TURNOVER/VOLUME；初筛 IC +0.018 t=5.2",
    },
    "wq_alpha6": {
        "formula": "-1 * CORR(OPEN, VOLUME, 10)", "window": 10,
        "fields": ["open", "volume"], "direction": "negative",
        "how": "Alpha#6 原文 -1*corr(open,volume,10)；初筛 IC +0.020 t=4.2",
    },
    # ── 2026-12-28 廿九期: Alpha158 / quant_api_33 回扫（183 条）里挑出的 6 条 ──
    # 挑法：过 IC 门 + 换手<0.5 + 与市值正交<0.3 + 覆盖率>=0.95，再按 |t| 贪心取
    # 互相关<0.7 的代表（避免 8 条全是波动率换窗口）。公式已与库内实现逐位对账。
    "a158_klen": {
        "formula": "(HIGH - LOW) / OPEN", "window": 1,
        "fields": ["high", "low", "open"], "direction": "negative",
        "how": "Alpha158 KLEN 实体长度 (h-l)/o；初筛 IC +0.054 t=7.5 换手0.42",
    },
    "a158_cord60": {
        "formula": "CORR(CLOSE / DELAY(CLOSE, 1), LOG(1 + VOLUME / DELAY(VOLUME, 1)), 60)",
        "window": 60, "fields": ["close", "volume"], "direction": "negative",
        "how": "Alpha158 CORD60 收益与成交量比的 60 日相关；初筛 IC +0.044 t=7.4 换手0.02",
    },
    "a158_std5": {
        "formula": "STD(CLOSE, 5) / CLOSE", "window": 5,
        "fields": ["close"], "direction": "negative",
        "how": "Alpha158 STD5 5 日波动率/收盘价；初筛 IC +0.049 t=7.1",
    },
    "q33_max_ret_1m": {
        "formula": "MAX(CLOSE / DELAY(CLOSE, 1) - 1, 21)", "window": 21,
        "fields": ["close"], "direction": "negative",
        "how": "quant_api_33 max_ret_1m 近 21 日最大单日涨幅；初筛 IC +0.053 t=6.9 换手0.04",
    },
    "a158_min30": {
        "formula": "MIN(LOW, 30) / CLOSE", "window": 30,
        "fields": ["low", "close"], "direction": "positive",
        "how": "Alpha158 MIN30 30 日最低价/收盘价；初筛 IC +0.035 t=5.2",
    },
    "a158_max20": {
        "formula": "MAX(HIGH, 20) / CLOSE", "window": 20,
        "fields": ["high", "close"], "direction": "positive",
        "how": "Alpha158 MAX20 20 日最高价/收盘价；初筛 IC +0.029 t=3.7",
    },
    # ── 2026-12-28 三十期: 用「事前 retention」筛出的 6 条（第 37 批）──
    # 前一批 6 条里 5 条卡 residual_ic（retention 0.157-0.258）。本轮先复刻八门的
    # 风格中性化，在送批前算出 retention（10 条已知对照 corr=0.992、bias -0.078），
    # 再在 retention>=0.45 的 17 条里按 |t| 贪心选「互相关<0.7 且与合格池 7 条<0.7」。
    "a158_cord20": {
        "formula": "CORR(CLOSE / DELAY(CLOSE, 1), LOG(1 + VOLUME / DELAY(VOLUME, 1)), 20)",
        "window": 20, "fields": ["close", "volume"], "direction": "negative",
        "how": "CORD20 收益与成交量比的 20 日相关；初筛 IC +0.030 t=5.79 换手0.048 预测ret=0.620",
    },
    "a158_cord10": {
        "formula": "CORR(CLOSE / DELAY(CLOSE, 1), LOG(1 + VOLUME / DELAY(VOLUME, 1)), 10)",
        "window": 10, "fields": ["close", "volume"], "direction": "negative",
        "how": "CORD10；初筛 IC +0.015 t=2.88 换手0.103 预测ret=0.706",
    },
    "a158_corr5": {
        "formula": "CORR(CLOSE, LOG(1 + VOLUME), 5)", "window": 5,
        "fields": ["close", "volume"], "direction": "negative",
        "how": "CORR5 收盘价与 log(量+1) 的 5 日相关；初筛 IC +0.021 t=4.58 换手0.329 预测ret=0.708",
    },
    "a158_corr30": {
        "formula": "CORR(CLOSE, LOG(1 + VOLUME), 30)", "window": 30,
        "fields": ["close", "volume"], "direction": "negative",
        "how": "CORR30；初筛 IC +0.014 t=2.46 换手0.021 预测ret=0.504",
    },
    "a158_rsqr30": {
        "formula": "TS_RSQ(CLOSE, 30)", "window": 30,
        "fields": ["close"], "direction": "positive",
        "how": "RSQR30 = R²(close ~ t) 60→30 日；初筛 IC +0.014 t=3.68 换手0.030 预测ret=0.502",
    },
    "a158_vma60": {
        "formula": "MEAN(VOLUME, 60) / VOLUME", "window": 60,
        "fields": ["volume"], "direction": "negative",
        "how": "VMA60 = mean(volume,60)/volume；初筛 IC +0.013 t=2.77 换手0.380 预测ret=1.553",
    },
    # ── 三十一期（第 38 批，成本门也做成事前可算后的 2 条互不重复代表） ──
    "a158_cord30": {
        "formula": "CORR(CLOSE / DELAY(CLOSE, 1), LOG(1 + VOLUME / DELAY(VOLUME, 1)), 30)",
        "window": 30, "fields": ["close", "volume"], "direction": "negative",
        "how": "CORD30 收益与成交量比的 30 日相关（取负）；初筛 IC 0.0282 t 5.34 预测ret=0.672 预测净年化+1.5%",
    },
    "a158_beta60": {
        "formula": "TS_SLOPE(CLOSE, 60) / CLOSE", "window": 60,
        "fields": ["close"], "direction": "positive",
        "how": "BETA60 = 60 日收盘价对时间回归斜率/收盘价（趋势陡度）；初筛 IC 0.0152 t 1.90 预测ret=0.670 预测净年化+1.9%",
    },
    # ── 三十二期（第 39 批，三道门全部事前化后筛出的唯一代表） ──
    "a158_imax60": {
        "formula": "ARGMAX(HIGH, 60) / 60", "window": 60,
        "fields": ["high"], "direction": "positive",
        "how": "IMAX60 = 60 日内最高价距今天数/60（1-indexed，越接近 1 说明最高价就在最近）；"
               "初筛 IC +0.013 t=2.15 换手0.056 预测ret=0.929 预测净年化+2.8% 预测覆盖率1.003",
    },
})


# configs/validation_gates.yaml → perturbation.multipliers (keep in sync)
PERTURB_MULTIPLIERS = (0.8, 1.2)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 8-gate `parameter_perturbation` needs a second, window-perturbed series for
# every factor: rows whose factor_name is "<factor_id>|window=<w>" where w =
# round(base_window * multiplier) for each multiplier in
# configs/validation_gates.yaml → perturbation.multipliers (0.8 / 1.2).
# Without them the gate is recorded as unmeasured and rules A+B (接龙10) make it
# NOT passed — that is why all 6 factors failed this gate on the first ④-b run.
def _perturbed_formula(fid: str, window: int) -> str:
    """Formula for `fid` with its window parameter replaced by `window`."""
    if fid == "audit_low_turnover":
        return "-TURNOVER"                                   # window-less by nature
    if fid == "mo_pb":
        return f"MEAN(PB, {window})"
    if fid == "lottery_max":
        return f"MAX(RETURN, {window})"
    if fid == "momentum_12_1":
        # base: DELAY(CLOSE,21)/DELAY(CLOSE,252); scale the short leg with the long
        short = max(1, int(round(21 * window / 252)))
        return f"DELAY(CLOSE, {short}) / DELAY(CLOSE, {window}) - 1"
    if fid == "reversal_1m":
        return f"-(CLOSE / DELAY(CLOSE, {window}) - 1)"
    if fid == "audit_book_to_price":
        return "SAFE_DIV(1, PB)"                             # window-less by nature
    if fid == "dw_gtr":
        return f"STD(TURNOVER / DELAY(TURNOVER, 1) - 1, {window})"
    # ── 五期 6 条缺口：只有窗口可动的地方动，定义里写死的腿（252）不动 ──
    if fid == "amihud_20":
        return f"MEAN(ABS(RETURN) / TOTAL_TURNOVER, {window})"
    if fid == "turnover_20":
        return f"MEAN(TURNOVER, {window})"
    if fid == "turnover_change":
        return f"MEAN(TURNOVER, {window}) / MEAN(TURNOVER, 252) - 1"
    if fid == "turnover_vol_60":
        return f"STD(TURNOVER, {window}) / MEAN(TURNOVER, {window})"
    if fid == "nret_20":
        return f"MEAN(OPEN / PREV_CLOSE - 1, {window})"
    if fid == "intraday_rev_20":
        return f"-MEAN(CLOSE / OPEN - 1, {window})"
    if fid == "inter_max_strev":
        # only the MAX leg has a window; the reversal leg is fixed at 21
        return f"ZSCORE(MAX(RETURN, {window}) * -(CLOSE / DELAY(CLOSE, 21) - 1))"
    if fid == "inter_mom_sue":
        # scale the short leg with the long one (same rule as momentum_12_1);
        # SUE is quarterly and window-less -> untouched
        short = max(1, int(round(21 * window / 252)))
        return f"ZSCORE((DELAY(CLOSE, {short}) / DELAY(CLOSE, {window}) - 1) * SUE)"
    # ── 七期 4 条 K 线微结构：只有 20 日窗口可动 ──
    if fid == "amplitude_20":
        return f"MEAN((HIGH - LOW) / PREV_CLOSE, {window})"
    if fid == "shadow_ratio_20":
        return f"MEAN((CLOSE - LOW) / (HIGH - LOW), {window})"
    if fid == "plus_20":
        return f"MEAN((2 * CLOSE - HIGH - LOW) / PREV_CLOSE, {window})"
    if fid == "kplus_20":
        return f"MEAN((2 * CLOSE - HIGH - LOW) / PREV_CLOSE - (OPEN / PREV_CLOSE - 1), {window})"
    if fid == "dw_candle_five_price_proxy":
        return f"MEAN((2 * CLOSE - HIGH - LOW) / PREV_CLOSE - (OPEN / PREV_CLOSE - 1), {window})"
    if fid == "ivol_60_mkt":
        # both windows are the same 60d leg (regression window + residual std)
        return f"STD(RESIDUAL(RETURN, INDEX_RETURN, {window}), {window}) * 252 ^ 0.5"
    # ── 七期 C: macd/kdj 2 条多腿因子的扰动 ──
    if fid == "macd":
        # 12/26/9 must scale together, otherwise the hist loses its meaning
        fast = max(2, int(round(12 * window / 20)))
        slow = max(fast + 1, int(round(26 * window / 20)))
        sig = max(2, int(round(9 * window / 20)))
        return (f"EMA(CLOSE, {fast}) - EMA(CLOSE, {slow})"
                f" - EMA(EMA(CLOSE, {fast}) - EMA(CLOSE, {slow}), {sig})")
    if fid == "kdj":
        # RSV window moves; SMA(.,3,1) is fixed by the definition
        return f"SMA((CLOSE - MIN(LOW, {window})) / (MAX(HIGH, {window}) - MIN(LOW, {window})) * 100, 3, 1)"
    # ── 七期 D: lex_* 8 条 —— h 就是唯一的窗口参数 ──
    if fid == "lex_momentum":
        return f"DELAY(CLOSE, {window}) / CLOSE - 1"
    if fid == "lex_realized_vol":
        return f"STD(CLOSE, {window}) / CLOSE"
    if fid == "lex_trend_slope":
        return f"TS_SLOPE(CLOSE, {window}) / CLOSE"
    if fid == "lex_trend_strength":
        return f"TS_RSQ(CLOSE, {window})"
    if fid == "lex_range_position":
        return f"(CLOSE - MIN(LOW, {window})) / (MAX(HIGH, {window}) - MIN(LOW, {window}))"
    if fid == "lex_return_balance":
        return f"SUM(DELTA(CLOSE, 1), {window}) / SUM(ABS(DELTA(CLOSE, 1)), {window})"
    if fid == "lex_relative_volume":
        return f"MEAN(VOLUME, {window}) / VOLUME"
    if fid == "lex_volume_variability":
        return f"STD(VOLUME, {window}) / VOLUME"
    if fid == "lex_updown_balance":
        return f"SUM(SIGN(DELTA(CLOSE, 1)), {window}) / {window}"
    if fid == "lex_volume_trend":
        return f"SUM(DELTA(VOLUME, 1), {window}) / SUM(ABS(DELTA(VOLUME, 1)), {window})"
    if fid == "lex_price_volume_confirmation":
        return f"CORR(CLOSE / DELAY(CLOSE, 1), LOG(1 + VOLUME / DELAY(VOLUME, 1)), {window})"
    if fid == "mo_turnover":
        return f"MEAN(TURNOVER, {window})"
    if fid == "inter_gm_turnover":
        return "ZSCORE(GROSS_MARGIN * TURNOVER)"            # window-less: z is cross-sectional
    if fid == "delta_gross_margin":
        return f"GROSS_MARGIN - DELAY(GROSS_MARGIN, {window})"
    if fid in ("mo_return", "mo_mom_3m", "mo_mom_6m", "mo_mom_12m"):
        return f"CLOSE / DELAY(CLOSE, {window}) - 1"       # 窗口可动，收益腿不动
    if fid == "mo_volatility":
        return f"STD(RETURN, {window})"                    # 窗口可动
    if fid == "mo_roe":
        return f"DELAY(ROE, {window})"                     # 滞后季度窗口可动
    if fid == "mo_np_margin":
        return f"DELAY(NP_MARGIN, {window})"               # 滞后季度窗口可动
    if fid == "mo_pe":
        return f"MEAN(PE_TTM, {window})"                   # 窗口可动
    if fid == "mo_ps":
        return f"MEAN(PS_TTM, {window})"
    if fid == "mo_pcf":
        return f"MEAN(PCF_TTM, {window})"
    if fid == "mo_log_mcap":
        return "LOG(MKT_CAP)"                              # window-less by nature
    if fid == "dw_utd":
        # 只有 20 日窗口可动；min_vol_std/circulation_a 是日内腿，不动
        return (f"STD(MIN_VOL_STD / CIRCULATION_A, {window})"
                f" / MEAN(MIN_VOL_STD / CIRCULATION_A, {window})")
    if fid == "dw_rpv":
        # 两个 corr 的窗口同源（原文同为 20 日），一起缩放
        return (f"ZSCORE(CORR(CLOSE - OPEN, TURNOVER, {window}))"
                f" - ZSCORE(CORR(OPEN - PREV_CLOSE, DELAY(TURNOVER, 1), {window}))")
    # ── 廿二期 6 条新因子：只动窗口参数，公式结构不动 ──
    if fid == "wq_alpha3":
        return f"-1 * RANK(CORR(RANK(OPEN), RANK(VOLUME), {window}))"
    if fid == "wq_alpha13":
        return f"-1 * RANK(COV(RANK(CLOSE), RANK(VOLUME), {window}))"
    if fid == "wq_alpha16":
        return f"-1 * RANK(COV(RANK(HIGH), RANK(VOLUME), {window}))"
    if fid == "wq_alpha44":
        return f"-1 * CORR(HIGH, RANK(VOLUME), {window})"
    if fid == "wq_alpha15":
        # 内层 corr 窗口与外层 sum 窗口在原文里同为 3，扰动时一起按比例缩放
        return f"-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), {window})), {window})"
    if fid == "mom_24_1":
        # 与 momentum_12_1 同规则：短腿按长腿等比例缩放
        short = max(1, int(round(21 * window / 504)))
        return f"DELAY(CLOSE, {short}) / DELAY(CLOSE, {window}) - 1"
    # ── 廿八期 GTJA191 4 条：内层窗口按同一比例缩放，写死的常数项不动 ──
    if fid == "gtja_alpha5":
        # 基准 5/5/3：TS_RANK 与 CORR 同为 5（一起动），TS_MAX 的 3 按比例跟
        k = max(1, int(round(3 * window / 5)))
        return f"-MAX(CORR(TS_RANK(VOLUME, {window}), TS_RANK(HIGH, {window}), {window}), {k})"
    if fid == "gtja_alpha10":
        # 基准 20/5：STD 的 20 动，TS_MAX 的 5 按比例跟
        k = max(1, int(round(5 * window / 20)))
        return (f"RANK(MAX(IF(RETURN < 0, STD(RETURN, {window}) * STD(RETURN, {window}),"
                f" CLOSE * CLOSE), {k}))")
    if fid == "gtja_alpha12":
        # 只有 MEAN 的 10 日窗口可动；VWAP 腿与两个 RANK 都是定义写死
        return (f"RANK(OPEN - MEAN(TOTAL_TURNOVER / VOLUME, {window}))"
                f" * (-1 * RANK(ABS(CLOSE - TOTAL_TURNOVER / VOLUME)))")
    if fid == "gtja_alpha16":
        # 基准 5/5：CORR 与 TS_MAX 同为 5，一起动
        return f"-MAX(CORR(RANK(VOLUME), RANK(TOTAL_TURNOVER / VOLUME), {window}), {window})"
    # ── 廿八期 Alpha101 4 条：只动窗口参数，公式结构不动 ──
    if fid == "wq_alpha40":
        # STD 与 CORR 的窗口在原文里同为 10，一起按比例缩放
        return f"-1 * RANK(STD(HIGH, {window})) * CORR(HIGH, VOLUME, {window})"
    if fid == "wq_alpha24":
        # MEAN/DELTA/MIN 的 100 一起动；DELTA(CLOSE,3) 是写死短腿，按比例跟
        short = max(1, int(round(3 * window / 100)))
        return (f"IF(SAFE_DIV(DELTA(MEAN(CLOSE, {window}), {window}), DELAY(CLOSE, {window})) <= 0.05,"
                f" -(CLOSE - MIN(CLOSE, {window})), -DELTA(CLOSE, {short}))")
    if fid == "wq_alpha50":
        # 内层 CORR 与外层 MAX 同为 5，一起动
        return (f"-1 * MAX(RANK(CORR(RANK(VOLUME), RANK(TOTAL_TURNOVER / VOLUME), {window})),"
                f" {window})")
    if fid == "wq_alpha6":
        return f"-1 * CORR(OPEN, VOLUME, {window})"
    # ── 廿九期 Alpha158 / quant_api_33 6 条：只动窗口 ──
    if fid == "a158_klen":
        return "(HIGH - LOW) / OPEN"              # window-less by nature
    if fid == "a158_cord60":
        # CORR 内层 DELAY(...,1) 是写死短腿，随比例跟（60→48/72 时仍为 1）
        short = max(1, int(round(1 * window / 60)))
        return (f"CORR(CLOSE / DELAY(CLOSE, {short}),"
                f" LOG(1 + VOLUME / DELAY(VOLUME, {short})), {window})")
    if fid == "a158_std5":
        return f"STD(CLOSE, {window}) / CLOSE"
    if fid == "q33_max_ret_1m":
        return f"MAX(CLOSE / DELAY(CLOSE, 1) - 1, {window})"
    if fid == "a158_min30":
        return f"MIN(LOW, {window}) / CLOSE"
    if fid == "a158_max20":
        return f"MAX(HIGH, {window}) / CLOSE"
    # ── 三十期 6 条（事前 retention 筛出的第 37 批）：只动窗口 ──
    if fid in ("a158_cord20", "a158_cord10"):
        # CORD_h 的 DELAY 天生是 1（日环比），不随窗口缩放
        return (f"CORR(CLOSE / DELAY(CLOSE, 1),"
                f" LOG(1 + VOLUME / DELAY(VOLUME, 1)), {window})")
    if fid in ("a158_corr5", "a158_corr30"):
        return f"CORR(CLOSE, LOG(1 + VOLUME), {window})"
    if fid == "a158_rsqr30":
        return f"TS_RSQ(CLOSE, {window})"
    if fid == "a158_vma60":
        return f"MEAN(VOLUME, {window}) / VOLUME"
    if fid == "a158_cord30":
        # CORD_h 的 DELAY 天生是 1（日环比），不随窗口缩放
        return (f"CORR(CLOSE / DELAY(CLOSE, 1),"
                f" LOG(1 + VOLUME / DELAY(VOLUME, 1)), {window})")
    if fid == "a158_beta60":
        return f"TS_SLOPE(CLOSE, {window}) / CLOSE"
    if fid == "a158_imax60":
        # IMAX_h = argmax(HIGH, h) / h（1-indexed，最旧→最新）；窗口随扰动缩放
        return f"ARGMAX(HIGH, {window}) / {window}"
    raise KeyError(fid)


def build(panel_path: Path, out_dir: Path, only: list[str] | None = None) -> dict:
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)

    def _series(fid: str, formula: str, series_name: str) -> pd.DataFrame:
        fn = compile_formula(formula, field_map=FIELD_MAP, alpha_name=f"_{fid}")
        values = pd.Series(fn(panel)).replace([np.inf, -np.inf], np.nan)
        # 2026-12-24 廿二期: CORR/COV 在窗口内自变量恒定时会除零 → ±inf；
        # 八门 loader 只接受有限值（"value contains a non-finite value"），
        # 这种退化窗口等价于「算不出」，统一按缺失处理。
        return pd.DataFrame({
            "date": panel["date"].to_numpy(),
            "code": panel["code"].astype(str).to_numpy(),
            "factor_name": series_name,
            "value": values.to_numpy(),
        })

    frames = []
    skipped: list[str] = []
    for fid, spec in SPECS.items():
        if only and fid not in only:
            continue
        missing = [c for c in spec["fields"] if c not in panel.columns]
        if missing:
            # 2026-12-24 二十期：正式面板（32 列）没有 min_vol_std，dw_utd 自动跳过，
            # 这样同一份脚本能同时服务「正式面板 48 条」和「试点面板 +dw_utd」
            skipped.append(f"{fid}(missing {','.join(missing)})")
            continue
        frames.append(_series(fid, spec["formula"], fid))
        # perturbed variants for the parameter_perturbation gate
        for mult in PERTURB_MULTIPLIERS:
            w = max(1, int(round(spec["window"] * float(mult))))
            variant = f"{fid}|window={w}"
            if variant not in {f["factor_name"].iloc[0] for f in frames}:
                frames.append(_series(fid, _perturbed_formula(fid, w), variant))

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
        # sidecar keys are BASE ids only (loader rejects the "|window=" marker here);
        # perturbed series live in the parquet under "<id>|window=<w>".
        "factors": {fid: {"window": s["window"]} for fid, s in SPECS.items()
                    if (not only or fid in only)
                    and fid not in {z.split("(")[0] for z in skipped}},
        "value_definition": "; ".join(
            f"{fid} = {s['formula']} ({s['how']})" for fid, s in SPECS.items()
            if (not only or fid in only)
            and fid not in {z.split("(")[0] for z in skipped}),
        "perturbation_multipliers": PERTURB_MULTIPLIERS,
        "skipped_factors": skipped,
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
    } for fid, s in SPECS.items()
        if (not only or fid in only) and fid not in {z.split("(")[0] for z in skipped}])
    cand.to_csv(out_dir / "candidates.csv", index=False, encoding="utf-8")
    return sidecar


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runtime" / "l2" / "gate_inputs"))
    ap.add_argument("--only", default="", help="comma-separated factor ids (trial runs)")
    args = ap.parse_args()
    sc = build(Path(args.panel), Path(args.out),
               only=[x.strip() for x in args.only.split(",") if x.strip()] or None)
    print("factor_values:", sc["row_count"], "rows", sc["data_start"], "->", sc["data_end"])
    print("factors:", ", ".join(sc["factors"]))
    if sc.get("skipped_factors"):
        print("skipped:", "; ".join(sc["skipped_factors"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

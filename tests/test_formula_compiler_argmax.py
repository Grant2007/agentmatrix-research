"""TEST-ONLY coverage for the rolling argmax operator (ARGMAX).

Synthetic panel — no market data.  Guards the 2026-12-28 第39批 registration:
Alpha158's IMAX60 = ARGMAX(HIGH, 60) / 60 could not reach the eight gates
because the compiler had no ARGMAX entry (ts_argmax existed in operators.py but
was never registered, so `ARGMAX(...)` fell through to the generic-call branch).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research_core.factor_lab.formula_compiler import compile_formula

WINDOW = 20
FM = {"HIGH": "high"}


def _ramp(n: int = 40) -> pd.DataFrame:
    """Monotone ramp: the rolling max is always the newest bar -> 1-indexed = window."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=n, freq="B"),
            "code": ["A"] * n,
            "high": np.arange(1.0, n + 1.0),
        }
    )


def _with_peak_at_newest(n: int = 40) -> pd.DataFrame:
    """Flat 1.0 with a single spike at the very last bar -> argmax = window."""
    values = np.ones(n)
    values[-1] = 99.0
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=n, freq="B"),
            "code": ["A"] * n,
            "high": values,
        }
    )


def test_argmax_is_1based_position_of_window_max() -> None:
    """Ramp + spike at the newest bar => the max sits at position `window` (1-based)."""
    values = compile_formula("ARGMAX(HIGH, 20)", field_map=FM, alpha_name="_a")(_with_peak_at_newest())
    assert values.to_numpy()[-1] == pytest.approx(20.0)


def test_argmax_warmup_is_window_minus_one() -> None:
    values = compile_formula("ARGMAX(HIGH, 20)", field_map=FM, alpha_name="_w")(_ramp()).to_numpy()
    assert np.isnan(values[: WINDOW - 1]).all()
    assert np.isfinite(values[WINDOW - 1:]).all()


def test_argmax_stays_within_one_to_window() -> None:
    values = compile_formula("ARGMAX(HIGH, 20)", field_map=FM, alpha_name="_r")(_ramp()).to_numpy()
    tail = values[WINDOW - 1:]
    assert (tail >= 1.0).all() and (tail <= float(WINDOW)).all()


def test_the_gate_formula_compiles_and_normalises() -> None:
    """Exactly the shape build_gate_inputs_from_panel emits for a158_imax60."""
    frame = _with_peak_at_newest(n=70)   # window=60 needs > 60 rows of history
    values = compile_formula("ARGMAX(HIGH, 60) / 60", field_map=FM, alpha_name="_g")(frame)
    assert values.notna().sum() > 0
    assert values.to_numpy()[-1] == pytest.approx(1.0)

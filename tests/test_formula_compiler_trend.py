"""TEST-ONLY coverage for the rolling trend operators (TS_SLOPE / TS_RSQ).

Synthetic panel — no market data.  Guards the 2026-12-23 registration: the
LEXICON descriptors lex_trend_slope / lex_trend_strength were marked in-panel but
could never reach the eight gates because `REGBETA(x, SEQUENCE(n), n)` drops its
window argument inside the compiler (TypeError on SequenceSpec).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research_core.factor_lab.formula_compiler import compile_formula

WINDOW = 20


def _panel(n: int = 60) -> pd.DataFrame:
    """A perfect ramp: slope must be exactly 1 and R² exactly 1."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=n, freq="B"),
            "code": ["A"] * n,
            "close": np.arange(1.0, n + 1.0),
        }
    )


def _noisy(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=n, freq="B"),
            "code": ["A"] * n,
            "close": np.arange(1.0, n + 1.0) + rng.normal(0.0, 0.3, n),
        }
    )


def test_slope_and_rsq_are_exact_on_a_ramp() -> None:
    fm = {"CLOSE": "close"}
    slope = compile_formula("TS_SLOPE(CLOSE, 20)", field_map=fm, alpha_name="_s")(_panel())
    rsq = compile_formula("TS_RSQ(CLOSE, 20)", field_map=fm, alpha_name="_r")(_panel())
    tail = slice(WINDOW - 1, None)
    assert np.allclose(slope.to_numpy()[tail], 1.0)
    assert np.allclose(rsq.to_numpy()[tail], 1.0)


def test_warmup_is_exactly_window_minus_one() -> None:
    fm = {"CLOSE": "close"}
    for formula in ("TS_SLOPE(CLOSE, 20)", "TS_RSQ(CLOSE, 20)"):
        values = compile_formula(formula, field_map=fm, alpha_name="_w")(_panel()).to_numpy()
        assert np.isnan(values[: WINDOW - 1]).all(), formula
        assert np.isfinite(values[WINDOW - 1:]).all(), formula


def test_rsq_stays_in_unit_interval_and_slope_tracks_the_drift() -> None:
    fm = {"CLOSE": "close"}
    frame = _noisy()
    slope = compile_formula("TS_SLOPE(CLOSE, 20)", field_map=fm, alpha_name="_ns")(frame)
    rsq = compile_formula("TS_RSQ(CLOSE, 20)", field_map=fm, alpha_name="_nr")(frame)
    rsq_values = rsq.to_numpy()[WINDOW - 1:]
    assert (rsq_values >= 0.0).all() and (rsq_values <= 1.0).all()
    # the series drifts up by ~1 per day, so the slope must sit near 1
    assert np.isclose(slope.to_numpy()[-1], 1.0, atol=0.15)


@pytest.mark.parametrize("formula", ["TS_SLOPE(CLOSE, 20) / CLOSE", "TS_RSQ(CLOSE, 20)"])
def test_the_two_gate_formulas_compile(formula: str) -> None:
    """Exactly the shapes build_gate_inputs_from_panel emits for the lex_* pair."""
    values = compile_formula(formula, field_map={"CLOSE": "close"}, alpha_name="_g")(_panel())
    assert values.notna().sum() > 0

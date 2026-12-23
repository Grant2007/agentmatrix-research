"""TEST-ONLY coverage for the EMA operator (and SMA, which KDJ relies on).

Synthetic panel — no market data.  Guards the 2026-12-23 registration: MACD needs
EMA_12/26/9 and the dictionary lists macd/kdj as in-panel, so a missing EMA would
have blocked both from ever reaching the eight gates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research_core.factor_lab.formula_compiler import compile_formula


def _panel(n: int = 40) -> pd.DataFrame:
    """One code, a deterministic ramp so the recursion is checkable by hand."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=n, freq="B"),
            "code": ["A"] * n,
            "close": np.arange(1.0, n + 1.0),
        }
    )


def test_ema_matches_the_recursion_by_hand() -> None:
    df = _panel()
    got = compile_formula("EMA(CLOSE, 3)", field_map={"CLOSE": "close"})(df).to_numpy()
    alpha = 2.0 / 4.0
    want = [1.0]
    for value in range(2, len(df) + 1):
        want.append(alpha * value + (1.0 - alpha) * want[-1])
    assert np.allclose(got, want)


def test_ema_seeds_on_first_observation_and_stays_complete() -> None:
    """No warm-up NaNs: the seed is the first price, so every row is populated."""
    series = compile_formula("EMA(CLOSE, 12)", field_map={"CLOSE": "close"})(_panel())
    assert series.notna().all()
    assert series.iloc[0] == 1.0


def test_macd_hist_compiles_and_is_finite() -> None:
    """The exact gate formula shape: MACD minus its own 9-period EMA."""
    formula = (
        "EMA(CLOSE, 12) - EMA(CLOSE, 26)"
        " - EMA(EMA(CLOSE, 12) - EMA(CLOSE, 26), 9)"
    )
    hist = compile_formula(formula, field_map={"CLOSE": "close"})(_panel(120))
    assert np.isfinite(hist.to_numpy()).all()
    assert hist.iloc[0] == 0.0, "at t0 the two EMAs are seeded identically"


@pytest.mark.parametrize("window", [9])
def test_kdj_k_uses_recursive_sma(window: int) -> None:
    """KDJ's K leg = SMA(RSV, 3, 1); RSV must stay inside [0, 100]."""
    n = 40
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=n, freq="B"),
            "code": ["A"] * n,
            "close": np.linspace(10.0, 14.0, n),
            "high": np.linspace(10.5, 14.5, n),
            "low": np.linspace(9.5, 13.5, n),
        }
    )
    formula = (
        f"SMA((CLOSE - MIN(LOW, {window})) / (MAX(HIGH, {window}) "
        f"- MIN(LOW, {window})) * 100, 3, 1)"
    )
    k = compile_formula(
        formula, field_map={"CLOSE": "close", "HIGH": "high", "LOW": "low"}
    )(df).to_numpy()

    # RSV needs a full `window` lookback, so the first window-1 rows are NaN by
    # construction; everything after is the warmed-up SMA recursion.
    assert np.isnan(k[:window - 1]).all()
    tail = k[window - 1:]
    assert np.isfinite(tail).all()
    assert 0.0 <= tail.min() and tail.max() <= 100.0

"""TEST-ONLY coverage for the cross-sectional z-score operator (ZSCORE / Z).

Synthetic panel — no market data.  Guards the 2026-12-22 registration: a formula
spelling `z(...)` used to compile to a bare `Z(...)` call that only failed at
eval time (NameError), so a compile-only check would have missed it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research_core.factor_lab.formula_compiler import compile_formula


def _panel() -> pd.DataFrame:
    """Two dates: the first has dispersion, the second is flat."""
    return pd.DataFrame(
        {
            "date": ["2024-01-02"] * 4 + ["2024-01-03"] * 4,
            "code": list("ABCD") * 2,
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0],
        }
    )


@pytest.mark.parametrize("formula", ["ZSCORE(x)", "z(x)"])
def test_zscore_is_centred_and_unit_variance(formula: str) -> None:
    values = compile_formula(formula)(_panel()).to_numpy()
    dispersed, flat = values[:4], values[4:]
    assert np.isclose(dispersed.mean(), 0.0, atol=1e-12)
    assert np.isclose(dispersed.std(ddof=0), 1.0, atol=1e-12)
    assert np.all(np.isnan(flat)), "zero cross-sectional dispersion must yield NaN"


def test_zscore_applies_to_composite_expression() -> None:
    values = compile_formula("ZSCORE(x * 2 + 1)")(_panel()).to_numpy()
    expected = np.array([-1.3416407864998738, -0.4472135954999579,
                         0.4472135954999579, 1.3416407864998738])
    assert np.allclose(values[:4], expected)
    assert np.all(np.isnan(values[4:]))

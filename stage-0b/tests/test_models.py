"""Tests for the Stage 0B models: recovery, the daily-stepped recursion.

The GJR recovery test simulates returns from a GJR-GARCH with known
parameters and checks the fit finds them again. The stale-forecast
test is the regression test for the Stage 0A fault: forecasts inside
one refit window must move day to day as new returns arrive, never
sit flat. The recursion test checks the hand-stepped variance
recursion against the arch analytic one-step forecast for the same
fit, which is the ground truth for the step itself.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from models import (
    MODELS,
    fit_model,
    next_log_variance_egarch,
    next_variance_gjr,
    rolling_forecasts,
)


def _simulate_gjr(n: int, omega: float, alpha: float, gamma: float,
                  beta: float, seed: int = 7) -> pd.Series:
    """Simulate daily returns from a GJR-GARCH with known parameters.

    The variance recursion is the model own: omega plus alpha times
    the squared shock, plus gamma times the squared shock when the
    shock was negative, plus beta times the last variance. Shocks are
    standard normal, so the series is a clean test of the fit.
    """
    rng = np.random.default_rng(seed)
    var = np.empty(n)
    eps = np.empty(n)
    var[0] = omega / (1.0 - alpha - beta - gamma / 2.0)
    eps[0] = rng.standard_normal() * math.sqrt(var[0])
    for t in range(1, n):
        coef = alpha + gamma if eps[t - 1] < 0.0 else alpha
        var[t] = omega + coef * eps[t - 1] ** 2 + beta * var[t - 1]
        eps[t] = rng.standard_normal() * math.sqrt(var[t])
    return pd.Series(eps)


def test_gjr_fit_recovers_known_parameters():
    returns = _simulate_gjr(3000, omega=0.1, alpha=0.05, gamma=0.10,
                            beta=0.85)
    fitted = fit_model(returns, "GARCH", 1, "normal")
    params = fitted.params
    assert params["alpha[1]"] == pytest.approx(0.05, abs=0.04)
    assert params["gamma[1]"] == pytest.approx(0.10, abs=0.06)
    assert params["beta[1]"] == pytest.approx(0.85, abs=0.06)
    assert params["omega"] == pytest.approx(0.1, abs=0.08)


def test_egarch_fit_recovers_known_parameters():
    # Simulate EGARCH by stepping its log variance recursion with
    # known parameters, then check the fit finds them again.
    rng = np.random.default_rng(11)
    n = 3000
    omega, alpha, gamma, beta = 0.02, 0.12, -0.08, 0.95
    log_var = np.empty(n)
    eps = np.empty(n)
    log_var[0] = omega / (1.0 - beta)
    eps[0] = rng.standard_normal() * math.sqrt(math.exp(log_var[0]))
    for t in range(1, n):
        z = eps[t - 1] / math.sqrt(math.exp(log_var[t - 1]))
        log_var[t] = next_log_variance_egarch(
            omega, alpha, gamma, beta, log_var[t - 1], z
        )
        eps[t] = rng.standard_normal() * math.sqrt(math.exp(log_var[t]))
    fitted = fit_model(pd.Series(eps), "EGARCH", 1, "normal")
    params = fitted.params
    assert params["alpha[1]"] == pytest.approx(0.12, abs=0.05)
    assert params["gamma[1]"] == pytest.approx(-0.08, abs=0.06)
    assert params["beta[1]"] == pytest.approx(0.95, abs=0.04)


def test_rolling_forecasts_vary_inside_a_refit_window():
    # The Stage 0A stale-forecast fault: a fitted object returning
    # one flat forecast for a whole refit window. With the recursion
    # stepped daily through the observed returns, the variance must
    # move inside each 20-day window between refits.
    returns = _simulate_gjr(300, omega=0.1, alpha=0.05, gamma=0.10,
                            beta=0.85)
    for vol, dist in [("GARCH", "t"), ("EGARCH", "t")]:
        forecasts = rolling_forecasts(returns, 240, vol, 1, dist,
                                      refit_every=20)
        assert len(forecasts) == 60
        first_window = forecasts["variance"].iloc[:20]
        second_window = forecasts["variance"].iloc[20:40]
        assert first_window.nunique() > 1
        assert second_window.nunique() > 1
        assert first_window.std() > 0.0
        assert np.isfinite(forecasts["variance"]).all()
        assert np.isfinite(forecasts["var95"]).all()
        assert np.isfinite(forecasts["var99"]).all()
        assert (forecasts["var99"] < forecasts["var95"]).all()


def test_rolling_first_forecast_matches_arch_one_step():
    # The first forecast out of a refit must equal the arch analytic
    # one-step forecast from the same fit. That is the ground truth
    # for the hand-stepped recursion, and it pins both the GJR and
    # the EGARCH step.
    returns = _simulate_gjr(300, omega=0.1, alpha=0.05, gamma=0.10,
                            beta=0.85)
    for vol, dist in [("GARCH", "normal"), ("EGARCH", "skewt")]:
        forecasts = rolling_forecasts(returns, 240, vol, 1, dist,
                                      refit_every=20)
        fitted = arch_model(returns.iloc[:240], mean="Constant",
                            vol=vol, p=1, o=1, q=1,
                            dist=dist).fit(disp="off")
        arch_value = float(
            fitted.forecast(horizon=1, method="analytic")
            .variance.iloc[-1].values[0]
        )
        assert forecasts["variance"].iloc[0] == pytest.approx(
            arch_value, rel=1e-6
        )


def test_models_list_has_eight_combinations():
    labels = [label for label, _, _, _ in MODELS]
    assert len(labels) == 8
    assert "GARCH(1,1)-t" in labels
    assert "GJR-GARCH(1,1)-skewt" in labels
    assert "EGARCH(1,1)-normal" in labels

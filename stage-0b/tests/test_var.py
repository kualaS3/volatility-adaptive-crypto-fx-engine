"""Tests for the VaR backtests: calibration, coverage, independence.

The calibration test checks that a 95 percent VaR from a known
normal distribution is violated about 5 percent of the time over a
long sample. The quantile test checks the arch Student-t and skew-t
quantiles against the scipy rescaled t and against a cdf round trip.
The Kupiec test is checked on a calibrated series, where it must not
reject, and on a badly miscalibrated series, where it must. The
Christoffersen independence test is checked on independent
violations, where it must not reject, and on clustered violations at
the right rate, where it must. The edge cases of no violations and
violations every day must return finite numbers, not crash.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from arch.univariate.distribution import SkewStudent, StudentsT
from scipy.stats import norm, t as t_dist

from var import backtest, christoffersen, kupiec, violations


def test_var95_exceedance_rate_on_known_normal():
    rng = np.random.default_rng(3)
    n = 20000
    sigma = 2.0
    returns = pd.Series(rng.standard_normal(n) * sigma)
    var95 = pd.Series(np.full(n, sigma * norm.ppf(0.05)))
    rate = violations(returns, var95).mean()
    assert 0.04 < rate < 0.06
    result = backtest(returns, var95, 0.05)
    assert result["count"] == int(violations(returns, var95).sum())
    assert result["kupiec_p"] > 0.05
    assert result["christoffersen_p"] > 0.05


def test_var99_exceedance_rate_on_known_normal():
    rng = np.random.default_rng(5)
    n = 20000
    sigma = 2.0
    returns = pd.Series(rng.standard_normal(n) * sigma)
    var99 = pd.Series(np.full(n, sigma * norm.ppf(0.01)))
    rate = violations(returns, var99).mean()
    assert 0.005 < rate < 0.015


def test_student_t_quantile_matches_scipy():
    # Arch standardises the Student-t to unit variance, so its
    # quantile is the ordinary t quantile rescaled by
    # sqrt((nu - 2) / nu).
    for nu in (3.0, 5.0, 10.0):
        got = float(StudentsT().ppf(0.05, [nu]))
        expected = t_dist.ppf(0.05, nu) * math.sqrt((nu - 2.0) / nu)
        assert got == pytest.approx(expected, rel=1e-10)
        got99 = float(StudentsT().ppf(0.01, [nu]))
        expected99 = t_dist.ppf(0.01, nu) * math.sqrt((nu - 2.0) / nu)
        assert got99 == pytest.approx(expected99, rel=1e-10)


def test_skew_t_quantile_round_trips_through_cdf():
    for params in ([5.0, 0.0], [5.0, 0.3], [8.0, -0.5]):
        dist = SkewStudent()
        q05 = float(dist.ppf(0.05, params))
        assert abs(float(dist.cdf(q05, params)) - 0.05) < 1e-6
        q01 = float(dist.ppf(0.01, params))
        assert abs(float(dist.cdf(q01, params)) - 0.01) < 1e-6


def test_kupiec_accepts_calibrated_and_rejects_bad():
    calibrated = pd.Series([True] * 200 + [False] * 3800)
    result = kupiec(calibrated, 0.05)
    assert result["count"] == 200
    assert result["expected"] == pytest.approx(200.0)
    assert result["p_value"] > 0.10
    bad = pd.Series([True] * 400 + [False] * 3600)
    result = kupiec(bad, 0.05)
    assert result["p_value"] < 0.001


def test_kupiec_edge_cases_are_finite():
    none = pd.Series([False] * 212)
    result = kupiec(none, 0.05)
    assert result["count"] == 0
    assert math.isfinite(result["lr"])
    assert 0.0 <= result["p_value"] <= 1.0
    every = pd.Series([True] * 212)
    result = kupiec(every, 0.05)
    assert result["count"] == 212
    assert math.isfinite(result["lr"])
    assert 0.0 <= result["p_value"] <= 1.0


def test_christoffersen_accepts_independent_and_rejects_clustered():
    rng = np.random.default_rng(9)
    independent = pd.Series(rng.random(4000) < 0.05)
    result = christoffersen(independent, 0.05)
    assert result["p_ind"] > 0.01
    assert result["p_cc"] > 0.01
    clustered = np.zeros(4000, dtype=bool)
    for start in range(0, 4000, 200):
        clustered[start:start + 10] = True
    result = christoffersen(pd.Series(clustered), 0.05)
    assert result["p_ind"] < 0.001
    assert result["p_cc"] < 0.001


def test_backtest_counts_match_violations():
    rng = np.random.default_rng(13)
    n = 212
    returns = pd.Series(rng.standard_normal(n) * 3.0)
    var95 = pd.Series(np.full(n, 3.0 * norm.ppf(0.05)))
    result = backtest(returns, var95, 0.05)
    assert result["count"] == int(violations(returns, var95).sum())
    assert result["expected"] == pytest.approx(n * 0.05)
    assert 0.0 <= result["kupiec_p"] <= 1.0
    assert 0.0 <= result["christoffersen_p"] <= 1.0

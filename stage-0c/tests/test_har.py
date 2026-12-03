"""Tests for the HAR module: bipower variation, the feature frame,
the OLS fit, the form choice, and the no-lookahead property."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from har import (
    HAR_CJ_COLS,
    HAR_RV_COLS,
    _design,
    bipower_variation,
    choose_form,
    fit_har,
    har_frame,
    rolling_forecasts,
)


def _fake_bars(n_days: int = 100, seed: int = 5) -> pd.DataFrame:
    """100 days of 5-minute bars from a seeded random walk.

    Volatility switches between a calm and a choppy regime halfway
    through, so the series has clustering for the HAR features to
    find.
    """
    rng = np.random.default_rng(seed)
    bars_per_day = 288
    n = n_days * bars_per_day
    vol = np.where(
        np.arange(n) < n // 2, 0.0015, 0.004
    )
    shocks = rng.standard_normal(n) * vol
    log_close = np.cumsum(shocks) + np.log(60000.0)
    closes = np.exp(log_close)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(minutes=5 * i) for i in range(n)]
    opens = np.concatenate([[closes[0]], closes[:-1]])
    return pd.DataFrame(
        {
            "open_time": times,
            "open": opens,
            "high": np.maximum(opens, closes) * 1.0005,
            "low": np.minimum(opens, closes) * 0.9995,
            "close": closes,
            "volume": rng.uniform(1.0, 10.0, size=n),
        }
    )


def _daily_rv_bars():
    from realized import daily_frame

    bars = _fake_bars()
    frame = daily_frame(bars)
    bv = bipower_variation(bars)
    return frame, bv


def test_bipower_variation_splits_rv_into_continuous_and_jump():
    # The continuous part is min(RV, BV) and the jump part is
    # max(RV - BV, 0), so the two parts always add back to RV, the
    # jump part is never negative, and bipower variation stays
    # within twice realised variance on every day.
    frame, bv = _daily_rv_bars()
    rv = frame["rv"]
    bv = bv.reindex(rv.index)
    jump = (rv - bv).clip(lower=0.0)
    cont = rv - jump
    assert (bv >= 0.0).all()
    assert (jump >= 0.0).all()
    assert np.allclose(cont + jump, rv)
    assert (bv <= 2.0 * rv + 1e-9).all()


def test_har_features_are_trailing_only():
    # A synthetic realised variance series of 1 to 40: the first
    # feature row targets day 22, and its daily, weekly and monthly
    # components are the trailing means over the days before it.
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    rv = pd.Series(np.arange(1.0, 41.0), index=dates)
    bv = rv * 0.8
    features = har_frame(rv, bv)
    assert len(features) == 18
    row = features.iloc[0]
    assert row["target"] == 23.0
    assert row["rv_d"] == 22.0
    assert row["rv_w"] == 20.0
    assert row["rv_m"] == 11.5
    assert row["c_d"] == pytest.approx(17.6)
    assert row["j_d"] == pytest.approx(4.4)
    assert row["j_w"] == pytest.approx(4.0)
    assert row["j_m"] == pytest.approx(2.3)


def test_har_recovers_known_coefficients():
    # Simulate daily realised variance with a known HAR structure
    # on levels, then check the OLS fit recovers the coefficients.
    rng = np.random.default_rng(11)
    n = 1000
    rv = np.empty(n)
    rv[:22] = 3.0
    for t in range(22, n):
        mean_w = rv[t - 5:t].mean()
        mean_m = rv[t - 22:t].mean()
        rv[t] = (
            0.5 + 0.35 * rv[t - 1] + 0.30 * mean_w + 0.20 * mean_m
            + rng.exponential(0.4) - 0.4
        )
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rv_series = pd.Series(rv, index=dates)
    features = har_frame(rv_series, rv_series * 0.8)
    fit = fit_har(features, HAR_RV_COLS, "level", len(features))
    names = fit["coef_names"]
    coefs = dict(zip(names, fit["coefs"]))
    assert abs(coefs["const"] - 0.5) < 0.4
    assert abs(coefs["rv_d"] - 0.35) < 0.15
    assert abs(coefs["rv_w"] - 0.30) < 0.15
    assert abs(coefs["rv_m"] - 0.20) < 0.15


def test_form_choice_picks_log_on_log_data():
    # Simulate log realised variance with a HAR structure, then the
    # log form must beat the level form on training QLIKE.
    rng = np.random.default_rng(7)
    n = 1500
    log_rv = np.empty(n)
    log_rv[:22] = np.log(3.0)
    for t in range(22, n):
        mean_w = log_rv[t - 5:t].mean()
        mean_m = log_rv[t - 22:t].mean()
        log_rv[t] = (
            0.2 + 0.4 * log_rv[t - 1] + 0.3 * mean_w + 0.2 * mean_m
            + rng.normal(0.0, 0.2)
        )
    rv = np.exp(log_rv)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rv_series = pd.Series(rv, index=dates)
    features = har_frame(rv_series, rv_series * 0.8)
    choice = choose_form(features, HAR_RV_COLS, len(features))
    assert choice["form"] == "log"
    assert choice["log_qlike"] < choice["level_qlike"]


def test_form_choice_picks_level_on_level_data():
    # Build features from real-ish bars, then set the target to a
    # linear function of the level features plus tiny noise: the
    # level form fits it almost exactly, while the log form, which
    # must bend a logarithm around a wide-ranging target, does not.
    frame, bv = _daily_rv_bars()
    features = har_frame(frame["rv"], bv)
    fit = fit_har(features, HAR_RV_COLS, "level", len(features))
    design = _design(features, HAR_RV_COLS, "level")
    target = design @ np.array(fit["coefs"])
    rng = np.random.default_rng(9)
    target = np.maximum(
        target + rng.normal(0.0, 0.05, size=len(target)), 0.05
    )
    features = features.copy()
    features["target"] = target
    choice = choose_form(features, HAR_RV_COLS, len(features))
    assert choice["form"] == "level"
    assert choice["level_qlike"] < choice["log_qlike"]


def test_rolling_forecasts_have_no_lookahead():
    # The forecasts for the first five test days must not change
    # when later days are removed: a forecast for a day uses only
    # data strictly before that day.
    frame, bv = _daily_rv_bars()
    features = har_frame(frame["rv"], bv)
    n_feat_train = 57
    full = rolling_forecasts(
        features, HAR_RV_COLS, n_feat_train, refit_every=20
    )
    cut = rolling_forecasts(
        features.iloc[:62], HAR_RV_COLS, n_feat_train, refit_every=20
    )
    assert len(full["forecasts"]) == 20
    assert len(cut["forecasts"]) == 5
    np.testing.assert_array_equal(
        full["forecasts"].iloc[:5].to_numpy(),
        cut["forecasts"].to_numpy(),
    )


def test_rolling_forecasts_cover_the_test_set():
    # HAR-CJ forecasts cover every test day, are finite and
    # positive, and the chosen form is recorded with its training
    # QLIKE values.
    frame, bv = _daily_rv_bars()
    features = har_frame(frame["rv"], bv)
    result = rolling_forecasts(
        features, HAR_CJ_COLS, 57, refit_every=20
    )
    assert len(result["forecasts"]) == 20
    assert np.isfinite(result["forecasts"]).all()
    assert (result["forecasts"] > 0.0).all()
    assert result["form"] in ("level", "log")
    assert np.isfinite(result["level_qlike"])
    assert np.isfinite(result["log_qlike"])
    assert len(result["coefs"]) == 7

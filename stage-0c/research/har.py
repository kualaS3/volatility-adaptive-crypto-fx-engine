"""HAR-RV and HAR-CJ models on daily realised variance.

A HAR model forecasts tomorrow realised variance from three
averages of the past: yesterday, the past week and the past month.
It is a plain linear regression, so it is fast and transparent, and
it uses the intraday structure directly instead of inferring
variance from daily returns the way GARCH does. HAR-CJ splits the
variance first: the continuous part comes from bipower variation,
which is built from neighbouring 5-minute returns and is deaf to
jumps, and the jump part is whatever realised variance has left
over. Each part gets its own daily, weekly and monthly terms.

Both models are fitted by OLS, on realised variance itself or on
log realised variance, whichever scores better on the training set
by QLIKE. The log form forecasts are turned back into variance with
the lognormal correction, exp of the fitted log value plus half the
residual variance. A forecast for a day uses only realised variance
strictly before that day: the weekly and monthly terms are trailing
means over past days.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from evaluate import qlike
from realized import five_minute_returns

WEEKLY_WINDOW = 5
MONTHLY_WINDOW = 22
LOG_FLOOR = 1e-12
FORECAST_FLOOR = 1e-6

# The regressor columns for each model. HAR-RV uses the daily,
# weekly and monthly components of realised variance. HAR-CJ uses
# the same three components of the continuous part and of the jump
# part.
HAR_RV_COLS = ["rv_d", "rv_w", "rv_m"]
HAR_CJ_COLS = ["c_d", "c_w", "c_m", "j_d", "j_w", "j_m"]
# In the log form, the variance components are logged and the jump
# components use log1p, since the jump part is zero on many days.
LOG1P_COLS = {"j_d", "j_w", "j_m"}


def bipower_variation(bars: pd.DataFrame) -> pd.Series:
    """Daily bipower variation from the 5-minute bars.

    For each day, pi over 2 times the sum of |r_i| * |r_{i-1}| over
    the day 5-minute returns, where r_{i-1} is the previous return
    in the continuous series, so the first return of a day pairs
    with the last return of the previous day. Bipower variation
    estimates the continuous part of realised variance: a single
    jump moves one product term only, while it dominates the sum of
    squares, so the jump washes out of the bipower sum.
    """
    returns = five_minute_returns(bars)
    product = (
        returns.abs() * returns.abs().shift(1) * (math.pi / 2.0)
    )
    bv = product.groupby(product.index.date).sum()
    bv.index.name = "date"
    return bv


def har_frame(rv: pd.Series, bv: pd.Series) -> pd.DataFrame:
    """Daily realised variance with its HAR features and CJ split.

    One row per target day t, starting once 22 days of history
    exist. Columns: target (RV on day t), rv_d, rv_w, rv_m (the
    daily, weekly and monthly components of RV), c_d, c_w, c_m (the
    same for the continuous part) and j_d, j_w, j_m (the same for
    the jump part). The continuous part is min(RV, BV) and the jump
    part is max(RV - BV, 0), so the two parts always add back to
    RV. Every feature for day t uses days strictly before t.
    """
    rv = rv.sort_index()
    bv = bv.reindex(rv.index)
    jump = (rv - bv).clip(lower=0.0)
    cont = rv - jump

    def trailing(series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window).mean().shift(1)

    frame = pd.DataFrame(
        {
            "target": rv,
            "rv_d": rv.shift(1),
            "rv_w": trailing(rv, WEEKLY_WINDOW),
            "rv_m": trailing(rv, MONTHLY_WINDOW),
            "c_d": cont.shift(1),
            "c_w": trailing(cont, WEEKLY_WINDOW),
            "c_m": trailing(cont, MONTHLY_WINDOW),
            "j_d": jump.shift(1),
            "j_w": trailing(jump, WEEKLY_WINDOW),
            "j_m": trailing(jump, MONTHLY_WINDOW),
        }
    )
    frame.index.name = "date"
    return frame.dropna()


def _design(values: pd.DataFrame, cols: list, form: str) -> np.ndarray:
    """The OLS design matrix for one form, with a constant first.

    The level form uses the raw components. The log form logs the
    variance components and uses log1p on the jump components,
    since the jump part is zero on many days.
    """
    raw = values[cols].to_numpy(dtype=float)
    if form == "log":
        transformed = np.empty_like(raw)
        for k, col in enumerate(cols):
            if col in LOG1P_COLS:
                transformed[:, k] = np.log1p(np.maximum(raw[:, k], 0.0))
            else:
                transformed[:, k] = np.log(
                    np.maximum(raw[:, k], LOG_FLOOR)
                )
        raw = transformed
    return np.column_stack([np.ones(len(raw)), raw])


def fit_har(frame: pd.DataFrame, cols: list, form: str,
            end: int) -> dict:
    """Fit one HAR regression on the rows before position end.

    Returns the coefficients with their names, the form, and the
    residual variance of the fitted regression, which the log form
    needs to turn a log forecast back into a variance.
    """
    sub = frame.iloc[:end]
    design = _design(sub, cols, form)
    if form == "log":
        target = np.log(
            np.maximum(sub["target"].to_numpy(dtype=float), LOG_FLOOR)
        )
    else:
        target = sub["target"].to_numpy(dtype=float)
    coefs, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coefs
    return {
        "form": form,
        "cols": list(cols),
        "coef_names": ["const"] + list(cols),
        "coefs": [float(c) for c in coefs],
        "resid_var": float(np.mean(resid ** 2)),
    }


def predict_har(fit: dict, row: pd.Series) -> float:
    """One-step variance forecast from one feature row.

    The log form exponentiates the fitted log value plus half the
    residual variance, the lognormal correction for the mean of a
    lognormal variable. The level form uses the fitted value
    directly. Both are floored at a small positive number so QLIKE
    stays finite.
    """
    design = _design(row.to_frame().T, fit["cols"], fit["form"])
    value = float(design[0] @ np.array(fit["coefs"]))
    if fit["form"] == "log":
        value = math.exp(value + 0.5 * fit["resid_var"])
    return max(value, FORECAST_FLOOR)


def train_qlike(frame: pd.DataFrame, cols: list, form: str,
                end: int) -> float:
    """In-sample QLIKE of one form fitted on the rows before end.

    The fitted coefficients forecast each training row from its own
    features, and the forecasts are scored against realised variance
    with QLIKE, so both forms are compared on the same target in
    variance units.
    """
    fit = fit_har(frame, cols, form, end)
    sub = frame.iloc[:end]
    preds = np.array(
        [predict_har(fit, row) for _, row in sub.iterrows()]
    )
    return qlike(sub["target"], preds)


def choose_form(frame: pd.DataFrame, cols: list, end: int) -> dict:
    """Pick the OLS form by training-set QLIKE.

    Fits both forms on the rows before end and scores their
    in-sample one-step forecasts against realised variance with
    QLIKE. Returns the better form and the two QLIKE values.
    """
    level = train_qlike(frame, cols, "level", end)
    log = train_qlike(frame, cols, "log", end)
    form = "level" if level <= log else "log"
    return {"form": form, "level_qlike": level, "log_qlike": log}


def rolling_forecasts(features: pd.DataFrame, cols: list,
                      n_feat_train: int,
                      refit_every: int = 20) -> dict:
    """One-step variance forecasts over the test set, refit as it goes.

    The frame rows are target days in order and the first
    n_feat_train rows are the training set. The form is chosen once
    on the training set. The coefficients refit on an expanding
    window every refit_every test days, always on rows strictly
    before the day being forecast. Between refits the coefficients
    stay fixed but the forecast still moves every day, since the
    features for each day are built from the observed variance up
    to that day. Returns the forecast Series indexed by the test
    dates, the chosen form, the two training QLIKE values, and the
    coefficients from the full training fit.
    """
    choice = choose_form(features, cols, n_feat_train)
    form = choice["form"]
    train_fit = fit_har(features, cols, form, n_feat_train)
    test_rows = features.iloc[n_feat_train:]
    forecasts = []
    fit = train_fit
    for i in range(len(test_rows)):
        if i % refit_every == 0 and i > 0:
            fit = fit_har(features, cols, form, n_feat_train + i)
        forecasts.append(predict_har(fit, test_rows.iloc[i]))
    return {
        "forecasts": pd.Series(forecasts, index=test_rows.index),
        "form": form,
        "level_qlike": choice["level_qlike"],
        "log_qlike": choice["log_qlike"],
        "coef_names": train_fit["coef_names"],
        "coefs": train_fit["coefs"],
        "resid_var": train_fit["resid_var"],
    }

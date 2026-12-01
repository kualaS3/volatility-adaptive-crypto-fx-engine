"""Asymmetric and fat-tailed GARCH models, and their rolling forecasts.

GJR-GARCH(1,1) adds an asymmetric term to the variance recursion: a
negative shock yesterday raises the variance today more than a
positive shock of the same size, which is the leverage effect. The
plain GARCH(1,1) with Student-t or skew-t errors keeps the symmetric
recursion and only changes the shape of the errors, so it isolates
the fat-tail effect from the asymmetry effect. EGARCH(1,1) models
log variance instead of variance, so it never needs positivity
constraints, and the asymmetry enters through the sign of the
standardised shock itself.

Each model is fitted with the arch package on percent daily log
returns with a constant mean. The forecast for a day uses only
returns before that day. Between refits the forecast still moves
every day: it steps the same recursion the model itself uses, fed
with each new observed return. A fitted object is never asked for a
fresh forecast without new data, so the stale-forecast fault from
Stage 0A, one flat value for a whole refit window, cannot recur.
The recursion steps were checked against the arch analytic forecast
for every model and error distribution, and they agree to machine
precision.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from arch import arch_model

# The eight model and error combinations fitted per asset. Each
# tuple is a label, the arch volatility name, the asymmetry order
# (1 for GJR-GARCH and EGARCH, 0 for plain GARCH) and the error
# distribution.
MODELS = [
    ("GARCH(1,1)-t", "GARCH", 0, "t"),
    ("GARCH(1,1)-skewt", "GARCH", 0, "skewt"),
    ("GJR-GARCH(1,1)-normal", "GARCH", 1, "normal"),
    ("GJR-GARCH(1,1)-t", "GARCH", 1, "t"),
    ("GJR-GARCH(1,1)-skewt", "GARCH", 1, "skewt"),
    ("EGARCH(1,1)-normal", "EGARCH", 1, "normal"),
    ("EGARCH(1,1)-t", "EGARCH", 1, "t"),
    ("EGARCH(1,1)-skewt", "EGARCH", 1, "skewt"),
]

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def fit_model(returns: pd.Series, vol: str, order: int, dist: str):
    """Fit one model on the given returns with the arch package.

    Returns the fitted result object. The caller reads parameters,
    conditional volatility and the distribution off it.
    """
    model = arch_model(returns, mean="Constant", vol=vol, p=1, o=order,
                       q=1, dist=dist)
    return model.fit(disp="off")


def shape_params(fitted, dist: str) -> list | None:
    """The fitted shape parameters for the error distribution.

    Student-t takes the degrees of freedom nu. Skew-t takes eta and
    lambda. Normal takes none. The names come from the fitted
    parameters: arch calls the skew-t degrees of freedom eta, not nu.
    """
    params = fitted.params
    if dist == "t":
        return [float(params["nu"])]
    if dist == "skewt":
        return [float(params["eta"]), float(params["lambda"])]
    return None


def quantile(fitted, dist: str, level: float) -> float:
    """The level quantile of the fitted standardised error distribution.

    The distribution is standardised to unit variance by arch, so the
    quantile is already on the scale of a standardised shock. Normal
    uses the normal quantile. Student-t rescales by
    sqrt((nu - 2) / nu) inside arch. Skew-t uses the arch quantile
    with the fitted eta and lambda.
    """
    distribution = fitted.model.distribution
    return float(distribution.ppf(level, shape_params(fitted, dist)))


def next_variance_gjr(omega: float, alpha: float, gamma: float,
                      beta: float, last_variance: float,
                      last_resid: float) -> float:
    """One step of the GJR-GARCH variance recursion.

    The variance for tomorrow is omega plus alpha times the squared
    residual of today, plus gamma times the squared residual when
    today residual was negative, plus beta times the variance of
    today. The gamma term is the asymmetry: only downside shocks get
    the extra kick.
    """
    coef = alpha + gamma if last_resid < 0.0 else alpha
    return omega + coef * last_resid ** 2 + beta * last_variance


def next_log_variance_egarch(omega: float, alpha: float, gamma: float,
                             beta: float, last_log_variance: float,
                             last_std_resid: float) -> float:
    """One step of the EGARCH log variance recursion.

    The log variance for tomorrow is omega plus alpha times the
    absolute standardised shock of today centred on its expected
    value, plus gamma times the signed standardised shock, plus beta
    times the log variance of today. Arch centres the absolute shock
    on sqrt(2 / pi) for every error distribution, normal, Student-t
    and skew-t alike, so this step matches the arch recursion for all
    three.
    """
    return (
        omega
        + alpha * (abs(last_std_resid) - SQRT_2_OVER_PI)
        + gamma * last_std_resid
        + beta * last_log_variance
    )


def rolling_forecasts(returns: pd.Series, n_train: int, vol: str,
                      order: int, dist: str,
                      refit_every: int = 20) -> pd.DataFrame:
    """One-step variance and VaR forecasts over the test set.

    The model is refit on an expanding window every `refit_every`
    test days, always on returns strictly before the day being
    forecast, so there is no lookahead. Between refits the variance
    steps forward through the observed returns with the model own
    recursion, and the VaR moves with it, since VaR is the fitted
    mean plus the forecast standard deviation times the quantile of
    the fitted error distribution. Returns a DataFrame indexed by
    the test dates with columns variance, var95, var99 and mu, all
    in percent, with variance in percent squared.
    """
    test = returns.iloc[n_train:]
    rows = []
    fitted = None
    for i in range(len(test)):
        if i % refit_every == 0:
            fitted = fit_model(returns.iloc[: n_train + i], vol, order,
                               dist)
            params = fitted.params
            mu = float(params["mu"])
            omega = float(params["omega"])
            alpha = float(params["alpha[1]"])
            gamma = float(params["gamma[1]"]) if order == 1 else 0.0
            beta = float(params["beta[1]"])
            q95 = quantile(fitted, dist, 0.05)
            q99 = quantile(fitted, dist, 0.01)
            last_variance = float(
                fitted.conditional_volatility.iloc[-1] ** 2
            )
            last_resid = float(returns.iloc[n_train + i - 1] - mu)
        else:
            last_resid = float(test.iloc[i - 1] - mu)
        if vol == "EGARCH":
            last_std = last_resid / math.sqrt(last_variance)
            log_var = next_log_variance_egarch(
                omega, alpha, gamma, beta, math.log(last_variance),
                last_std,
            )
            last_variance = math.exp(log_var)
        else:
            last_variance = next_variance_gjr(
                omega, alpha, gamma, beta, last_variance, last_resid
            )
        sigma = math.sqrt(last_variance)
        rows.append({
            "variance": last_variance,
            "var95": mu + sigma * q95,
            "var99": mu + sigma * q99,
            "mu": mu,
        })
    return pd.DataFrame(rows, index=test.index)


def summarize_model_fit(fitted, vol: str, order: int,
                        annual_days: int = 365) -> dict:
    """Pull the parameters out of a fit and derive the readable numbers.

    Persistence is the rate at which a variance shock dies out. For
    GARCH it is alpha plus beta. For GJR-GARCH it is alpha plus beta
    plus half of gamma, since a shock is negative about half the
    time. For EGARCH it is beta on the log variance. The half-life
    follows from ln(0.5) / ln(persistence). The unconditional daily
    vol is sqrt(omega / (1 - persistence)) for GARCH and GJR-GARCH.
    EGARCH has no closed form unconditional variance, so it reports
    not a number there. AIC and BIC come from the fit and compare
    models on the training data, penalising extra parameters.
    """
    params = fitted.params
    mu = float(params["mu"])
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    gamma = float(params["gamma[1]"]) if order == 1 else float("nan")
    beta = float(params["beta[1]"])
    nu = float(params["nu"]) if "nu" in params.index else float("nan")
    eta = float(params["eta"]) if "eta" in params.index else float("nan")
    lam = (
        float(params["lambda"])
        if "lambda" in params.index
        else float("nan")
    )
    if vol == "EGARCH":
        persistence = beta
    elif order == 1:
        persistence = alpha + beta + gamma / 2.0
    else:
        persistence = alpha + beta
    if persistence >= 1.0:
        half_life = float("inf")
    else:
        half_life = float(np.log(0.5) / np.log(persistence))
    if vol == "EGARCH" or persistence >= 1.0:
        unconditional = float("nan")
    else:
        unconditional = float(np.sqrt(omega / (1.0 - persistence)))
    return {
        "mu": mu,
        "omega": omega,
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "nu": nu,
        "eta": eta,
        "lambda": lam,
        "persistence": persistence,
        "half_life_days": half_life,
        "unconditional_daily_vol_pct": unconditional,
        "annualized_vol_pct": unconditional * float(np.sqrt(annual_days)),
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
    }

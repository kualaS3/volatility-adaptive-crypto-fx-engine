"""One-day Value at Risk and its backtests.

VaR at level alpha is the return a long position expects to lose
only alpha of the time: the fitted mean plus the forecast standard
deviation times the alpha quantile of the forecast error
distribution. A violation is a realised return below the VaR. Over
212 test days, 95 percent VaR should be violated about 10.6 times
and 99 percent VaR about 2.1 times.

Kupiec tests whether the violation count matches the expected rate.
It compares the likelihood of the observed violations under the
expected rate with the likelihood under the observed rate, and the
statistic is chi-squared with one degree of freedom. Christoffersen
adds a test of independence: violations that arrive in clusters mean
the model misses volatility dynamics even when the count is right.
It counts the transitions between violation and non-violation days,
tests whether a violation today is more likely after a violation
yesterday, and adds that statistic to the Kupiec one for a
chi-squared test with two degrees of freedom.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import chi2


def violations(returns, var_series) -> pd.Series:
    """A boolean Series, True where the realised return fell below VaR.

    Returns and VaR are aligned on their shared index, so a violation
    is only counted on a day where both exist.
    """
    aligned = pd.DataFrame({"ret": returns, "var": var_series}).dropna()
    return aligned["ret"] < aligned["var"]


def kupiec(violations_series, alpha: float) -> dict:
    """Kupiec unconditional coverage test.

    Returns the violation count, the expected count, the observed
    rate, the likelihood ratio statistic and its p-value from a
    chi-squared distribution with one degree of freedom. A small
    p-value means the violation rate is not the expected rate. The
    edge cases of zero violations or violations every day are
    handled directly, since the general formula divides by zero
    there.
    """
    values = np.asarray(violations_series, dtype=bool)
    n = len(values)
    x = int(values.sum())
    expected = n * alpha
    rate = x / n if n > 0 else float("nan")
    if x == 0:
        log_likelihood_ratio = -2.0 * n * math.log(1.0 - alpha)
    elif x == n:
        log_likelihood_ratio = -2.0 * n * math.log(alpha)
    else:
        p_hat = x / n
        log_null = (n - x) * math.log(1.0 - alpha) + x * math.log(alpha)
        log_alt = (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)
        log_likelihood_ratio = -2.0 * (log_null - log_alt)
    return {
        "count": x,
        "expected": expected,
        "rate": rate,
        "lr": float(log_likelihood_ratio),
        "p_value": float(chi2.sf(log_likelihood_ratio, 1)),
    }


def christoffersen(violations_series, alpha: float) -> dict:
    """Christoffersen conditional coverage test.

    Returns the Kupiec statistic and p-value, the independence
    statistic and p-value, and the joint statistic and p-value from
    a chi-squared distribution with two degrees of freedom. The
    independence part counts the four transitions between violation
    and non-violation days and tests whether the violation
    probability depends on yesterday state. A transition count of
    zero contributes nothing to the likelihood, which is the same as
    treating an empty cell as certain.
    """
    values = np.asarray(violations_series, dtype=bool)
    n = len(values)
    n00 = int(np.sum(~values[:-1] & ~values[1:]))
    n01 = int(np.sum(~values[:-1] & values[1:]))
    n10 = int(np.sum(values[:-1] & ~values[1:]))
    n11 = int(np.sum(values[:-1] & values[1:]))
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total if total > 0 else 0.0
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0

    def _term(count, prob):
        if count == 0:
            return 0.0
        return count * math.log(prob)

    log_null = _term(n00 + n10, 1.0 - pi) + _term(n01 + n11, pi)
    log_alt = (
        _term(n00, 1.0 - pi01)
        + _term(n01, pi01)
        + _term(n10, 1.0 - pi11)
        + _term(n11, pi11)
    )
    lr_ind = -2.0 * (log_null - log_alt)
    kup = kupiec(violations_series, alpha)
    lr_cc = kup["lr"] + lr_ind
    return {
        "lr_uc": kup["lr"],
        "p_uc": kup["p_value"],
        "lr_ind": float(lr_ind),
        "p_ind": float(chi2.sf(lr_ind, 1)),
        "lr_cc": float(lr_cc),
        "p_cc": float(chi2.sf(lr_cc, 2)),
    }


def backtest(returns, var_series, alpha: float) -> dict:
    """The full backtest of one VaR series at one level.

    Returns the violation count, the expected count, the observed
    rate, and the Kupiec and Christoffersen statistics and p-values.
    """
    viol = violations(returns, var_series)
    kup = kupiec(viol, alpha)
    chris = christoffersen(viol, alpha)
    return {
        "count": kup["count"],
        "expected": kup["expected"],
        "rate": kup["rate"],
        "kupiec_lr": kup["lr"],
        "kupiec_p": kup["p_value"],
        "christoffersen_lr": chris["lr_cc"],
        "christoffersen_p": chris["p_cc"],
        "independence_lr": chris["lr_ind"],
        "independence_p": chris["p_ind"],
    }

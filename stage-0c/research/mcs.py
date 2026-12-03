"""The Model Confidence Set of Hansen, Lunde and Nason 2011.

Given the per-day losses of several candidate models, the Model
Confidence Set is the set of models that cannot be ruled out as the
best. It is built by a sequential elimination procedure: test equal
predictive ability across the set with the T-max statistic, whose
null distribution comes from a block bootstrap of the loss
differences, and while the test rejects, drop the worst model and
test again. The survivors are the models the data cannot separate
from the best, at the chosen confidence level. A 90 percent set is
larger than a 75 percent set, since a higher confidence level
demands more evidence before a model is dropped.

Each model also gets an MCS p-value: the largest confidence level
at which it is still in the set. An eliminated model gets the
largest p-value seen in the tests up to and including its
elimination step. A model that survives to the end gets 1.0, so the
included set is exactly the models with p-value at least alpha,
where alpha is one minus the confidence level. The bootstrap is
seeded, so the same losses always give the same set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _epa_test(losses: np.ndarray, rng: np.random.Generator,
              block_size: int, reps: int) -> tuple:
    """One equal predictive ability test on a set of loss series.

    losses is a days by models array of per-day losses for the
    models in the set. Each model is scored against the average of
    the others: the relative mean loss is the model own mean loss
    minus the mean loss of the rest. The t statistic divides that
    by the bootstrap standard error of the mean. The T-max
    statistic is the largest t across the set. Its null
    distribution comes from the block bootstrap, centred on the
    observed means so the null of equal ability holds. Returns the
    relative mean losses, the t statistics, the T-max statistic
    and the bootstrap p-value.
    """
    n_days, n_models = losses.shape
    mean_others = (losses.sum(axis=1, keepdims=True) - losses)
    mean_others = mean_others / (n_models - 1)
    rel = losses - mean_others
    dbar = rel.mean(axis=0)
    n_blocks = int(np.ceil(n_days / block_size))
    starts = rng.integers(0, n_days, size=(reps, n_blocks))
    offsets = np.arange(block_size)
    idx = (starts[:, :, None] + offsets) % n_days
    idx = idx.reshape(reps, -1)[:, :n_days]
    rel_star = rel[idx].mean(axis=1)
    var_hat = rel_star.var(axis=0, ddof=1)
    se = np.sqrt(var_hat)
    safe_se = np.where(se > 0, se, 1.0)
    t_stats = dbar / safe_se
    t_stats = np.where((se == 0) & (dbar > 0), np.inf, t_stats)
    t_stats = np.where((se == 0) & (dbar < 0), -np.inf, t_stats)
    t_max = float(np.max(t_stats))
    centred = np.where(se > 0, (rel_star - dbar) / safe_se, 0.0)
    t_max_star = centred.max(axis=1)
    p_value = float(np.mean(t_max_star >= t_max))
    return dbar, t_stats, t_max, p_value


def model_confidence_set(losses: pd.DataFrame, size: float = 0.90,
                         block_size: int = 10, reps: int = 1000,
                         seed: int = 0) -> dict:
    """The Model Confidence Set over the given per-day loss series.

    losses is a DataFrame with one column per model and one row per
    day. size is the confidence level, 0.90 or 0.75. The block
    bootstrap uses blocks of block_size days and reps resamples,
    drawn from a generator seeded with seed, so the result is
    deterministic. Returns a dict with the included model labels,
    the MCS p-value per model, and the elimination order with the
    p-value at each step.
    """
    labels = list(losses.columns)
    values = losses.to_numpy(dtype=float)
    alpha = 1.0 - size
    rng = np.random.default_rng(seed)
    remaining = list(range(len(labels)))
    pvalues = {}
    eliminated = []
    running_max = 0.0
    while len(remaining) > 1:
        _, t_stats, _, p_value = _epa_test(
            values[:, remaining], rng, block_size, reps
        )
        running_max = max(running_max, p_value)
        if p_value >= alpha:
            break
        worst = remaining[int(np.argmax(t_stats))]
        eliminated.append((labels[worst], p_value))
        pvalues[labels[worst]] = running_max
        remaining.remove(worst)
    included = [labels[idx] for idx in remaining]
    for label in included:
        pvalues[label] = 1.0
    return {
        "included": included,
        "pvalues": pvalues,
        "eliminated": eliminated,
    }

"""Tests for the Model Confidence Set: elimination of a clearly
worse model, survival of equal models, the subset relation between
the 75 and 90 percent sets, determinism, and the identical-losses
edge case."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mcs import model_confidence_set


def _loss_frame(n_models: int = 4, n_days: int = 212, seed: int = 3,
                bad_gap: float = 0.0) -> pd.DataFrame:
    """Synthetic per-day QLIKE losses for four models.

    The first three models share the same loss distribution. The
    fourth is worse by bad_gap on average. All losses are seeded,
    so the same call always gives the same frame.
    """
    rng = np.random.default_rng(seed)
    losses = rng.normal(0.25, 0.10, size=(n_days, n_models))
    losses[:, 3] += bad_gap
    return pd.DataFrame(
        losses, columns=["A", "B", "C", "D"]
    )


def test_mcs_eliminates_a_clearly_worse_model():
    # One model loses by 0.5 a day on average against the other
    # three: it must be eliminated, and the other three survive at
    # both 90 and 75 percent confidence.
    losses = _loss_frame(bad_gap=0.5)
    mcs90 = model_confidence_set(losses, size=0.90, reps=200)
    mcs75 = model_confidence_set(losses, size=0.75, reps=200)
    assert "D" not in mcs90["included"]
    assert "D" not in mcs75["included"]
    assert set(mcs90["included"]) == {"A", "B", "C"}
    assert set(mcs75["included"]) == {"A", "B", "C"}
    assert mcs90["pvalues"]["D"] < 0.10
    assert all(
        mcs90["pvalues"][label] >= 0.10 for label in ("A", "B", "C")
    )


def test_mcs_keeps_all_equal_models():
    # Four models with the same loss distribution cannot be
    # separated: all four survive at both confidence levels.
    losses = _loss_frame(bad_gap=0.0)
    mcs90 = model_confidence_set(losses, size=0.90, reps=200)
    mcs75 = model_confidence_set(losses, size=0.75, reps=200)
    assert set(mcs90["included"]) == {"A", "B", "C", "D"}
    assert set(mcs75["included"]) == {"A", "B", "C", "D"}


def test_mcs_75_is_a_subset_of_mcs_90():
    # A higher confidence level keeps more models, so the 75
    # percent set is always inside the 90 percent set.
    losses = _loss_frame(bad_gap=0.5)
    mcs90 = model_confidence_set(losses, size=0.90, reps=200)
    mcs75 = model_confidence_set(losses, size=0.75, reps=200)
    assert set(mcs75["included"]) <= set(mcs90["included"])


def test_mcs_is_deterministic():
    # The same losses and seed give the same set and p-values on a
    # second run: the bootstrap is seeded.
    losses = _loss_frame(bad_gap=0.5)
    first = model_confidence_set(losses, size=0.90, reps=200)
    second = model_confidence_set(losses, size=0.90, reps=200)
    assert first["included"] == second["included"]
    assert first["pvalues"] == second["pvalues"]
    assert first["eliminated"] == second["eliminated"]


def test_mcs_handles_identical_losses():
    # Four models with exactly the same loss series have no
    # differences at all: nothing is eliminated, every p-value is
    # 1.0, and the set is the full set.
    rng = np.random.default_rng(5)
    series = rng.normal(0.25, 0.10, size=212)
    losses = pd.DataFrame(
        np.column_stack([series] * 4), columns=["A", "B", "C", "D"]
    )
    result = model_confidence_set(losses, size=0.90, reps=200)
    assert set(result["included"]) == {"A", "B", "C", "D"}
    assert all(p == 1.0 for p in result["pvalues"].values())
    assert result["eliminated"] == []


def test_mcs_pvalues_match_the_included_sets():
    # The included set is exactly the models with p-value at least
    # alpha, at both confidence levels.
    losses = _loss_frame(bad_gap=0.5)
    mcs90 = model_confidence_set(losses, size=0.90, reps=200)
    mcs75 = model_confidence_set(losses, size=0.75, reps=200)
    assert set(mcs90["included"]) == {
        label for label, p in mcs90["pvalues"].items() if p >= 0.10
    }
    assert set(mcs75["included"]) == {
        label for label, p in mcs75["pvalues"].items() if p >= 0.25
    }
    assert all(0.0 <= p <= 1.0 for p in mcs90["pvalues"].values())
    assert all(0.0 <= p <= 1.0 for p in mcs75["pvalues"].values())

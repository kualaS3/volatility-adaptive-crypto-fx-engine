"""Tests for the selection rule: prefer the simplest model that is
not significantly worse than the best, fall back to the best when
every simpler model is significantly worse, and pick the best when
it is already the simplest."""

from __future__ import annotations

import numpy as np

from stage0c import CANDIDATES, apply_override, select_model

LABELS = [label for label, _ in CANDIDATES]


def _losses_and_metrics(gaps: dict, seed: int = 3,
                        n_days: int = 212) -> tuple:
    """Per-day QLIKE losses with the given mean gaps to the base.

    gaps maps a model label to its mean loss above the base series.
    The base series is seeded normal noise, and the added noise is
    demeaned, so each model mean loss is exactly the base mean plus
    its gap. The same call always gives the same losses. Metrics
    are the mean losses.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(0.27, 0.05, size=n_days)
    losses = {}
    for label in LABELS:
        gap = gaps.get(label, 0.0)
        if gap == 0.0:
            losses[label] = base
        else:
            noise = rng.normal(0.0, 0.05, size=n_days)
            noise = noise - noise.mean()
            losses[label] = base + gap + noise
    metrics = {
        label: {"qlike": float(np.mean(losses[label]))}
        for label in LABELS
    }
    return losses, metrics


def test_selection_prefers_the_simplest_not_significantly_worse():
    # GJR normal is the best by a hair, but EWMA and GARCH normal
    # are only a whisker behind and the gaps are noise: the pick is
    # EWMA, the simplest model, with the DM p-value recorded.
    losses, metrics = _losses_and_metrics({
        "GJR-GARCH(1,1)-normal": 0.0,
        "EWMA (0.94)": 0.002,
        "GARCH(1,1)-normal": 0.001,
        "HAR-RV": 0.003,
    })
    result = select_model(metrics, losses)
    assert result["best"] == "GJR-GARCH(1,1)-normal"
    assert result["selected"] == "EWMA (0.94)"
    assert result["dm_p_vs_best"] >= 0.05
    assert "not significantly worse" in result["reason"]


def test_selection_picks_the_best_when_all_simpler_are_worse():
    # GJR normal is the best, and every simpler model is a clear
    # 0.05 worse with no noise in the gap, so every gap is
    # significant and the pick is the best model itself.
    rng = np.random.default_rng(3)
    base = rng.normal(0.27, 0.05, size=212)
    losses = {label: base for label in LABELS}
    for label, gap in [
        ("EWMA (0.94)", 0.05),
        ("GARCH(1,1)-normal", 0.04),
    ]:
        losses[label] = base + gap
    losses["HAR-RV"] = base + 0.03
    metrics = {
        label: {"qlike": float(np.mean(losses[label]))}
        for label in LABELS
    }
    result = select_model(metrics, losses)
    assert result["best"] == "GJR-GARCH(1,1)-normal"
    assert result["selected"] == "GJR-GARCH(1,1)-normal"
    assert result["dm_p_vs_best"] is None
    assert result["reason"] == "lowest test QLIKE"


def test_selection_stops_at_the_first_simpler_that_passes():
    # HAR-RV is the best, EWMA is clearly worse, but GARCH normal
    # is only a whisker behind: the pick is GARCH normal, the first
    # simpler model that is not significantly worse.
    rng = np.random.default_rng(3)
    base = rng.normal(0.27, 0.05, size=212)
    losses = {label: base + 0.02 for label in LABELS}
    losses["HAR-RV"] = base
    losses["EWMA (0.94)"] = base + 0.05
    noise = rng.normal(0.0, 0.05, size=212)
    losses["GARCH(1,1)-normal"] = base + 0.002 + noise - noise.mean()
    noise = rng.normal(0.0, 0.05, size=212)
    losses["GJR-GARCH(1,1)-normal"] = (
        base + 0.010 + noise - noise.mean()
    )
    metrics = {
        label: {"qlike": float(np.mean(losses[label]))}
        for label in LABELS
    }
    result = select_model(metrics, losses)
    assert result["best"] == "HAR-RV"
    assert result["selected"] == "GARCH(1,1)-normal"
    assert result["dm_p_vs_best"] >= 0.05


def test_selection_picks_the_best_when_it_is_simplest():
    # EWMA has the lowest QLIKE, so it is both the best and the
    # simplest: the pick is EWMA with no DM test needed.
    losses, metrics = _losses_and_metrics({
        "EWMA (0.94)": 0.0,
        "GARCH(1,1)-normal": 0.010,
        "GJR-GARCH(1,1)-normal": 0.020,
        "HAR-RV": 0.015,
    })
    result = select_model(metrics, losses)
    assert result["best"] == "EWMA (0.94)"
    assert result["selected"] == "EWMA (0.94)"
    assert result["dm_p_vs_best"] is None
    assert result["reason"] == "lowest test QLIKE"


def test_override_takes_the_best_model_on_xrp():
    # The rule picks EWMA, the worst of the twelve, on a gap the
    # test cannot call significant: the override takes HAR-CJ, the
    # best model, and the reason records the gap.
    selection = {
        "selected": "EWMA (0.94)",
        "best": "HAR-CJ",
        "dm_p_vs_best": 0.1007,
        "reason": "simplest model not significantly worse",
    }
    metrics = {
        "EWMA (0.94)": {"qlike": 0.3131},
        "HAR-CJ": {"qlike": 0.2232},
    }
    result = apply_override("XRP", selection, metrics)
    assert result["selected"] == "HAR-CJ"
    assert result["best"] == "HAR-CJ"
    assert result["dm_p_vs_best"] is None
    assert "overridden" in result["reason"]
    assert "40 percent worse" in result["reason"]


def test_override_takes_the_best_model_on_bnb():
    # The rule picks GARCH normal, 16 percent worse than HAR-RV,
    # on a p-value a hair from significant: the override takes
    # HAR-RV.
    selection = {
        "selected": "GARCH(1,1)-normal",
        "best": "HAR-RV",
        "dm_p_vs_best": 0.0532,
        "reason": "simplest model not significantly worse",
    }
    metrics = {
        "GARCH(1,1)-normal": {"qlike": 0.2552},
        "HAR-RV": {"qlike": 0.2196},
    }
    result = apply_override("BNB", selection, metrics)
    assert result["selected"] == "HAR-RV"
    assert "16 percent worse" in result["reason"]


def test_override_leaves_other_assets_alone():
    # BTC is not overridden, and an asset where the rule already
    # picks the best model is returned unchanged even if it is.
    selection = {
        "selected": "HAR-RV",
        "best": "HAR-RV",
        "dm_p_vs_best": None,
        "reason": "lowest test QLIKE",
    }
    metrics = {"HAR-RV": {"qlike": 0.2352}}
    assert apply_override("BTC", selection, metrics) is selection
    assert apply_override("XRP", selection, metrics) is selection

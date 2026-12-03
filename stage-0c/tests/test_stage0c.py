"""End-to-end test: Stage 0C runs on fake 5-minute bars.

The bars are simulated, so the numbers mean nothing about any real
market. The test checks the pipeline holds together: the daily
frame builds, the HAR features build, the nine arch models and
EWMA fit, the forecasts cover the test set, every reported metric
is finite, the selection picks one of the twelve candidates, the
Model Confidence Set is consistent, and the selected model JSON has
the required shape. The skip test checks an asset with no data file
is skipped with a warning, not crashed on.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from stage0c import (
    ASSETS,
    CANDIDATES,
    analyze_asset,
    available_assets,
    build_selected_model,
)

LABELS = [label for label, _ in CANDIDATES]


def _fake_bars(n_days: int = 100, seed: int = 5) -> pd.DataFrame:
    """100 days of 5-minute bars from a seeded random walk.

    Volatility switches between a calm and a choppy regime halfway
    through, so the series has clustering for the fits to find.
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


def test_stage0c_runs_end_to_end_on_synthetic_bars(tmp_path):
    bars = _fake_bars()
    path = tmp_path / "fake_5m.parquet"
    bars.to_parquet(path, index=False)
    result = analyze_asset("FAKE", path, annual_days=365)
    # 100 days of bars give 99 daily rows: the first day has no
    # previous close to return from, so it is dropped. The HAR
    # feature frame drops the first 22 target days, so 57 of its
    # rows fall in the training set and 20 in the test set.
    assert result["n_days"] == 99
    assert result["n_train"] == 79
    assert result["n_test"] == 20
    assert result["n_feat_train"] == 57
    assert result["bars_per_day_median"] == 288
    assert set(result["metrics"]) == set(LABELS)
    for label, metrics in result["metrics"].items():
        assert np.isfinite(metrics["qlike"])
        assert np.isfinite(metrics["mse"])
        assert 0.0 <= metrics["mz"]["r_squared"] <= 1.0
    for key in ("har_rv", "har_cj"):
        assert result[key]["form"] in ("level", "log")
        assert len(result[key]["forecasts"]) == 20
        assert np.isfinite(result[key]["forecasts"]).all()
    assert result["best_earlier"] in LABELS
    assert 0.0 <= result["dm_rv_pvalue"] <= 1.0
    assert 0.0 <= result["dm_cj_pvalue"] <= 1.0
    sel = result["selection"]
    assert sel["selected"] in LABELS
    assert sel["best"] in LABELS
    assert result["metrics"][sel["best"]]["qlike"] <= min(
        m["qlike"] for m in result["metrics"].values()
    ) + 1e-12
    for key in ("mcs90", "mcs75"):
        mcs = result[key]
        assert set(mcs["included"]) <= set(LABELS)
        assert len(mcs["included"]) >= 1
        assert all(0.0 <= p <= 1.0 for p in mcs["pvalues"].values())
    assert set(result["mcs75"]["included"]) <= set(
        result["mcs90"]["included"]
    )
    assert isinstance(result["mcs_check"], str)


def test_stage0c_runs_end_to_end_on_a_second_synthetic_asset(tmp_path):
    # The pipeline is per-asset, so a second asset file with a
    # different seed and length must run the same way as the first:
    # daily frame, HAR features, fits, forecasts over the test set,
    # finite metrics.
    bars = _fake_bars(n_days=120, seed=11)
    path = tmp_path / "fake2_5m.parquet"
    bars.to_parquet(path, index=False)
    result = analyze_asset("FAKE2", path, annual_days=365)
    assert result["n_days"] == 119
    assert result["n_train"] == 95
    assert result["n_test"] == 24
    assert result["n_feat_train"] == 73
    for metrics in result["metrics"].values():
        assert np.isfinite(metrics["qlike"])
        assert np.isfinite(metrics["mse"])
    assert result["selection"]["selected"] in LABELS


def test_build_selected_model_schema(tmp_path):
    # The selected model JSON has one entry per asset with the
    # chosen model, its QLIKE, the reason, the full comparison
    # table, and the Model Confidence Set with the check.
    bars = _fake_bars()
    path = tmp_path / "fake_5m.parquet"
    bars.to_parquet(path, index=False)
    result = analyze_asset("FAKE", path, annual_days=365)
    doc = build_selected_model([result])
    assert doc["stage"] == "0C"
    assert doc["train_days"] == 79
    assert doc["test_days"] == 20
    assert doc["train_fraction"] == 0.80
    assert isinstance(doc["selection_rule"], str)
    assert set(doc["assets"]) == {"FAKE"}
    entry = doc["assets"]["FAKE"]
    assert set(entry) == {
        "selected_model",
        "selected_qlike",
        "best_model",
        "best_qlike",
        "dm_p_vs_best",
        "reason",
        "comparison",
        "mcs90",
        "mcs75",
        "mcs90_pvalues",
        "mcs75_pvalues",
        "mcs_check",
    }
    assert entry["selected_model"] in LABELS
    assert entry["best_model"] in LABELS
    assert set(entry["comparison"]) == set(LABELS)
    assert entry["selected_qlike"] == entry["comparison"][
        entry["selected_model"]
    ]
    assert entry["best_qlike"] == min(entry["comparison"].values())
    assert set(entry["mcs90"]) <= set(LABELS)
    assert set(entry["mcs75"]) <= set(LABELS)
    assert set(entry["mcs75"]) <= set(entry["mcs90"])
    assert entry["selected_model"] in entry["mcs90"] or (
        "WARNING" in entry["mcs_check"]
    )


def test_available_assets_skips_missing_files(tmp_path):
    # An asset whose Parquet file is absent is skipped with a warning,
    # not a crash, and an asset whose file exists is kept.
    present = tmp_path / "present.parquet"
    present.write_text("x")
    assets = [
        ("HAVE", present, 365),
        ("MISSING", tmp_path / "absent.parquet", 252),
    ]
    kept = available_assets(assets)
    assert kept == [("HAVE", present, 365)]


def test_available_assets_skips_some_of_many(tmp_path):
    # With six assets listed and only two files present, the four
    # missing ones are skipped and the two present ones are kept, in
    # listed order. EUR/USD has no file and is skipped.
    for name in ("btc_usd_5m.parquet", "sol_usd_5m.parquet"):
        (tmp_path / name).write_text("x")
    assets = [
        ("BTC", tmp_path / "btc_usd_5m.parquet", 365),
        ("ETH", tmp_path / "eth_usd_5m.parquet", 365),
        ("BNB", tmp_path / "bnb_usd_5m.parquet", 365),
        ("XRP", tmp_path / "xrp_usd_5m.parquet", 365),
        ("SOL", tmp_path / "sol_usd_5m.parquet", 365),
        ("EUR/USD", tmp_path / "eurusd_5m.parquet", 252),
    ]
    kept = available_assets(assets)
    assert kept == [
        ("BTC", tmp_path / "btc_usd_5m.parquet", 365),
        ("SOL", tmp_path / "sol_usd_5m.parquet", 365),
    ]


def test_assets_list_covers_the_top_five_plus_fx():
    # Stage 0C is configured for the top five cryptocurrencies by
    # market capitalisation, excluding stablecoins, in ranking order,
    # plus EUR/USD. Crypto annualises on 365 days, FX on 252.
    assert [name for name, _, _ in ASSETS] == [
        "BTC", "ETH", "BNB", "XRP", "SOL", "EUR/USD",
    ]
    assert [days for _, _, days in ASSETS] == [
        365, 365, 365, 365, 365, 252,
    ]

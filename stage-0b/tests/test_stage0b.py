"""End-to-end test: Stage 0B runs on fake 5-minute bars.

The bars are simulated, so the numbers mean nothing about any real
market. The test checks the pipeline holds together: the daily frame
builds, the eight models fit, the forecasts and VaR cover the test
set, every reported metric is finite, and the VaR violation counts
sit inside the test set. The skip test checks an asset with no data
file is skipped with a warning, not crashed on.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from models import MODELS
from stage0b import analyze_asset, available_assets


def _fake_bars(n_days: int = 100, seed: int = 5) -> pd.DataFrame:
    """100 days of 5-minute bars from a seeded random walk.

    Volatility switches between a calm and a choppy regime halfway
    through, so the series has clustering for the GARCH fits to find.
    """
    rng = np.random.default_rng(seed)
    bars_per_day = 288
    n = n_days * bars_per_day
    # 5-minute log-return vol of 0.15% calm and 0.4% choppy, which is
    # roughly 2.5% and 7% a day: realistic crypto magnitudes, so the
    # GARCH fits see a well-scaled series.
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


def test_stage0b_runs_end_to_end_on_synthetic_bars(tmp_path):
    bars = _fake_bars()
    path = tmp_path / "fake_5m.parquet"
    bars.to_parquet(path, index=False)
    result = analyze_asset("FAKE", path, annual_days=365)
    # 100 days of bars give 99 daily rows: the first day has no
    # previous close to return from, so it is dropped.
    assert result["n_days"] == 99
    assert result["n_train"] == 79
    assert result["n_test"] == 20
    assert result["bars_per_day_median"] == 288
    model_labels = [label for label, _, _, _ in MODELS]
    assert set(result["fitted"]) == set(model_labels)
    assert set(result["diagnostics"]) == set(model_labels)
    for label in model_labels:
        fit = result["fitted"][label]
        assert np.isfinite(fit["aic"])
        assert np.isfinite(fit["bic"])
        assert fit["persistence"] > 0.0
        assert 0.0 <= result["diagnostics"][label]["lb_pvalue"] <= 1.0
        assert 0.0 <= result["diagnostics"][label]["arch_pvalue"] <= 1.0
    for label, metrics in result["metrics"].items():
        assert np.isfinite(metrics["qlike"])
        assert np.isfinite(metrics["mse"])
        assert 0.0 <= metrics["mz"]["r_squared"] <= 1.0
    for label, var in result["var_tests"].items():
        assert 0 <= var["var95"]["count"] <= 20
        assert 0 <= var["var99"]["count"] <= 20
        assert 0.0 <= var["var95"]["kupiec_p"] <= 1.0
        assert 0.0 <= var["var95"]["christoffersen_p"] <= 1.0
        assert 0.0 <= var["var99"]["kupiec_p"] <= 1.0
        assert 0.0 <= var["var99"]["christoffersen_p"] <= 1.0
    assert result["best_label"] in model_labels
    assert np.isfinite(result["dm_stat"])
    assert 0.0 <= result["dm_pvalue"] <= 1.0


def test_stage0b_runs_end_to_end_on_a_second_synthetic_asset(tmp_path):
    # The pipeline is per-asset, so a second asset file with a
    # different seed and length must run the same way as the first:
    # daily frame, fits, forecasts over the test set, finite metrics.
    bars = _fake_bars(n_days=120, seed=11)
    path = tmp_path / "fake2_5m.parquet"
    bars.to_parquet(path, index=False)
    result = analyze_asset("FAKE2", path, annual_days=365)
    assert result["n_days"] == 119
    assert result["n_train"] == 95
    assert result["n_test"] == 24
    for metrics in result["metrics"].values():
        assert np.isfinite(metrics["qlike"])
        assert np.isfinite(metrics["mse"])
    for var in result["var_tests"].values():
        assert 0 <= var["var95"]["count"] <= 24
        assert 0 <= var["var99"]["count"] <= 24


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
    # Stage 0B is configured for the top five cryptocurrencies by
    # market capitalisation, excluding stablecoins, in ranking order,
    # plus EUR/USD. Crypto annualises on 365 days, FX on 252.
    from stage0b import ASSETS

    assert [name for name, _, _ in ASSETS] == [
        "BTC", "ETH", "BNB", "XRP", "SOL", "EUR/USD",
    ]
    assert [days for _, _, days in ASSETS] == [
        365, 365, 365, 365, 365, 252,
    ]

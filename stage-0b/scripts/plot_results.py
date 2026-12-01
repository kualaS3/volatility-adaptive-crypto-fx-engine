"""Regenerate the Stage 0B charts in research/plots/.

Reads the same pipeline as research.stage0b, so the charts show the
same numbers as research/stage0b_summary.md. Run from stage-0b:

    python scripts/plot_results.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "stage-0a" / "research"))

from data import load_parquet  # noqa: E402
from models import rolling_forecasts  # noqa: E402
from realized import daily_frame  # noqa: E402
from stage0b import ASSETS, TRAIN_FRACTION, analyze_asset  # noqa: E402

PLOTS_DIR = ROOT / "research" / "plots"
ASSET_NAMES = ["BTC", "ETH", "BNB", "XRP", "SOL"]
# Short labels for the chart legend, in the order plotted.
QLIKE_MODELS = [
    ("GJR-GARCH(1,1)-normal", "GJR normal", "#1f77b4"),
    ("EGARCH(1,1)-normal", "EGARCH normal", "#2ca02c"),
    ("GJR-GARCH(1,1)-t", "GJR t", "#ff7f0e"),
    ("EWMA (0.94)", "EWMA", "#9467bd"),
]
BASELINE_LABEL = "GARCH(1,1)-normal"


def plot_qlike_change(results: dict) -> None:
    """QLIKE change against the GARCH normal baseline, in percent.

    Negative is better. One grouped bar per model and asset, so the
    asymmetry gain and the fat-tail cost are visible side by side.
    """
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(ASSET_NAMES))
    width = 0.18
    for i, (label, short, color) in enumerate(QLIKE_MODELS):
        changes = []
        for name in ASSET_NAMES:
            base = results[name]["metrics"][BASELINE_LABEL]["qlike"]
            value = results[name]["metrics"][label]["qlike"]
            changes.append(100.0 * (value - base) / base)
        ax.bar(x + (i - 1.5) * width, changes, width,
               label=short, color=color)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ASSET_NAMES)
    ax.set_ylabel("QLIKE change vs GARCH(1,1)-normal (%)")
    ax.set_title("Asymmetry helps a little, fat tails hurt: QLIKE vs the baseline")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "qlike_change.png", dpi=150)
    plt.close(fig)


def plot_aic_vs_qlike(results: dict) -> None:
    """AIC on the training set against QLIKE on the test set.

    One point per model and asset, coloured by error distribution.
    The t models sit at the lowest AIC and the highest QLIKE, which
    is the tension in words: a better likelihood, a worse forecast.
    """
    colors = {"normal": "#1f77b4", "t": "#ff7f0e", "skewt": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name in ASSET_NAMES:
        fitted = results[name]["fitted"]
        metrics = results[name]["metrics"]
        best_aic = min(fit["aic"] for fit in fitted.values())
        for label, fit in fitted.items():
            dist = "skewt" if "skewt" in label else ("t" if label.endswith("-t") else "normal")
            ax.scatter(fit["aic"] - best_aic, metrics[label]["qlike"],
                       color=colors[dist], s=45, alpha=0.8)
    for dist, color in colors.items():
        ax.scatter([], [], color=color, s=45, label=dist)
    ax.set_xlabel("AIC above the best AIC for that asset (0 is best)")
    ax.set_ylabel("QLIKE on the test set (lower is better)")
    ax.set_title("A better likelihood is not a better forecast")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "aic_vs_qlike.png", dpi=150)
    plt.close(fig)


def plot_var_violations(results: dict) -> None:
    """Observed VaR violations of the best-QLIKE model against expected.

    Two panels, one per level, with a dashed line at the expected
    count: 10.6 at 95 percent and 2.1 at 99 percent over 212 days.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, level, expected in (
        (axes[0], "var95", 10.6),
        (axes[1], "var99", 2.1),
    ):
        counts = []
        for name in ASSET_NAMES:
            best = results[name]["best_label"]
            counts.append(results[name]["var_tests"][best][level]["count"])
        x = np.arange(len(ASSET_NAMES))
        ax.bar(x, counts, color="#1f77b4", width=0.6)
        ax.axhline(expected, color="#d62728", linestyle="--", linewidth=1.2)
        ax.text(len(ASSET_NAMES) - 0.5, expected, f"expected {expected}",
                color="#d62728", ha="right", va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_xticks(x)
        ax.set_xticklabels(ASSET_NAMES)
        ax.set_title(f"VaR {level[3:]}% violations")
        ax.set_ylabel("violations over 212 test days")
    fig.suptitle("VaR coverage of the best-QLIKE model per asset")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "var_violations.png", dpi=150)
    plt.close(fig)


def plot_eth_forecasts() -> None:
    """ETH realised variance against the GJR normal and EWMA forecasts.

    ETH is the one asset where the asymmetry edge is significant, so
    it is the clearest place to see the forecasts move. Log scale,
    because realised variance is spiky.
    """
    bars = load_parquet(str(ROOT.parent / "stage-0a" / "research" / "data" / "eth_usd_5m.parquet"))
    frame = daily_frame(bars)
    returns = frame["ret"]
    realized = frame["rv"]
    n_train = int(len(frame) * TRAIN_FRACTION)
    test_index = realized.index[n_train:]
    realized_test = realized.iloc[n_train:]
    gjr = rolling_forecasts(returns, n_train, "GARCH", 1, "normal",
                            refit_every=20)
    ewma = rolling_forecasts(returns, n_train, "GARCH", 0, "normal",
                             refit_every=20)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(test_index, realized_test, color="#7f7f7f", linewidth=0.8,
            alpha=0.7, label="realised variance")
    ax.plot(test_index, gjr["variance"], color="#1f77b4", linewidth=1.2,
            label="GJR normal forecast")
    ax.plot(test_index, ewma["variance"], color="#ff7f0e", linewidth=1.2,
            label="GARCH normal forecast")
    ax.set_yscale("log")
    ax.set_ylabel("daily variance, percent squared (log scale)")
    ax.set_title("ETH test window: realised variance and the two forecasts")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eth_forecasts.png", dpi=150)
    plt.close(fig)


def plot_skew_shapes() -> None:
    """The three skew shapes, side by side.

    A teaching chart, not results: a symmetric bell, a left-tailed
    (negative skew) bell and a right-tailed (positive skew) bell, all
    with the same mean and variance. Negative skew means the long
    tail points down, so the rare big moves are falls. Our fitted
    returns sit on the middle curve, while the options market prices
    the left-tailed one.
    """
    from scipy.stats import skewnorm

    x = np.linspace(-4, 4, 400)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, skewnorm.pdf(x, -4), color="#d62728", linewidth=1.8,
            label="negative skew (long left tail)")
    ax.plot(x, skewnorm.pdf(x, 0), color="#1f77b4", linewidth=1.8,
            label="no skew (symmetric)")
    ax.plot(x, skewnorm.pdf(x, 4), color="#2ca02c", linewidth=1.8,
            label="positive skew (long right tail)")
    ax.set_xlabel("standardised return")
    ax.set_ylabel("density")
    ax.set_title("What skew looks like: same mean and variance, different tails")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "skew_shapes.png", dpi=150)
    plt.close(fig)


def plot_risk_reversal() -> None:
    """25-delta risk reversal from the Stage -1 Deribit snapshot.

    Put IV minus call IV at 25 delta, in vol points, for BTC and ETH
    at the 7-day and 28-day expiries on 27 Nov 2026. Positive means
    downside puts cost more than upside calls, which is a negatively
    skewed implied distribution. Computed from the snapshot file, not
    typed in: the delta of each option comes from the Stage -1
    Black-Scholes helpers, and the nearest 25-delta put and call per
    expiry give the two IVs.
    """
    sys.path.insert(0, str(REPO_ROOT / "stage-minus-1"))
    from black_scholes import bs_delta_call, bs_delta_put  # noqa: E402

    snap = pd.read_csv(
        REPO_ROOT / "stage-minus-1" / "data"
        / "option_chain_snapshot_2026-11-27.csv"
    )
    snap_date = pd.to_datetime("2026-11-27").date()
    labels = []
    values = []
    for (ccy, expiry), group in snap.groupby(["currency", "expiry"]):
        expiry_date = pd.to_datetime(expiry).date()
        t = (expiry_date - snap_date).days / 365.0
        spot = float(group["underlying_price"].iloc[0])
        rows = []
        for _, r in group.iterrows():
            if r["mark_iv"] <= 0:
                continue
            sigma = float(r["mark_iv"]) / 100.0
            if r["option_type"] == "C":
                d = bs_delta_call(spot, float(r["strike"]), t, sigma)
            else:
                d = bs_delta_put(spot, float(r["strike"]), t, sigma)
            rows.append((r["option_type"], d, float(r["mark_iv"])))
        df = pd.DataFrame(rows, columns=["type", "delta", "iv"])
        calls = df[df["type"] == "C"]
        puts = df[df["type"] == "P"]
        c25 = calls.iloc[(calls["delta"] - 0.25).abs().argsort()[:1]]
        p25 = puts.iloc[(puts["delta"] + 0.25).abs().argsort()[:1]]
        labels.append(f"{ccy} {int(t * 365)}d")
        values.append(float(p25["iv"].iloc[0] - c25["iv"].iloc[0]))
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    ax.bar(x, values, color="#d62728", width=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("25-delta put IV minus 25-delta call IV (vol points)")
    ax.set_title("Crypto options price downside higher: 25-delta risk reversal, 27 Nov 2026")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "risk_reversal.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the pipeline for the five assets and draw the four charts."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, path, annual_days in ASSETS:
        if name == "EUR/USD":
            continue
        result = analyze_asset(name, path, annual_days)
        results[name] = result
        print(f"{name}: best {result['best_label']}, "
              f"QLIKE {result['metrics'][result['best_label']]['qlike']:.4f}")
    plot_qlike_change(results)
    plot_aic_vs_qlike(results)
    plot_var_violations(results)
    plot_eth_forecasts()
    plot_skew_shapes()
    plot_risk_reversal()
    for png in sorted(PLOTS_DIR.glob("*.png")):
        print(f"wrote {png} ({png.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

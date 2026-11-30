"""Stage 0A: EWMA vs vanilla GARCH(1,1) on daily realized variance.

For each asset in ASSETS: load the 5-minute bars, build the daily
frame, split 80/20, fit GARCH(1,1) on train, forecast one day ahead
across test with refits every 20 days, score against constant and
EWMA baselines on QLIKE, MSE and Mincer-Zarnowitz, run a
Diebold-Mariano test against the best baseline, and write the
results tables to research/stage0a_summary.md. The method and the
findings are written up in README.md. This file only computes.

Run from stage-0a: python -m research.stage0a
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from baselines import constant_variance, ewma_variance
from data import load_parquet
from evaluate import (
    arch_lm,
    diebold_mariano,
    ljung_box_sq,
    mincer_zarnowitz,
    mse,
    qlike,
    qlike_losses,
)
from garch_fit import fit_garch, rolling_forecasts, summarize_fit
from realized import daily_frame

TRAIN_FRACTION = 0.80
REFIT_EVERY = 20
# The top five cryptocurrencies by market capitalisation, excluding
# stablecoins, in ranking order (CoinGecko, 2026-11-24), then EUR/USD.
# Crypto annualises on 365 days, FX on 252 trading days.
ASSETS = [
    ("BTC", "research/data/btc_usd_5m.parquet", 365),
    ("ETH", "research/data/eth_usd_5m.parquet", 365),
    ("BNB", "research/data/bnb_usd_5m.parquet", 365),
    ("XRP", "research/data/xrp_usd_5m.parquet", 365),
    ("SOL", "research/data/sol_usd_5m.parquet", 365),
    ("EUR/USD", "research/data/eurusd_5m.parquet", 252),
]


def analyze_asset(name: str, parquet_path: Path,
                  annual_days: int) -> dict:
    """Run the whole pipeline for one asset and return its results."""
    bars = load_parquet(str(parquet_path))
    frame = daily_frame(bars)
    returns = frame["ret"]
    realized_all = frame["rv"]
    n_days = len(frame)
    n_train = int(n_days * TRAIN_FRACTION)
    train = returns.iloc[:n_train]
    test = returns.iloc[n_train:]
    realized = realized_all.iloc[n_train:]

    fitted = fit_garch(train)
    summary = summarize_fit(fitted, annual_days=annual_days)
    cond_vol = fitted.conditional_volatility
    standardised = train / cond_vol
    lb_stat, lb_pvalue = ljung_box_sq(standardised, lags=10)
    arch_stat, arch_pvalue = arch_lm(standardised, lags=10)

    garch_var = rolling_forecasts(returns, n_train, refit_every=REFIT_EVERY)
    const_var = pd.Series(
        np.full(len(test), constant_variance(train)), index=test.index
    )
    ewma_var = ewma_variance(returns).iloc[n_train:]

    forecasts = {
        "GARCH(1,1)": garch_var,
        "Constant": const_var,
        "EWMA (0.94)": ewma_var,
    }
    metrics = {}
    for label, forecast in forecasts.items():
        metrics[label] = {
            "qlike": qlike(realized, forecast),
            "mse": mse(realized, forecast),
            "mz": mincer_zarnowitz(realized, forecast),
        }
    best_label = min(
        ("Constant", "EWMA (0.94)"),
        key=lambda label: metrics[label]["qlike"],
    )
    best_var = const_var if best_label == "Constant" else ewma_var
    dm = diebold_mariano(
        qlike_losses(realized, garch_var),
        qlike_losses(realized, best_var),
    )

    return {
        "name": name,
        "first_date": str(frame.index[0]),
        "last_date": str(frame.index[-1]),
        "n_bars": len(bars),
        "n_days": n_days,
        "n_train": n_train,
        "n_test": len(test),
        "bars_per_day_median": float(frame["n_bars"].median()),
        "bars_per_day_min": int(frame["n_bars"].min()),
        "summary": summary,
        "lb_stat": lb_stat,
        "lb_pvalue": lb_pvalue,
        "arch_stat": arch_stat,
        "arch_pvalue": arch_pvalue,
        "metrics": metrics,
        "best_baseline": best_label,
        "dm_stat": dm["statistic"],
        "dm_pvalue": dm["p_value"],
    }


def _fmt(value: float, spec: str) -> str:
    """Format a float, or n/a when it is not a number.

    The constant baseline has no identified Mincer-Zarnowitz slope,
    so its slope and intercept are NaN and print as n/a.
    """
    if value != value:  # NaN is the only float unequal to itself
        return "n/a"
    return format(value, spec)


def print_asset(result: dict) -> None:
    """Print one asset's fitted parameters and metric table."""
    s = result["summary"]
    print(f"\n=== {result['name']} ===")
    print(f"Data: {result['n_bars']} 5-minute bars, "
          f"{result['first_date']} to {result['last_date']}, "
          f"{result['n_days']} days, {result['n_train']} train / "
          f"{result['n_test']} test, bars per day median "
          f"{result['bars_per_day_median']:.0f} min "
          f"{result['bars_per_day_min']}")
    print(f"mu={s.mu:.4f}  omega={s.omega:.4f}  alpha={s.alpha:.4f}  "
          f"beta={s.beta:.4f}")
    print(f"persistence={s.persistence:.4f}  "
          f"half-life={s.half_life_days:.1f} days  "
          f"unconditional vol={s.unconditional_daily_vol_pct:.2f}%/day  "
          f"annualised vol={s.annualized_vol_pct:.1f}%")
    print(f"Ljung-Box on squared residuals (lag 10): "
          f"stat={result['lb_stat']:.2f} p={result['lb_pvalue']:.4f}")
    print(f"ARCH-LM on residuals (lag 10): "
          f"stat={result['arch_stat']:.2f} p={result['arch_pvalue']:.4f}")
    print(f"{'model':<12} {'QLIKE':>8} {'MSE':>10} "
          f"{'MZ R2':>7} {'MZ slope':>9} {'MZ int.':>8}")
    for label, m in result["metrics"].items():
        print(f"{label:<12} {m['qlike']:>8.4f} {m['mse']:>10.2f} "
              f"{m['mz']['r_squared']:>7.3f} "
              f"{_fmt(m['mz']['slope'], '.3f'):>9} "
              f"{_fmt(m['mz']['intercept'], '.3f'):>8}")
    print(f"Diebold-Mariano GARCH vs {result['best_baseline']}: "
          f"stat={result['dm_stat']:.2f} p={result['dm_pvalue']:.4f}")


def build_summary_markdown(results: list, skipped: list) -> str:
    """Assemble research/stage0a_summary.md from the computed results.

    Results only: a headline table across assets, then per asset the
    data line, the fitted parameters, the diagnostics and the metric
    table. No method and no interpretation. Those live in README.md.
    Assets with no data file are listed in one line.
    """
    lines = [
        "# Stage 0A: EWMA vs GARCH(1,1) on daily realized variance",
        "",
        "| Asset | QLIKE GARCH | QLIKE EWMA | QLIKE Constant | DM p-value |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        m = result["metrics"]
        lines.append(
            f"| {result['name']} | {m['GARCH(1,1)']['qlike']:.4f} | "
            f"{m['EWMA (0.94)']['qlike']:.4f} | "
            f"{m['Constant']['qlike']:.4f} | {result['dm_pvalue']:.3f} |"
        )
    lines.append("")
    for result in results:
        s = result["summary"]
        lines += [
            f"## {result['name']}",
            "",
            f"Data: {result['n_bars']} 5-minute bars, "
            f"{result['first_date']} to {result['last_date']}, "
            f"{result['n_days']} days, {result['n_train']} in the "
            f"training set and {result['n_test']} in the test set. Bars "
            f"per day: median {result['bars_per_day_median']:.0f}, "
            f"minimum {result['bars_per_day_min']}.",
            "",
            "### Fitted GARCH(1,1)",
            "",
            "| Parameter | Value |",
            "|---|---|",
            f"| mu | {s.mu:.4f} |",
            f"| omega | {s.omega:.4f} |",
            f"| alpha | {s.alpha:.4f} |",
            f"| beta | {s.beta:.4f} |",
            f"| persistence (alpha + beta) | {s.persistence:.4f} |",
            f"| half-life (days) | {s.half_life_days:.1f} |",
            f"| unconditional daily vol (%) | "
            f"{s.unconditional_daily_vol_pct:.2f} |",
            f"| annualised vol (%) | {s.annualized_vol_pct:.1f} |",
            "",
            "### Diagnostics on the in-sample fit",
            "",
            f"Ljung-Box on squared standardised residuals, lag 10: "
            f"statistic {result['lb_stat']:.2f}, "
            f"p-value {result['lb_pvalue']:.4f}. "
            f"ARCH-LM on standardised residuals, lag 10: statistic "
            f"{result['arch_stat']:.2f}, "
            f"p-value {result['arch_pvalue']:.4f}.",
            "",
            "### Out-of-sample metrics",
            "",
            "| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |",
            "|---|---|---|---|---|---|",
        ]
        for label, m in result["metrics"].items():
            lines.append(
                f"| {label} | {m['qlike']:.4f} | {m['mse']:.2f} | "
                f"{m['mz']['r_squared']:.3f} | "
                f"{_fmt(m['mz']['slope'], '.3f')} | "
                f"{_fmt(m['mz']['intercept'], '.3f')} |"
            )
        lines += [
            "",
            f"Diebold-Mariano GARCH vs {result['best_baseline']}: "
            f"statistic {result['dm_stat']:.2f}, "
            f"p-value {result['dm_pvalue']:.4f}.",
            "",
        ]
    if skipped:
        lines += [
            "## Skipped",
            "",
            f"No data file: {', '.join(name for name, _, _ in skipped)}.",
            "",
        ]
    return "\n".join(lines)


def available_assets(assets, root: Path) -> list:
    """The assets whose data file exists, warning about the rest.

    An asset with no Parquet file is skipped with a plain warning
    rather than crashing the run: EUR/USD has no usable free 5-minute
    source from this machine yet, so Stage 0A runs on the crypto assets
    alone until an FX source is found. The skipped asset stays listed
    in ASSETS, so it slots back in the moment its file appears.
    """
    available = []
    for asset in assets:
        name, relative_path, annual_days = asset
        if (root / relative_path).exists():
            available.append(asset)
        else:
            print(f"WARNING: skipping {name}: no data file at "
                  f"{relative_path}")
    return available


def main() -> None:
    assets = available_assets(ASSETS, ROOT)
    if not assets:
        raise SystemExit("no data files found under research/data: run "
                         "scripts/fetch_research_data.py first")
    skipped = [asset for asset in ASSETS if asset not in assets]
    results = []
    for name, relative_path, annual_days in assets:
        result = analyze_asset(name, ROOT / relative_path, annual_days)
        results.append(result)
        print_asset(result)
    summary_path = ROOT / "research" / "stage0a_summary.md"
    summary_path.write_text(
        build_summary_markdown(results, skipped), encoding="utf-8"
    )
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()

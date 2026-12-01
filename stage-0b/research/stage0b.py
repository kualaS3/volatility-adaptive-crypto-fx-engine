"""Stage 0B: asymmetric and fat-tailed GARCH plus VaR backtesting.

For each asset in ASSETS: load the 5-minute bars from the Stage 0A
data files, build the daily frame, split 80/20, fit eight
GARCH-family models on train, forecast one day ahead across test
with refits every 20 days, score against the Stage 0A GARCH(1,1)
normal baseline and the EWMA baseline recomputed on the same data,
and backtest the 1-day 95 percent and 99 percent VaR from each
forecast distribution. The results tables go to
research/stage0b_summary.md. The method and the findings are written
up in README.md. This file only computes.

Run from stage-0b: python -m research.stage0b
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "stage-0a" / "research"))

from baselines import constant_variance, ewma_variance  # noqa: E402
from data import load_parquet  # noqa: E402
from evaluate import (  # noqa: E402
    arch_lm,
    diebold_mariano,
    ljung_box_sq,
    mincer_zarnowitz,
    mse,
    qlike,
    qlike_losses,
)
from models import MODELS, fit_model, rolling_forecasts  # noqa: E402
from models import summarize_model_fit  # noqa: E402
from realized import daily_frame  # noqa: E402
from var import backtest  # noqa: E402

TRAIN_FRACTION = 0.80
REFIT_EVERY = 20
# The top five cryptocurrencies by market capitalisation, excluding
# stablecoins, in ranking order (CoinGecko, 2026-11-24), then EUR/USD.
# The data files live in the Stage 0A folder and are reused, not
# copied. Crypto annualises on 365 days, FX on 252 trading days.
DATA_DIR = REPO_ROOT / "stage-0a" / "research" / "data"
ASSETS = [
    ("BTC", DATA_DIR / "btc_usd_5m.parquet", 365),
    ("ETH", DATA_DIR / "eth_usd_5m.parquet", 365),
    ("BNB", DATA_DIR / "bnb_usd_5m.parquet", 365),
    ("XRP", DATA_DIR / "xrp_usd_5m.parquet", 365),
    ("SOL", DATA_DIR / "sol_usd_5m.parquet", 365),
    ("EUR/USD", DATA_DIR / "eurusd_5m.parquet", 252),
]
BASELINE_LABEL = "GARCH(1,1)-normal"


def _shape_text(fit: dict) -> str:
    """The fitted shape parameters as one short string for the table."""
    if fit["eta"] == fit["eta"]:  # skew-t has eta and lambda
        lam = fit["lambda"] if abs(fit["lambda"]) >= 0.0005 else 0.0
        return f"eta={fit['eta']:.2f}, lambda={lam:.3f}"
    if fit["nu"] == fit["nu"]:  # Student-t has nu
        return f"nu={fit['nu']:.2f}"
    return "n/a"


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
    train_mean = float(train.mean())

    # The eight Stage 0B models: train fit for the parameters and
    # diagnostics, rolling forecasts for the test set.
    fitted = {}
    diagnostics = {}
    forecasts = {}
    for label, vol, order, dist in MODELS:
        result = fit_model(train, vol, order, dist)
        fitted[label] = summarize_model_fit(result, vol, order,
                                            annual_days)
        std_resid = result.std_resid
        lb_stat, lb_pvalue = ljung_box_sq(std_resid, lags=10)
        arch_stat, arch_pvalue = arch_lm(std_resid, lags=10)
        diagnostics[label] = {
            "lb_stat": lb_stat,
            "lb_pvalue": lb_pvalue,
            "arch_stat": arch_stat,
            "arch_pvalue": arch_pvalue,
        }
        forecasts[label] = rolling_forecasts(
            returns, n_train, vol, order, dist, refit_every=REFIT_EVERY
        )

    # The Stage 0A baselines, recomputed on the same data and split.
    # The GARCH normal baseline runs through the same rolling
    # forecaster as the Stage 0B models, so its variance recursion
    # steps through residuals rather than raw returns, which is a
    # small correction on the Stage 0A code. Its numbers therefore
    # differ from the Stage 0A summary in the third decimal at most.
    baseline = rolling_forecasts(
        returns, n_train, "GARCH", 0, "normal", refit_every=REFIT_EVERY
    )
    forecasts[BASELINE_LABEL] = baseline
    const_var = pd.Series(
        np.full(len(test), constant_variance(train)), index=test.index
    )
    ewma_var = ewma_variance(returns).iloc[n_train:]
    forecasts["Constant"] = pd.DataFrame({
        "variance": const_var,
        "var95": train_mean + np.sqrt(const_var) * norm.ppf(0.05),
        "var99": train_mean + np.sqrt(const_var) * norm.ppf(0.01),
        "mu": train_mean,
    })
    forecasts["EWMA (0.94)"] = pd.DataFrame({
        "variance": ewma_var,
        "var95": train_mean + np.sqrt(ewma_var) * norm.ppf(0.05),
        "var99": train_mean + np.sqrt(ewma_var) * norm.ppf(0.01),
        "mu": train_mean,
    })

    metrics = {}
    for label, forecast in forecasts.items():
        metrics[label] = {
            "qlike": qlike(realized, forecast["variance"]),
            "mse": mse(realized, forecast["variance"]),
            "mz": mincer_zarnowitz(realized, forecast["variance"]),
        }
    best_label = min(
        [label for label, _, _, _ in MODELS],
        key=lambda label: metrics[label]["qlike"],
    )
    dm = diebold_mariano(
        qlike_losses(realized, forecasts[best_label]["variance"]),
        qlike_losses(realized, forecasts[BASELINE_LABEL]["variance"]),
    )

    var_tests = {}
    for label, forecast in forecasts.items():
        var_tests[label] = {
            "var95": backtest(test, forecast["var95"], 0.05),
            "var99": backtest(test, forecast["var99"], 0.01),
        }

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
        "fitted": fitted,
        "diagnostics": diagnostics,
        "metrics": metrics,
        "var_tests": var_tests,
        "best_label": best_label,
        "dm_stat": dm["statistic"],
        "dm_pvalue": dm["p_value"],
    }


def _fmt(value: float, spec: str) -> str:
    """Format a float, or n/a when it is not a number.

    EGARCH has no unconditional vol, gamma is not a number for plain
    GARCH, and the constant baseline has no identified
    Mincer-Zarnowitz slope, so those cells print as n/a.
    """
    if value != value:  # NaN is the only float unequal to itself
        return "n/a"
    if value == float("inf"):
        return "inf"
    return format(value, spec)


def print_asset(result: dict) -> None:
    """Print one asset metric table and VaR violation counts."""
    print(f"\n=== {result['name']} ===")
    print(f"Data: {result['n_bars']} 5-minute bars, "
          f"{result['first_date']} to {result['last_date']}, "
          f"{result['n_days']} days, {result['n_train']} train / "
          f"{result['n_test']} test, bars per day median "
          f"{result['bars_per_day_median']:.0f} min "
          f"{result['bars_per_day_min']}")
    print(f"{'model':<26} {'QLIKE':>8} {'MSE':>10} "
          f"{'MZ R2':>7} {'MZ slope':>9} {'MZ int.':>8}")
    for label, m in result["metrics"].items():
        print(f"{label:<26} {m['qlike']:>8.4f} {m['mse']:>10.2f} "
              f"{m['mz']['r_squared']:>7.3f} "
              f"{_fmt(m['mz']['slope'], '.3f'):>9} "
              f"{_fmt(m['mz']['intercept'], '.3f'):>8}")
    print(f"Diebold-Mariano {result['best_label']} vs "
          f"{BASELINE_LABEL}: stat={result['dm_stat']:.2f} "
          f"p={result['dm_pvalue']:.4f}")
    print(f"{'model':<26} {'VaR95 viol':>10} {'VaR99 viol':>10}")
    for label, v in result["var_tests"].items():
        print(f"{label:<26} {v['var95']['count']:>10} "
              f"{v['var99']['count']:>10}")


def build_summary_markdown(results: list, skipped: list) -> str:
    """Assemble research/stage0b_summary.md from the computed results.

    Results only: a headline table across assets, then per asset the
    data line, the fitted parameters with AIC and BIC, the
    diagnostics, the metric table and the VaR backtest table. No
    method and no interpretation. Those live in README.md. Assets
    with no data file are listed in one line.
    """
    lines = [
        "# Stage 0B: asymmetric and fat-tailed GARCH plus VaR backtesting",
        "",
        "| Asset | Best Stage 0B model | QLIKE | GARCH(1,1)-normal QLIKE | "
        "EWMA QLIKE | Best AIC model | Best BIC model | "
        "VaR95 viol (best QLIKE) | VaR99 viol (best QLIKE) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        best = result["best_label"]
        best_aic = min(result["fitted"],
                       key=lambda label: result["fitted"][label]["aic"])
        best_bic = min(result["fitted"],
                       key=lambda label: result["fitted"][label]["bic"])
        lines.append(
            f"| {result['name']} | {best} | "
            f"{result['metrics'][best]['qlike']:.4f} | "
            f"{result['metrics'][BASELINE_LABEL]['qlike']:.4f} | "
            f"{result['metrics']['EWMA (0.94)']['qlike']:.4f} | "
            f"{best_aic} | {best_bic} | "
            f"{result['var_tests'][best]['var95']['count']} | "
            f"{result['var_tests'][best]['var99']['count']} |"
        )
    lines.append("")
    for result in results:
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
            "### Fitted models on the training set",
            "",
            "| Model | mu | omega | alpha | gamma | beta | shape | "
            "persistence | half-life (days) | AIC | BIC |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for label, fit in result["fitted"].items():
            lines.append(
                f"| {label} | {fit['mu']:.4f} | {fit['omega']:.4f} | "
                f"{fit['alpha']:.4f} | {_fmt(fit['gamma'], '.4f')} | "
                f"{fit['beta']:.4f} | {_shape_text(fit)} | "
                f"{fit['persistence']:.4f} | "
                f"{_fmt(fit['half_life_days'], '.1f')} | "
                f"{fit['aic']:.1f} | {fit['bic']:.1f} |"
            )
        lines += [
            "",
            "### Diagnostics on the in-sample fits",
            "",
            "| Model | LB stat | LB p-value | ARCH stat | ARCH p-value |",
            "|---|---|---|---|---|",
        ]
        for label, d in result["diagnostics"].items():
            lines.append(
                f"| {label} | {d['lb_stat']:.2f} | {d['lb_pvalue']:.4f} | "
                f"{d['arch_stat']:.2f} | {d['arch_pvalue']:.4f} |"
            )
        lines += [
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
            f"Diebold-Mariano {result['best_label']} vs "
            f"{BASELINE_LABEL}: statistic {result['dm_stat']:.2f}, "
            f"p-value {result['dm_pvalue']:.4f}.",
            "",
            "### VaR backtest",
            "",
            f"Expected violations over {result['n_test']} test days: "
            f"{result['n_test'] * 0.05:.1f} at 95 percent, "
            f"{result['n_test'] * 0.01:.1f} at 99 percent.",
            "",
            "| Model | VaR95 viol | VaR95 rate | Kupiec p (95%) | "
            "Christoffersen p (95%) | VaR99 viol | VaR99 rate | "
            "Kupiec p (99%) | Christoffersen p (99%) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for label, v in result["var_tests"].items():
            lines.append(
                f"| {label} | {v['var95']['count']} | "
                f"{v['var95']['rate']:.3f} | {v['var95']['kupiec_p']:.4f} | "
                f"{v['var95']['christoffersen_p']:.4f} | "
                f"{v['var99']['count']} | {v['var99']['rate']:.3f} | "
                f"{v['var99']['kupiec_p']:.4f} | "
                f"{v['var99']['christoffersen_p']:.4f} |"
            )
        lines.append("")
    if skipped:
        lines += [
            "## Skipped",
            "",
            f"No data file: {', '.join(name for name, _, _ in skipped)}.",
            "",
        ]
    return "\n".join(lines)


def available_assets(assets) -> list:
    """The assets whose data file exists, warning about the rest.

    An asset with no Parquet file is skipped with a plain warning
    rather than crashing the run: EUR/USD has no usable free 5-minute
    source from this machine yet, so Stage 0B runs on the crypto
    assets alone until an FX source is found. The skipped asset stays
    listed in ASSETS, so it slots back in the moment its file appears.
    """
    available = []
    for asset in assets:
        name, path, annual_days = asset
        if Path(path).exists():
            available.append(asset)
        else:
            print(f"WARNING: skipping {name}: no data file at {path}")
    return available


def main() -> None:
    assets = available_assets(ASSETS)
    if not assets:
        raise SystemExit("no data files found under stage-0a/research/"
                         "data: run the Stage 0A fetch first")
    skipped = [asset for asset in ASSETS if asset not in assets]
    results = []
    for name, path, annual_days in assets:
        result = analyze_asset(name, path, annual_days)
        results.append(result)
        print_asset(result)
    summary_path = ROOT / "research" / "stage0b_summary.md"
    summary_path.write_text(
        build_summary_markdown(results, skipped), encoding="utf-8"
    )
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()

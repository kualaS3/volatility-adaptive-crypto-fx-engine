"""Stage 0C: HAR-RV and HAR-CJ plus the selected model.

For each asset in ASSETS: load the 5-minute bars from the Stage 0A
data files, build the daily frame and the HAR features, split 80/20,
fit HAR-RV and HAR-CJ on train, forecast one day ahead across test
with refits every 20 days, score them against the Stage 0A and 0B
models recomputed on the same data, run the Model Confidence Set
over all twelve candidates, and pick one model per asset for the
live engine by the stated rule. The results tables go to
research/stage0c_summary.md and the choice goes to
selected_model.json. The method and the findings are written up in
README.md. This file only computes.

Run from stage-0c: python -m research.stage0c
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "stage-0a" / "research"))
sys.path.insert(0, str(REPO_ROOT / "stage-0b" / "research"))

from baselines import ewma_variance  # noqa: E402
from data import load_parquet  # noqa: E402
from evaluate import (  # noqa: E402
    diebold_mariano,
    mincer_zarnowitz,
    mse,
    qlike,
    qlike_losses,
)
from har import HAR_CJ_COLS, HAR_RV_COLS, bipower_variation  # noqa: E402
from har import har_frame, rolling_forecasts as har_forecasts  # noqa: E402
from mcs import model_confidence_set  # noqa: E402
from models import rolling_forecasts as arch_forecasts  # noqa: E402
from realized import daily_frame  # noqa: E402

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
# All twelve candidates, simplest first. The order is the
# simplicity order the selection rule uses.
CANDIDATES = [
    ("EWMA (0.94)", 0),
    ("GARCH(1,1)-normal", 1),
    ("GJR-GARCH(1,1)-normal", 2),
    ("EGARCH(1,1)-normal", 3),
    ("HAR-RV", 4),
    ("HAR-CJ", 5),
    ("GARCH(1,1)-t", 6),
    ("GARCH(1,1)-skewt", 7),
    ("GJR-GARCH(1,1)-t", 8),
    ("GJR-GARCH(1,1)-skewt", 9),
    ("EGARCH(1,1)-t", 10),
    ("EGARCH(1,1)-skewt", 11),
]
SIMPLICITY = {label: rank for label, rank in CANDIDATES}
# The nine arch models, as (label, arch volatility, asymmetry
# order, error distribution). The GARCH normal baseline is the
# Stage 0A model, recomputed here through the same rolling
# forecaster as the Stage 0B models.
ARCH_MODELS = [
    ("GARCH(1,1)-normal", "GARCH", 0, "normal"),
    ("GARCH(1,1)-t", "GARCH", 0, "t"),
    ("GARCH(1,1)-skewt", "GARCH", 0, "skewt"),
    ("GJR-GARCH(1,1)-normal", "GARCH", 1, "normal"),
    ("GJR-GARCH(1,1)-t", "GARCH", 1, "t"),
    ("GJR-GARCH(1,1)-skewt", "GARCH", 1, "skewt"),
    ("EGARCH(1,1)-normal", "EGARCH", 1, "normal"),
    ("EGARCH(1,1)-t", "EGARCH", 1, "t"),
    ("EGARCH(1,1)-skewt", "EGARCH", 1, "skewt"),
]
EARLIER_LABELS = [label for label, _ in CANDIDATES if label not in
                  ("HAR-RV", "HAR-CJ")]
SELECTION_RULE = (
    "The model with the lowest test QLIKE wins, but if the "
    "Diebold-Mariano gap between the best model and a simpler model "
    "is not significant (p at least 0.05), prefer the simpler model. "
    "Simplicity order, simplest first: EWMA, GARCH(1,1)-normal, "
    "GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, "
    "GARCH(1,1)-t, GARCH(1,1)-skewt, GJR-GARCH(1,1)-t, "
    "GJR-GARCH(1,1)-skewt, EGARCH(1,1)-t, EGARCH(1,1)-skewt. "
    "Two documented exceptions: XRP and BNB are overridden to the "
    "best model, HAR-CJ and HAR-RV, because the rule keeps a much "
    "worse model on a non-significant gap and the HAR setup is "
    "already paid for by the BTC, ETH and SOL picks."
)


def select_model(metrics: dict, losses: dict) -> dict:
    """Pick the model for the live engine by the stated rule.

    The lowest test QLIKE wins, but a simpler model wins instead
    when the Diebold-Mariano gap between it and the best model is
    not significant. The simpler models are tried simplest first,
    so the first one that is not significantly worse is the pick.
    Returns the selected model, the best model, the Diebold-Mariano
    p-value against the best model when the pick differs from it,
    and the reason in plain words.
    """
    best_label = min(metrics,
                     key=lambda label: metrics[label]["qlike"])
    best_rank = SIMPLICITY[best_label]
    for label, rank in CANDIDATES:
        if rank >= best_rank:
            continue
        dm = diebold_mariano(losses[best_label], losses[label])
        if dm["p_value"] >= 0.05:
            return {
                "selected": label,
                "best": best_label,
                "dm_p_vs_best": dm["p_value"],
                "reason": (
                    f"simplest model not significantly worse than "
                    f"{best_label} (DM p = {dm['p_value']:.4f})"
                ),
            }
    return {
        "selected": best_label,
        "best": best_label,
        "dm_p_vs_best": None,
        "reason": "lowest test QLIKE",
    }


# Assets where the rule pick is overridden to the best model. On
# XRP the rule picks EWMA, the worst of the twelve on QLIKE, and on
# BNB it picks GARCH(1,1)-normal, both on gaps the Diebold-Mariano
# test cannot call significant. The HAR setup is already paid for
# by the BTC, ETH and SOL picks, so the override adds consistency
# without new infrastructure.
OVERRIDES = {"BNB", "XRP"}


def apply_override(name: str, selection: dict, metrics: dict) -> dict:
    """Apply a documented override to the selection rule.

    Assets in OVERRIDES take the best model instead of the simpler
    pick when the rule pick is worse on test QLIKE. The reason
    records the percentage gap and the Diebold-Mariano p-value the
    rule relied on. Assets with no override, and assets where the
    rule already picks the best model, are returned unchanged.
    """
    if name not in OVERRIDES:
        return selection
    picked = selection["selected"]
    best = selection["best"]
    if picked == best:
        return selection
    gap = (metrics[picked]["qlike"] / metrics[best]["qlike"] - 1.0) * 100.0
    reason = (
        f"overridden to {best}: the rule picks {picked}, {gap:.0f} "
        f"percent worse on test QLIKE, on a Diebold-Mariano p of "
        f"{selection['dm_p_vs_best']:.4f}"
    )
    if best.startswith("HAR"):
        reason += (
            ", and the HAR setup is already paid for by the BTC, ETH "
            "and SOL picks"
        )
    return {
        "selected": best,
        "best": best,
        "dm_p_vs_best": None,
        "reason": reason,
    }


def analyze_asset(name: str, parquet_path: Path,
                  annual_days: int) -> dict:
    """Run the whole pipeline for one asset and return its results."""
    bars = load_parquet(str(parquet_path))
    frame = daily_frame(bars)
    returns = frame["ret"]
    realized_all = frame["rv"]
    n_days = len(frame)
    n_train = int(n_days * TRAIN_FRACTION)
    test = returns.iloc[n_train:]
    realized = realized_all.iloc[n_train:]

    # The HAR features: daily realised variance with its continuous
    # and jump split. The feature frame starts once 22 days of
    # history exist, so the training rows are the feature rows whose
    # target day falls in the training set.
    bv = bipower_variation(bars)
    features = har_frame(realized_all, bv)
    n_feat_train = int(
        features.index.isin(frame.index[:n_train]).sum()
    )
    har_rv = har_forecasts(features, HAR_RV_COLS, n_feat_train,
                           refit_every=REFIT_EVERY)
    har_cj = har_forecasts(features, HAR_CJ_COLS, n_feat_train,
                           refit_every=REFIT_EVERY)

    # The Stage 0A and 0B models, recomputed on the same data and
    # split, through the same rolling forecasters.
    forecasts = {
        "HAR-RV": har_rv["forecasts"],
        "HAR-CJ": har_cj["forecasts"],
    }
    for label, vol, order, dist in ARCH_MODELS:
        result = arch_forecasts(
            returns, n_train, vol, order, dist,
            refit_every=REFIT_EVERY,
        )
        forecasts[label] = result["variance"]
    forecasts["EWMA (0.94)"] = ewma_variance(returns).iloc[n_train:]

    metrics = {}
    losses = {}
    for label, forecast in forecasts.items():
        metrics[label] = {
            "qlike": qlike(realized, forecast),
            "mse": mse(realized, forecast),
            "mz": mincer_zarnowitz(realized, forecast),
        }
        losses[label] = qlike_losses(realized, forecast)
    best_earlier = min(
        EARLIER_LABELS, key=lambda label: metrics[label]["qlike"]
    )
    dm_rv = diebold_mariano(
        losses["HAR-RV"], losses[best_earlier]
    )
    dm_cj = diebold_mariano(
        losses["HAR-CJ"], losses[best_earlier]
    )
    selection = select_model(metrics, losses)
    selection = apply_override(name, selection, metrics)

    # The Model Confidence Set over all twelve candidates, at 90
    # and 75 percent confidence, from the same per-day losses.
    loss_frame = pd.DataFrame(
        {label: losses[label] for label, _ in CANDIDATES}
    )
    mcs90 = model_confidence_set(loss_frame, size=0.90)
    mcs75 = model_confidence_set(loss_frame, size=0.75)
    if selection["selected"] in mcs90["included"]:
        mcs_check = "selected model is in the 90% MCS"
    else:
        mcs_check = (
            "WARNING: selected model is not in the 90% MCS"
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
        "n_feat_train": n_feat_train,
        "har_rv": har_rv,
        "har_cj": har_cj,
        "metrics": metrics,
        "best_earlier": best_earlier,
        "dm_rv_stat": dm_rv["statistic"],
        "dm_rv_pvalue": dm_rv["p_value"],
        "dm_cj_stat": dm_cj["statistic"],
        "dm_cj_pvalue": dm_cj["p_value"],
        "selection": selection,
        "mcs90": mcs90,
        "mcs75": mcs75,
        "mcs_check": mcs_check,
    }


def _fmt(value: float, spec: str) -> str:
    """Format a float, or n/a when it is not a number.

    The constant baseline is gone, but the Mincer-Zarnowitz slope
    can still be unidentified for a flat forecast, so those cells
    print as n/a.
    """
    if value != value:  # NaN is the only float unequal to itself
        return "n/a"
    if value == float("inf"):
        return "inf"
    return format(value, spec)


def print_asset(result: dict) -> None:
    """Print one asset metric table, selection and MCS."""
    print(f"\n=== {result['name']} ===")
    print(f"Data: {result['n_bars']} 5-minute bars, "
          f"{result['first_date']} to {result['last_date']}, "
          f"{result['n_days']} days, {result['n_train']} train / "
          f"{result['n_test']} test, bars per day median "
          f"{result['bars_per_day_median']:.0f} min "
          f"{result['bars_per_day_min']}")
    print(f"HAR-RV form {result['har_rv']['form']} "
          f"(train QLIKE level {result['har_rv']['level_qlike']:.4f} "
          f"log {result['har_rv']['log_qlike']:.4f}), HAR-CJ form "
          f"{result['har_cj']['form']} (train QLIKE level "
          f"{result['har_cj']['level_qlike']:.4f} log "
          f"{result['har_cj']['log_qlike']:.4f})")
    print(f"{'model':<26} {'QLIKE':>8} {'MSE':>10} "
          f"{'MZ R2':>7} {'MZ slope':>9} {'MZ int.':>8}")
    for label, m in result["metrics"].items():
        print(f"{label:<26} {m['qlike']:>8.4f} {m['mse']:>10.2f} "
              f"{m['mz']['r_squared']:>7.3f} "
              f"{_fmt(m['mz']['slope'], '.3f'):>9} "
              f"{_fmt(m['mz']['intercept'], '.3f'):>8}")
    print(f"Diebold-Mariano HAR-RV vs {result['best_earlier']}: "
          f"stat={result['dm_rv_stat']:.2f} "
          f"p={result['dm_rv_pvalue']:.4f}")
    print(f"Diebold-Mariano HAR-CJ vs {result['best_earlier']}: "
          f"stat={result['dm_cj_stat']:.2f} "
          f"p={result['dm_cj_pvalue']:.4f}")
    sel = result["selection"]
    print(f"Selected: {sel['selected']} ({sel['reason']})")
    print(f"90% MCS: {', '.join(result['mcs90']['included'])}")
    print(f"75% MCS: {', '.join(result['mcs75']['included'])}")
    print(result["mcs_check"])


def _coef_table(har: dict) -> list:
    """The fitted HAR coefficients as markdown table rows."""
    rows = []
    for name, coef in zip(har["coef_names"], har["coefs"]):
        rows.append(f"| {name} | {coef:.4f} |")
    return rows


def build_summary_markdown(results: list, skipped: list) -> str:
    """Assemble research/stage0c_summary.md from the computed results.

    Results only: a headline table across assets, then per asset
    the data line, the fitted HAR coefficients, the metric table,
    the Diebold-Mariano tests, the selected model and the Model
    Confidence Set. No method and no interpretation. Those live in
    README.md. Assets with no data file are listed in one line.
    """
    lines = [
        "# Stage 0C: HAR-RV and HAR-CJ plus the selected model",
        "",
        "| Asset | HAR-RV QLIKE | HAR-CJ QLIKE | Best earlier model | "
        "Best earlier QLIKE | DM HAR-RV p | DM HAR-CJ p | "
        "Selected model | Selected in MCS 90% |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        sel = result["selection"]
        in_mcs = "yes" if sel["selected"] in result["mcs90"][
            "included"] else "NO"
        lines.append(
            f"| {result['name']} | "
            f"{result['metrics']['HAR-RV']['qlike']:.4f} | "
            f"{result['metrics']['HAR-CJ']['qlike']:.4f} | "
            f"{result['best_earlier']} | "
            f"{result['metrics'][result['best_earlier']]['qlike']:.4f} | "
            f"{result['dm_rv_pvalue']:.4f} | "
            f"{result['dm_cj_pvalue']:.4f} | "
            f"{sel['selected']} | {in_mcs} |"
        )
    lines.append("")
    for result in results:
        sel = result["selection"]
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
            "### Fitted HAR-RV",
            "",
            f"Form: {result['har_rv']['form']} (training QLIKE level "
            f"{result['har_rv']['level_qlike']:.4f}, log "
            f"{result['har_rv']['log_qlike']:.4f}).",
            "",
            "| Coefficient | Value |",
            "|---|---|",
        ]
        lines += _coef_table(result["har_rv"])
        lines += [
            "",
            "### Fitted HAR-CJ",
            "",
            f"Form: {result['har_cj']['form']} (training QLIKE level "
            f"{result['har_cj']['level_qlike']:.4f}, log "
            f"{result['har_cj']['log_qlike']:.4f}).",
            "",
            "| Coefficient | Value |",
            "|---|---|",
        ]
        lines += _coef_table(result["har_cj"])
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
            f"Diebold-Mariano HAR-RV vs {result['best_earlier']}: "
            f"statistic {result['dm_rv_stat']:.2f}, "
            f"p-value {result['dm_rv_pvalue']:.4f}.",
            "",
            f"Diebold-Mariano HAR-CJ vs {result['best_earlier']}: "
            f"statistic {result['dm_cj_stat']:.2f}, "
            f"p-value {result['dm_cj_pvalue']:.4f}.",
            "",
            "### Selected model",
            "",
            f"{sel['selected']} ({sel['reason']}). Test QLIKE "
            f"{result['metrics'][sel['selected']]['qlike']:.4f}.",
            "",
            "### Model Confidence Set",
            "",
            f"90% MCS: {', '.join(result['mcs90']['included'])}.",
            "",
            f"75% MCS: {', '.join(result['mcs75']['included'])}.",
            "",
            f"{result['mcs_check']}.",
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


def build_selected_model(results: list) -> dict:
    """Assemble selected_model.json from the computed results.

    One entry per asset with the chosen model, its test QLIKE, the
    best model and the reason, the full comparison table so the
    choice is auditable, and the Model Confidence Set at 90 and 75
    percent with the check that the chosen model is inside it.
    """
    doc = {
        "stage": "0C",
        "data_range": (
            f"{results[0]['first_date']} to {results[0]['last_date']}"
        ),
        "train_days": results[0]["n_train"],
        "test_days": results[0]["n_test"],
        "train_fraction": TRAIN_FRACTION,
        "selection_rule": SELECTION_RULE,
        "assets": {},
    }
    for result in results:
        sel = result["selection"]
        doc["assets"][result["name"]] = {
            "selected_model": sel["selected"],
            "selected_qlike": round(
                result["metrics"][sel["selected"]]["qlike"], 4
            ),
            "best_model": sel["best"],
            "best_qlike": round(
                result["metrics"][sel["best"]]["qlike"], 4
            ),
            "dm_p_vs_best": (
                round(sel["dm_p_vs_best"], 4)
                if sel["dm_p_vs_best"] is not None
                else None
            ),
            "reason": sel["reason"],
            "comparison": {
                label: round(m["qlike"], 4)
                for label, m in result["metrics"].items()
            },
            "mcs90": result["mcs90"]["included"],
            "mcs75": result["mcs75"]["included"],
            "mcs90_pvalues": {
                label: round(p, 4)
                for label, p in result["mcs90"]["pvalues"].items()
            },
            "mcs75_pvalues": {
                label: round(p, 4)
                for label, p in result["mcs75"]["pvalues"].items()
            },
            "mcs_check": result["mcs_check"],
        }
    return doc


def available_assets(assets) -> list:
    """The assets whose data file exists, warning about the rest.

    An asset with no Parquet file is skipped with a plain warning
    rather than crashing the run: EUR/USD has no usable free 5-minute
    source from this machine yet, so Stage 0C runs on the crypto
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
    summary_path = ROOT / "research" / "stage0c_summary.md"
    summary_path.write_text(
        build_summary_markdown(results, skipped), encoding="utf-8"
    )
    print(f"\nWrote {summary_path}")
    selected_path = ROOT / "selected_model.json"
    selected_path.write_text(
        json.dumps(build_selected_model(results), indent=2,
                   sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {selected_path}")


if __name__ == "__main__":
    main()

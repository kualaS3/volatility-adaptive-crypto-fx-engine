# Stage 0B: asymmetric and fat-tailed GARCH plus VaR backtesting

## What it is

Stage 0B tests the two things Stage 0A left open. First, whether volatility reacts more to bad news than good news, and whether fat-tailed errors fit crypto returns better than normal errors. Second, whether the forecasts are good enough to set risk limits, which I test by backtesting one-day Value at Risk at 95 and 99 percent. It runs on the same five assets, the same data and the same 845 train and 212 test days as Stage 0A, so the numbers are directly comparable.

## The method

Eight models per asset. GJR-GARCH adds a term that only fires on negative shocks, so downside moves raise variance more than upside moves of the same size. EGARCH models log variance instead, so the asymmetry comes through the sign of the standardised shock and no positivity constraint is needed. Each of the three variance models, plain GARCH, GJR-GARCH and EGARCH, is fitted with normal, Student-t and skew-t errors, which gives eight combinations: plain GARCH only with the two fat-tailed errors, since its normal version is the Stage 0A baseline. Every model refits every 20 test days on an expanding window, and between refits the forecast steps daily through the observed returns with the model own recursion, so there is no lookahead and no flat forecast between refits. The baselines are recomputed here rather than copied from Stage 0A: GARCH normal and EWMA on the same split, plus a constant variance baseline. One small correction is baked in. The Stage 0A recursion stepped through raw returns, while the model itself steps through residuals, so the recomputed GARCH normal QLIKE differs from the Stage 0A summary in the third decimal at most.

VaR comes from the fitted forecast distribution. The 95 percent VaR is the fitted mean plus the forecast standard deviation times the 5 percent quantile of the fitted errors, and the 99 percent VaR uses the 1 percent quantile. Normal errors use the normal quantile. Student-t rescales by the fitted degrees of freedom, and skew-t uses the arch quantile with the fitted shape parameters. A violation is a realised return below the VaR. Over 212 test days the expected count is 10.6 at 95 percent and 2.1 at 99 percent. Kupiec tests whether the count matches the expected rate, and Christoffersen adds a test of whether violations cluster in time.

## What it found

| Asset | Best Stage 0B model | QLIKE | GARCH(1,1)-normal QLIKE | EWMA QLIKE | DM p-value |
|---|---|---|---|---|---|
| BTC | GJR-GARCH(1,1)-normal | 0.2680 | 0.2788 | 0.2838 | 0.104 |
| ETH | GJR-GARCH(1,1)-normal | 0.3621 | 0.3777 | 0.3355 | 0.0003 |
| BNB | GJR-GARCH(1,1)-normal | 0.2560 | 0.2552 | 0.3121 | 0.361 |
| XRP | GJR-GARCH(1,1)-normal | 0.2422 | 0.2429 | 0.3131 | 0.841 |
| SOL | EGARCH(1,1)-normal | 0.2635 | 0.2845 | 0.2684 | 0.111 |

Asymmetry helps on three assets and is neutral on two. GJR normal wins QLIKE on BTC, ETH and XRP, and EGARCH normal wins on SOL, while on BNB the Stage 0A GARCH normal is still the best by a hair, 0.2552 against 0.2560. Only ETH is significant: the Diebold-Mariano p-value is 0.0003, and ETH is also the asset with the strongest asymmetry, with a GJR gamma of 0.21 on the t fit. The fitted gamma is positive on every asset except XRP, where the GJR t fit finds a slightly negative gamma, meaning upside shocks raised variance a little more than downside shocks on the training window. That is the one result I do not have a clean story for yet.

Fat tails are the surprise. The fitted degrees of freedom are between 3.1 on XRP and 7.0 on SOL, so the returns are clearly fat-tailed, and every fat-tailed model wins on AIC and BIC, which reward the better in-sample likelihood. But out of sample on QLIKE, every t and skew-t version is worse than its normal sibling on all five assets, sometimes by a lot: on XRP, GJR with t errors scores 0.3059 against 0.2422 for GJR with normal errors. The fat-tailed fits react less to shocks, with smaller alpha and higher beta, and on this quiet test window that under-reaction costs more than the tail modelling saves. Skewness adds almost nothing: the fitted lambda is near zero on every asset, so skew-t is t with an extra parameter that buys nothing. The lesson is that a better likelihood is not a better forecast, and the two criteria disagree on every asset here.

| Asset | Best Stage 0B model | VaR95 viol | Kupiec p (95%) | Christoffersen p (95%) | VaR99 viol | Kupiec p (99%) |
|---|---|---|---|---|---|---|
| BTC | GJR-GARCH(1,1)-normal | 9 | 0.605 | 0.117 | 3 | 0.568 |
| ETH | GJR-GARCH(1,1)-normal | 5 | 0.050 | 0.130 | 4 | 0.248 |
| BNB | GJR-GARCH(1,1)-normal | 9 | 0.605 | 0.117 | 4 | 0.248 |
| XRP | GJR-GARCH(1,1)-normal | 8 | 0.393 | 0.506 | 5 | 0.091 |
| SOL | EGARCH(1,1)-normal | 6 | 0.116 | 0.243 | 3 | 0.568 |

The VaR coverage is mostly fine. At 95 percent, every GARCH-family model passes the Kupiec test on every asset, with counts between 5 and 13 against 10.6 expected, though the ETH GJR normal count of 5 is right on the line at p 0.050. The two rejections are the constant baseline on SOL, with 3 violations and a p-value of 0.005, and on XRP, with 4 violations and a p-value of 0.018: a flat variance forecast sets a VaR that is too wide in quiet times and too narrow in hot times. At 99 percent the tests have almost no power with only 2.1 expected violations, but the t models on ETH record zero violations, which Kupiec rejects at p 0.039. The clustering failures are on BTC, where the GARCH t and skew-t models pass Kupiec but fail Christoffersen at 95 percent, with p-values of 0.007 and 0.012, so their violations arrive in clusters even though the count is right, and on the constant baseline on SOL. The full per-asset numbers live in research/stage0b_summary.md.

## Charts

The four charts below are generated from the same pipeline run as the tables above, by scripts/plot_results.py, so they show the same numbers. The first shows the QLIKE change against the GARCH normal baseline in percent, where negative is better: the blue and green bars sit just below zero on most assets, while the orange bars sit above it, which is the asymmetry gain and the fat-tail cost in one picture.

![QLIKE change against the GARCH normal baseline](research/plots/qlike_change.png)

The second plots AIC on the training set against QLIKE on the test set, one point per model and asset, coloured by error distribution and with AIC measured against the best AIC for that asset. The orange and green points cluster at the left, the best likelihoods, and sit higher on QLIKE than the blue points to their right, which is the tension in the results: a better likelihood is not a better forecast.

![AIC against QLIKE](research/plots/aic_vs_qlike.png)

The third shows the VaR violations of the best QLIKE model per asset against the expected count, 10.6 at 95 percent and 2.1 at 99 percent over 212 test days. The counts sit at or below the line at 95 percent and above it at 99 percent, which is the coverage picture in one glance.

![VaR violations against expected](research/plots/var_violations.png)

The fourth is the ETH test window, the one asset where the asymmetry edge is significant, with realised variance in grey and the GJR normal and GARCH normal forecasts over it on a log scale. Both forecasts track the level and react to the same spikes, and the GJR line sits a little lower on the big moves, which is the asymmetry at work.

![ETH realised variance and forecasts](research/plots/eth_forecasts.png)

The last chart is not results, it is the three skew shapes for reference: a symmetric bell, a left-tailed bell and a right-tailed bell, all with the same mean and variance. Our fitted returns sit on the middle curve, since the fitted skew is near zero on every asset, while the options market prices the left-tailed one, as the risk reversal numbers in Stage -1 show.

![The three skew shapes](research/plots/skew_shapes.png)

## Limitations

The test window is the same single quiet 7-month stretch as Stage 0A, and only the ETH result is significant, so the asymmetry edge is suggestive rather than proven. Eight models on five assets is forty chances for a lucky win, and the DM p-values are not corrected for that. The 99 percent VaR tests are nearly powerless with two expected violations, so a pass there means little. The VaR uses the fitted distribution, so a misestimated nu or lambda moves the VaR directly. The diagnostics still show leftover structure on BTC for the t fits and borderline on SOL for most models, so none of these models has fully captured the dynamics. EUR/USD has no data yet, so Stage 0B runs crypto-only like Stage 0A. The next step is Stage 0C, HAR-RV and HAR-CJ, which tests whether the intraday structure the GARCH family misses is where the remaining edge sits.

## How to run it

Run from stage-0b. The data files are reused from stage-0a, so there is nothing to fetch.

```
pip install -e .
python -m research.stage0b               # fits, forecasts, scores, backtests VaR, writes the summary
python scripts/plot_results.py           # regenerates the charts in research/plots/
python -m pytest tests/                 # 18 tests
```

# Stage 0A: EWMA vs GARCH(1,1) on daily realized variance

| Asset | QLIKE GARCH | QLIKE EWMA | QLIKE Constant | DM p-value |
|---|---|---|---|---|
| BTC | 0.2796 | 0.2838 | 0.4415 | 0.871 |
| ETH | 0.3777 | 0.3355 | 0.4727 | 0.522 |
| BNB | 0.2541 | 0.3121 | 0.4468 | 0.231 |
| XRP | 0.2431 | 0.3131 | 0.5754 | 0.281 |
| SOL | 0.2845 | 0.2684 | 0.4641 | 0.774 |

## BTC

Data: 304445 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted GARCH(1,1)

| Parameter | Value |
|---|---|
| mu | 0.1058 |
| omega | 0.4848 |
| alpha | 0.1057 |
| beta | 0.8221 |
| persistence (alpha + beta) | 0.9279 |
| half-life (days) | 9.3 |
| unconditional daily vol (%) | 2.59 |
| annualised vol (%) | 49.5 |

### Diagnostics on the in-sample fit

Ljung-Box on squared standardised residuals, lag 10: statistic 12.52, p-value 0.2515. ARCH-LM on standardised residuals, lag 10: statistic 11.76, p-value 0.3015.

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1) | 0.2796 | 14.48 | 0.274 | 1.195 | -1.557 |
| Constant | 0.4415 | 23.96 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.2838 | 15.64 | 0.213 | 1.325 | -0.805 |

Diebold-Mariano GARCH vs EWMA (0.94): statistic -0.16, p-value 0.8707.

## ETH

Data: 304437 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted GARCH(1,1)

| Parameter | Value |
|---|---|
| mu | 0.0940 |
| omega | 5.2131 |
| alpha | 0.1014 |
| beta | 0.5112 |
| persistence (alpha + beta) | 0.6127 |
| half-life (days) | 1.4 |
| unconditional daily vol (%) | 3.67 |
| annualised vol (%) | 70.1 |

### Diagnostics on the in-sample fit

Ljung-Box on squared standardised residuals, lag 10: statistic 4.12, p-value 0.9418. ARCH-LM on standardised residuals, lag 10: statistic 3.96, p-value 0.9491.

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1) | 0.3777 | 57.63 | 0.155 | 0.924 | -3.151 |
| Constant | 0.4727 | 83.36 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.3355 | 44.89 | 0.115 | 0.647 | 2.833 |

Diebold-Mariano GARCH vs EWMA (0.94): statistic 0.64, p-value 0.5223.

## BNB

Data: 304514 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 180.

### Fitted GARCH(1,1)

| Parameter | Value |
|---|---|
| mu | 0.1061 |
| omega | 0.6120 |
| alpha | 0.1256 |
| beta | 0.8004 |
| persistence (alpha + beta) | 0.9260 |
| half-life (days) | 9.0 |
| unconditional daily vol (%) | 2.88 |
| annualised vol (%) | 54.9 |

### Diagnostics on the in-sample fit

Ljung-Box on squared standardised residuals, lag 10: statistic 15.40, p-value 0.1183. ARCH-LM on standardised residuals, lag 10: statistic 14.19, p-value 0.1643.

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1) | 0.2541 | 20.12 | 0.374 | 1.171 | -1.609 |
| Constant | 0.4468 | 38.99 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.3121 | 24.49 | 0.243 | 1.139 | 0.285 |

Diebold-Mariano GARCH vs EWMA (0.94): statistic -1.20, p-value 0.2314.

## XRP

Data: 304426 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted GARCH(1,1)

| Parameter | Value |
|---|---|
| mu | 0.0133 |
| omega | 1.1922 |
| alpha | 0.2009 |
| beta | 0.7580 |
| persistence (alpha + beta) | 0.9588 |
| half-life (days) | 16.5 |
| unconditional daily vol (%) | 5.38 |
| annualised vol (%) | 102.8 |

### Diagnostics on the in-sample fit

Ljung-Box on squared standardised residuals, lag 10: statistic 8.59, p-value 0.5710. ARCH-LM on standardised residuals, lag 10: statistic 8.58, p-value 0.5728.

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1) | 0.2431 | 141.06 | 0.560 | 1.310 | -4.919 |
| Constant | 0.5754 | 346.78 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.3131 | 238.44 | 0.232 | 1.409 | -1.359 |

Diebold-Mariano GARCH vs EWMA (0.94): statistic -1.08, p-value 0.2810.

## SOL

Data: 304426 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted GARCH(1,1)

| Parameter | Value |
|---|---|
| mu | 0.0454 |
| omega | 3.0756 |
| alpha | 0.1026 |
| beta | 0.7310 |
| persistence (alpha + beta) | 0.8336 |
| half-life (days) | 3.8 |
| unconditional daily vol (%) | 4.30 |
| annualised vol (%) | 82.1 |

### Diagnostics on the in-sample fit

Ljung-Box on squared standardised residuals, lag 10: statistic 18.14, p-value 0.0526. ARCH-LM on standardised residuals, lag 10: statistic 18.14, p-value 0.0527.

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1) | 0.2845 | 75.01 | 0.261 | 1.495 | -9.626 |
| Constant | 0.4641 | 157.44 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.2684 | 76.68 | 0.154 | 1.126 | 0.914 |

Diebold-Mariano GARCH vs EWMA (0.94): statistic 0.29, p-value 0.7739.

## Skipped

No data file: EUR/USD.

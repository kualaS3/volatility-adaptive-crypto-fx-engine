# Stage 0B: asymmetric and fat-tailed GARCH plus VaR backtesting

| Asset | Best Stage 0B model | QLIKE | GARCH(1,1)-normal QLIKE | EWMA QLIKE | Best AIC model | Best BIC model | VaR95 viol (best QLIKE) | VaR99 viol (best QLIKE) |
|---|---|---|---|---|---|---|---|---|
| BTC | GJR-GARCH(1,1)-normal | 0.2680 | 0.2788 | 0.2838 | GJR-GARCH(1,1)-t | GARCH(1,1)-t | 9 | 3 |
| ETH | GJR-GARCH(1,1)-normal | 0.3621 | 0.3777 | 0.3355 | GJR-GARCH(1,1)-t | GJR-GARCH(1,1)-t | 5 | 4 |
| BNB | GJR-GARCH(1,1)-normal | 0.2560 | 0.2552 | 0.3121 | GARCH(1,1)-t | GARCH(1,1)-t | 9 | 4 |
| XRP | GJR-GARCH(1,1)-normal | 0.2422 | 0.2429 | 0.3131 | EGARCH(1,1)-t | GARCH(1,1)-t | 8 | 5 |
| SOL | EGARCH(1,1)-normal | 0.2635 | 0.2845 | 0.2684 | GJR-GARCH(1,1)-t | GARCH(1,1)-t | 6 | 3 |

## BTC

Data: 304445 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted models on the training set

| Model | mu | omega | alpha | gamma | beta | shape | persistence | half-life (days) | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.0634 | 0.2472 | 0.0618 | n/a | 0.9086 | nu=3.88 | 0.9704 | 23.1 | 3862.1 | 3885.8 |
| GARCH(1,1)-skewt | 0.0888 | 0.2524 | 0.0626 | n/a | 0.9074 | eta=3.88, lambda=0.025 | 0.9699 | 22.7 | 3863.7 | 3892.2 |
| GJR-GARCH(1,1)-normal | 0.0658 | 0.4840 | 0.0623 | 0.0812 | 0.8252 | n/a | 0.9281 | 9.3 | 3923.3 | 3947.0 |
| GJR-GARCH(1,1)-t | 0.0442 | 0.3429 | 0.0315 | 0.0916 | 0.8830 | nu=3.93 | 0.9603 | 17.1 | 3857.5 | 3886.0 |
| GJR-GARCH(1,1)-skewt | 0.0655 | 0.3439 | 0.0316 | 0.0910 | 0.8826 | eta=3.94, lambda=0.022 | 0.9596 | 16.8 | 3859.3 | 3892.4 |
| EGARCH(1,1)-normal | 0.0689 | 0.1818 | 0.2333 | -0.0588 | 0.9068 | n/a | 0.9068 | 7.1 | 3922.0 | 3945.7 |
| EGARCH(1,1)-t | 0.0340 | 0.1667 | 0.1785 | -0.0871 | 0.9214 | nu=3.96 | 0.9214 | 8.5 | 3858.4 | 3886.8 |
| EGARCH(1,1)-skewt | 0.0618 | 0.1641 | 0.1783 | -0.0855 | 0.9222 | eta=3.96, lambda=0.024 | 0.9222 | 8.6 | 3860.1 | 3893.3 |

### Diagnostics on the in-sample fits

| Model | LB stat | LB p-value | ARCH stat | ARCH p-value |
|---|---|---|---|---|
| GARCH(1,1)-t | 21.45 | 0.0181 | 20.51 | 0.0247 |
| GARCH(1,1)-skewt | 21.45 | 0.0182 | 20.49 | 0.0250 |
| GJR-GARCH(1,1)-normal | 16.17 | 0.0948 | 14.88 | 0.1366 |
| GJR-GARCH(1,1)-t | 24.59 | 0.0062 | 23.16 | 0.0102 |
| GJR-GARCH(1,1)-skewt | 24.57 | 0.0062 | 23.10 | 0.0104 |
| EGARCH(1,1)-normal | 16.33 | 0.0906 | 14.76 | 0.1410 |
| EGARCH(1,1)-t | 24.40 | 0.0066 | 22.50 | 0.0128 |
| EGARCH(1,1)-skewt | 24.24 | 0.0070 | 22.31 | 0.0136 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.3060 | 15.66 | 0.254 | 1.520 | -3.552 |
| GARCH(1,1)-skewt | 0.3057 | 15.61 | 0.259 | 1.532 | -3.632 |
| GJR-GARCH(1,1)-normal | 0.2680 | 12.39 | 0.416 | 1.414 | -2.757 |
| GJR-GARCH(1,1)-t | 0.2869 | 12.69 | 0.444 | 1.494 | -3.683 |
| GJR-GARCH(1,1)-skewt | 0.2869 | 12.68 | 0.444 | 1.495 | -3.687 |
| EGARCH(1,1)-normal | 0.2727 | 12.62 | 0.411 | 1.462 | -3.036 |
| EGARCH(1,1)-t | 0.3011 | 13.01 | 0.442 | 1.438 | -3.658 |
| EGARCH(1,1)-skewt | 0.3007 | 13.00 | 0.442 | 1.440 | -3.658 |
| GARCH(1,1)-normal | 0.2788 | 14.32 | 0.285 | 1.222 | -1.704 |
| Constant | 0.4415 | 23.96 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.2838 | 15.64 | 0.213 | 1.325 | -0.805 |

Diebold-Mariano GJR-GARCH(1,1)-normal vs GARCH(1,1)-normal: statistic -1.63, p-value 0.1040.

### VaR backtest

Expected violations over 212 test days: 10.6 at 95 percent, 2.1 at 99 percent.

| Model | VaR95 viol | VaR95 rate | Kupiec p (95%) | Christoffersen p (95%) | VaR99 viol | VaR99 rate | Kupiec p (99%) | Christoffersen p (99%) |
|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 12 | 0.057 | 0.6654 | 0.0070 | 1 | 0.005 | 0.3887 | 0.6864 |
| GARCH(1,1)-skewt | 13 | 0.061 | 0.4644 | 0.0116 | 1 | 0.005 | 0.3887 | 0.6864 |
| GJR-GARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.1165 | 3 | 0.014 | 0.5675 | 0.8133 |
| GJR-GARCH(1,1)-t | 9 | 0.042 | 0.6051 | 0.1165 | 1 | 0.005 | 0.3887 | 0.6864 |
| GJR-GARCH(1,1)-skewt | 9 | 0.042 | 0.6051 | 0.1165 | 1 | 0.005 | 0.3887 | 0.6864 |
| EGARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.1165 | 3 | 0.014 | 0.5675 | 0.8133 |
| EGARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.3953 | 1 | 0.005 | 0.3887 | 0.6864 |
| EGARCH(1,1)-skewt | 9 | 0.042 | 0.6051 | 0.5939 | 1 | 0.005 | 0.3887 | 0.6864 |
| GARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.1165 | 3 | 0.014 | 0.5675 | 0.8133 |
| Constant | 7 | 0.033 | 0.2278 | 0.2205 | 2 | 0.009 | 0.9334 | 0.9776 |
| EWMA (0.94) | 14 | 0.066 | 0.3061 | 0.0165 | 4 | 0.019 | 0.2478 | 0.4746 |

## ETH

Data: 304437 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted models on the training set

| Model | mu | omega | alpha | gamma | beta | shape | persistence | half-life (days) | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.0306 | 5.7378 | 0.1518 | n/a | 0.4920 | nu=3.50 | 0.6437 | 1.6 | 4473.0 | 4496.7 |
| GARCH(1,1)-skewt | 0.0301 | 5.7369 | 0.1517 | n/a | 0.4921 | eta=3.50, lambda=0.000 | 0.6438 | 1.6 | 4475.0 | 4503.4 |
| GJR-GARCH(1,1)-normal | 0.0395 | 4.0686 | 0.0289 | 0.1442 | 0.5976 | n/a | 0.6986 | 1.9 | 4570.9 | 4594.6 |
| GJR-GARCH(1,1)-t | -0.0034 | 5.2346 | 0.0548 | 0.2148 | 0.5129 | nu=3.60 | 0.6751 | 1.8 | 4468.0 | 4496.5 |
| GJR-GARCH(1,1)-skewt | -0.0090 | 5.2359 | 0.0547 | 0.2148 | 0.5133 | eta=3.60, lambda=-0.003 | 0.6754 | 1.8 | 4470.0 | 4503.2 |
| EGARCH(1,1)-normal | 0.0787 | 0.8113 | 0.1654 | -0.1246 | 0.6879 | n/a | 0.6879 | 1.9 | 4573.1 | 4596.8 |
| EGARCH(1,1)-t | 0.0033 | 1.6308 | 0.3384 | -0.1618 | 0.4022 | nu=3.62 | 0.4022 | 0.8 | 4470.5 | 4498.9 |
| EGARCH(1,1)-skewt | 0.0043 | 1.6305 | 0.3384 | -0.1617 | 0.4023 | eta=3.62, lambda=0.001 | 0.4023 | 0.8 | 4472.5 | 4505.7 |

### Diagnostics on the in-sample fits

| Model | LB stat | LB p-value | ARCH stat | ARCH p-value |
|---|---|---|---|---|
| GARCH(1,1)-t | 3.92 | 0.9508 | 3.69 | 0.9602 |
| GARCH(1,1)-skewt | 3.92 | 0.9508 | 3.69 | 0.9602 |
| GJR-GARCH(1,1)-normal | 4.87 | 0.8995 | 4.49 | 0.9224 |
| GJR-GARCH(1,1)-t | 4.55 | 0.9190 | 4.09 | 0.9432 |
| GJR-GARCH(1,1)-skewt | 4.55 | 0.9190 | 4.09 | 0.9431 |
| EGARCH(1,1)-normal | 7.17 | 0.7096 | 6.80 | 0.7445 |
| EGARCH(1,1)-t | 4.90 | 0.8977 | 4.60 | 0.9162 |
| EGARCH(1,1)-skewt | 4.90 | 0.8977 | 4.60 | 0.9162 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.4115 | 73.39 | 0.173 | 0.640 | -0.772 |
| GARCH(1,1)-skewt | 0.4114 | 73.36 | 0.173 | 0.640 | -0.773 |
| GJR-GARCH(1,1)-normal | 0.3621 | 51.52 | 0.258 | 1.197 | -6.145 |
| GJR-GARCH(1,1)-t | 0.3915 | 63.56 | 0.264 | 0.805 | -2.686 |
| GJR-GARCH(1,1)-skewt | 0.3918 | 63.65 | 0.265 | 0.805 | -2.697 |
| EGARCH(1,1)-normal | 0.3730 | 53.89 | 0.227 | 1.250 | -6.868 |
| EGARCH(1,1)-t | 0.3927 | 63.41 | 0.253 | 0.833 | -3.007 |
| EGARCH(1,1)-skewt | 0.3927 | 63.42 | 0.253 | 0.833 | -3.005 |
| GARCH(1,1)-normal | 0.3777 | 57.52 | 0.158 | 0.937 | -3.310 |
| Constant | 0.4727 | 83.36 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.3355 | 44.89 | 0.115 | 0.647 | 2.833 |

Diebold-Mariano GJR-GARCH(1,1)-normal vs GARCH(1,1)-normal: statistic -3.62, p-value 0.0003.

### VaR backtest

Expected violations over 212 test days: 10.6 at 95 percent, 2.1 at 99 percent.

| Model | VaR95 viol | VaR95 rate | Kupiec p (95%) | Christoffersen p (95%) | VaR99 viol | VaR99 rate | Kupiec p (99%) | Christoffersen p (99%) |
|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.5062 | 1 | 0.005 | 0.3887 | 0.6864 |
| GARCH(1,1)-skewt | 8 | 0.038 | 0.3926 | 0.5062 | 1 | 0.005 | 0.3887 | 0.6864 |
| GJR-GARCH(1,1)-normal | 5 | 0.024 | 0.0500 | 0.1298 | 4 | 0.019 | 0.2478 | 0.4746 |
| GJR-GARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.5062 | 0 | 0.000 | 0.0390 | 0.1188 |
| GJR-GARCH(1,1)-skewt | 8 | 0.038 | 0.3926 | 0.5062 | 0 | 0.000 | 0.0390 | 0.1188 |
| EGARCH(1,1)-normal | 5 | 0.024 | 0.0500 | 0.1298 | 4 | 0.019 | 0.2478 | 0.4746 |
| EGARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.5062 | 0 | 0.000 | 0.0390 | 0.1188 |
| EGARCH(1,1)-skewt | 8 | 0.038 | 0.3926 | 0.5062 | 0 | 0.000 | 0.0390 | 0.1188 |
| GARCH(1,1)-normal | 5 | 0.024 | 0.0500 | 0.1298 | 4 | 0.019 | 0.2478 | 0.4746 |
| Constant | 5 | 0.024 | 0.0500 | 0.1298 | 2 | 0.009 | 0.9334 | 0.9776 |
| EWMA (0.94) | 12 | 0.057 | 0.6654 | 0.8460 | 6 | 0.028 | 0.0285 | 0.0762 |

## BNB

Data: 304514 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 180.

### Fitted models on the training set

| Model | mu | omega | alpha | gamma | beta | shape | persistence | half-life (days) | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.1166 | 0.7668 | 0.1200 | n/a | 0.7978 | nu=3.95 | 0.9179 | 8.1 | 3978.4 | 4002.1 |
| GARCH(1,1)-skewt | 0.0946 | 0.7721 | 0.1200 | n/a | 0.7973 | eta=3.94, lambda=-0.023 | 0.9173 | 8.0 | 3980.1 | 4008.6 |
| GJR-GARCH(1,1)-normal | 0.0988 | 0.6205 | 0.1191 | 0.0143 | 0.7986 | n/a | 0.9248 | 8.9 | 4057.9 | 4081.6 |
| GJR-GARCH(1,1)-t | 0.1025 | 0.9128 | 0.1039 | 0.0550 | 0.7702 | nu=3.94 | 0.9016 | 6.7 | 3979.6 | 4008.0 |
| GJR-GARCH(1,1)-skewt | 0.0735 | 0.9270 | 0.1019 | 0.0603 | 0.7688 | eta=3.92, lambda=-0.029 | 0.9008 | 6.6 | 3981.1 | 4014.3 |
| EGARCH(1,1)-normal | 0.1450 | 0.1606 | 0.2549 | -0.0049 | 0.9272 | n/a | 0.9272 | 9.2 | 4062.5 | 4086.2 |
| EGARCH(1,1)-t | 0.1107 | 0.2218 | 0.2574 | -0.0316 | 0.9038 | nu=3.90 | 0.9038 | 6.9 | 3982.4 | 4010.9 |
| EGARCH(1,1)-skewt | 0.0845 | 0.2255 | 0.2573 | -0.0345 | 0.9023 | eta=3.88, lambda=-0.023 | 0.9023 | 6.7 | 3984.2 | 4017.4 |

### Diagnostics on the in-sample fits

| Model | LB stat | LB p-value | ARCH stat | ARCH p-value |
|---|---|---|---|---|
| GARCH(1,1)-t | 17.13 | 0.0716 | 16.03 | 0.0987 |
| GARCH(1,1)-skewt | 16.99 | 0.0745 | 15.92 | 0.1019 |
| GJR-GARCH(1,1)-normal | 16.48 | 0.0867 | 15.21 | 0.1246 |
| GJR-GARCH(1,1)-t | 20.46 | 0.0252 | 19.64 | 0.0328 |
| GJR-GARCH(1,1)-skewt | 20.61 | 0.0240 | 19.85 | 0.0307 |
| EGARCH(1,1)-normal | 17.99 | 0.0551 | 16.85 | 0.0778 |
| EGARCH(1,1)-t | 21.78 | 0.0163 | 21.04 | 0.0208 |
| EGARCH(1,1)-skewt | 21.93 | 0.0155 | 21.23 | 0.0195 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.2671 | 20.93 | 0.367 | 1.145 | -1.910 |
| GARCH(1,1)-skewt | 0.2673 | 20.93 | 0.367 | 1.146 | -1.920 |
| GJR-GARCH(1,1)-normal | 0.2560 | 20.28 | 0.369 | 1.155 | -1.535 |
| GJR-GARCH(1,1)-t | 0.2709 | 21.22 | 0.360 | 1.138 | -1.913 |
| GJR-GARCH(1,1)-skewt | 0.2713 | 21.23 | 0.360 | 1.141 | -1.938 |
| EGARCH(1,1)-normal | 0.2568 | 21.04 | 0.339 | 1.167 | -1.413 |
| EGARCH(1,1)-t | 0.2687 | 21.97 | 0.323 | 1.109 | -1.557 |
| EGARCH(1,1)-skewt | 0.2689 | 21.97 | 0.324 | 1.111 | -1.570 |
| GARCH(1,1)-normal | 0.2552 | 20.14 | 0.373 | 1.163 | -1.579 |
| Constant | 0.4468 | 38.99 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.3121 | 24.49 | 0.243 | 1.139 | 0.285 |

Diebold-Mariano GJR-GARCH(1,1)-normal vs GARCH(1,1)-normal: statistic 0.91, p-value 0.3605.

### VaR backtest

Expected violations over 212 test days: 10.6 at 95 percent, 2.1 at 99 percent.

| Model | VaR95 viol | VaR95 rate | Kupiec p (95%) | Christoffersen p (95%) | VaR99 viol | VaR99 rate | Kupiec p (99%) | Christoffersen p (99%) |
|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 9 | 0.042 | 0.6051 | 0.1165 | 2 | 0.009 | 0.9334 | 0.9776 |
| GARCH(1,1)-skewt | 9 | 0.042 | 0.6051 | 0.1165 | 2 | 0.009 | 0.9334 | 0.9776 |
| GJR-GARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.1165 | 4 | 0.019 | 0.2478 | 0.4746 |
| GJR-GARCH(1,1)-t | 9 | 0.042 | 0.6051 | 0.1165 | 2 | 0.009 | 0.9334 | 0.9776 |
| GJR-GARCH(1,1)-skewt | 9 | 0.042 | 0.6051 | 0.1165 | 2 | 0.009 | 0.9334 | 0.9776 |
| EGARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.1165 | 4 | 0.019 | 0.2478 | 0.4746 |
| EGARCH(1,1)-t | 9 | 0.042 | 0.6051 | 0.1165 | 2 | 0.009 | 0.9334 | 0.9776 |
| EGARCH(1,1)-skewt | 9 | 0.042 | 0.6051 | 0.1165 | 2 | 0.009 | 0.9334 | 0.9776 |
| GARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.1165 | 4 | 0.019 | 0.2478 | 0.4746 |
| Constant | 5 | 0.024 | 0.0500 | 0.1298 | 3 | 0.014 | 0.5675 | 0.8133 |
| EWMA (0.94) | 12 | 0.057 | 0.6654 | 0.3360 | 4 | 0.019 | 0.2478 | 0.4746 |

## XRP

Data: 304426 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted models on the training set

| Model | mu | omega | alpha | gamma | beta | shape | persistence | half-life (days) | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | -0.1069 | 2.7103 | 0.2470 | n/a | 0.6726 | nu=3.08 | 0.9195 | 8.3 | 4517.0 | 4540.7 |
| GARCH(1,1)-skewt | -0.0303 | 2.7259 | 0.2405 | n/a | 0.6734 | eta=3.10, lambda=0.048 | 0.9139 | 7.7 | 4517.8 | 4546.3 |
| GJR-GARCH(1,1)-normal | -0.0454 | 1.1255 | 0.1731 | 0.0775 | 0.7567 | n/a | 0.9686 | 21.7 | 4682.0 | 4705.7 |
| GJR-GARCH(1,1)-t | -0.0972 | 2.8044 | 0.2713 | -0.0476 | 0.6641 | nu=3.10 | 0.9116 | 7.5 | 4518.8 | 4547.2 |
| GJR-GARCH(1,1)-skewt | -0.0153 | 2.8509 | 0.2704 | -0.0570 | 0.6632 | eta=3.11, lambda=0.050 | 0.9051 | 7.0 | 4519.5 | 4552.6 |
| EGARCH(1,1)-normal | -0.1078 | 0.2553 | 0.3760 | -0.0221 | 0.9191 | n/a | 0.9191 | 8.2 | 4671.6 | 4695.3 |
| EGARCH(1,1)-t | -0.1005 | 0.5194 | 0.4373 | 0.0244 | 0.8395 | nu=3.14 | 0.8395 | 4.0 | 4516.9 | 4545.3 |
| EGARCH(1,1)-skewt | -0.0129 | 0.5298 | 0.4339 | 0.0321 | 0.8352 | eta=3.16, lambda=0.054 | 0.8352 | 3.8 | 4517.3 | 4550.5 |

### Diagnostics on the in-sample fits

| Model | LB stat | LB p-value | ARCH stat | ARCH p-value |
|---|---|---|---|---|
| GARCH(1,1)-t | 8.76 | 0.5553 | 8.73 | 0.5580 |
| GARCH(1,1)-skewt | 9.08 | 0.5242 | 9.07 | 0.5259 |
| GJR-GARCH(1,1)-normal | 9.23 | 0.5101 | 9.26 | 0.5081 |
| GJR-GARCH(1,1)-t | 8.42 | 0.5880 | 8.36 | 0.5933 |
| GJR-GARCH(1,1)-skewt | 8.66 | 0.5646 | 8.61 | 0.5694 |
| EGARCH(1,1)-normal | 8.95 | 0.5366 | 9.05 | 0.5274 |
| EGARCH(1,1)-t | 9.97 | 0.4429 | 9.96 | 0.4441 |
| EGARCH(1,1)-skewt | 10.50 | 0.3981 | 10.48 | 0.3998 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.3065 | 146.46 | 0.579 | 1.328 | -8.013 |
| GARCH(1,1)-skewt | 0.3059 | 148.04 | 0.578 | 1.375 | -8.515 |
| GJR-GARCH(1,1)-normal | 0.2422 | 155.50 | 0.517 | 1.369 | -5.520 |
| GJR-GARCH(1,1)-t | 0.3059 | 140.28 | 0.593 | 1.291 | -7.383 |
| GJR-GARCH(1,1)-skewt | 0.3057 | 140.30 | 0.596 | 1.325 | -7.738 |
| EGARCH(1,1)-normal | 0.2465 | 164.35 | 0.510 | 1.538 | -7.096 |
| EGARCH(1,1)-t | 0.2962 | 146.79 | 0.589 | 1.448 | -9.054 |
| EGARCH(1,1)-skewt | 0.2949 | 145.39 | 0.598 | 1.478 | -9.324 |
| GARCH(1,1)-normal | 0.2429 | 140.57 | 0.562 | 1.309 | -4.898 |
| Constant | 0.5754 | 346.78 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.3131 | 238.44 | 0.232 | 1.409 | -1.359 |

Diebold-Mariano GJR-GARCH(1,1)-normal vs GARCH(1,1)-normal: statistic -0.20, p-value 0.8409.

### VaR backtest

Expected violations over 212 test days: 10.6 at 95 percent, 2.1 at 99 percent.

| Model | VaR95 viol | VaR95 rate | Kupiec p (95%) | Christoffersen p (95%) | VaR99 viol | VaR99 rate | Kupiec p (99%) | Christoffersen p (99%) |
|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.5062 | 1 | 0.005 | 0.3887 | 0.6864 |
| GARCH(1,1)-skewt | 9 | 0.042 | 0.6051 | 0.5858 | 1 | 0.005 | 0.3887 | 0.6864 |
| GJR-GARCH(1,1)-normal | 8 | 0.038 | 0.3926 | 0.5062 | 5 | 0.024 | 0.0908 | 0.2120 |
| GJR-GARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.5062 | 1 | 0.005 | 0.3887 | 0.6864 |
| GJR-GARCH(1,1)-skewt | 11 | 0.052 | 0.9003 | 0.5416 | 1 | 0.005 | 0.3887 | 0.6864 |
| EGARCH(1,1)-normal | 8 | 0.038 | 0.3926 | 0.5062 | 5 | 0.024 | 0.0908 | 0.2120 |
| EGARCH(1,1)-t | 8 | 0.038 | 0.3926 | 0.5062 | 1 | 0.005 | 0.3887 | 0.6864 |
| EGARCH(1,1)-skewt | 10 | 0.047 | 0.8487 | 0.5970 | 1 | 0.005 | 0.3887 | 0.6864 |
| GARCH(1,1)-normal | 9 | 0.042 | 0.6051 | 0.5858 | 5 | 0.024 | 0.0908 | 0.2120 |
| Constant | 4 | 0.019 | 0.0178 | 0.0558 | 2 | 0.009 | 0.9334 | 0.9776 |
| EWMA (0.94) | 12 | 0.057 | 0.6654 | 0.8460 | 6 | 0.028 | 0.0285 | 0.0762 |

## SOL

Data: 304426 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted models on the training set

| Model | mu | omega | alpha | gamma | beta | shape | persistence | half-life (days) | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.0011 | 3.0777 | 0.1009 | n/a | 0.7328 | nu=7.12 | 0.8337 | 3.8 | 4811.5 | 4835.2 |
| GARCH(1,1)-skewt | 0.0522 | 3.1453 | 0.1021 | n/a | 0.7291 | eta=6.98, lambda=0.059 | 0.8312 | 3.7 | 4812.0 | 4840.4 |
| GJR-GARCH(1,1)-normal | -0.0166 | 2.5109 | 0.0536 | 0.0892 | 0.7674 | n/a | 0.8657 | 4.8 | 4836.8 | 4860.5 |
| GJR-GARCH(1,1)-t | -0.0536 | 2.6974 | 0.0386 | 0.1167 | 0.7604 | nu=6.98 | 0.8573 | 4.5 | 4807.1 | 4835.6 |
| GJR-GARCH(1,1)-skewt | -0.0080 | 2.6997 | 0.0397 | 0.1136 | 0.7601 | eta=6.90, lambda=0.051 | 0.8565 | 4.5 | 4808.1 | 4841.2 |
| EGARCH(1,1)-normal | -0.0353 | 0.4336 | 0.2109 | -0.0601 | 0.8520 | n/a | 0.8520 | 4.3 | 4842.5 | 4866.2 |
| EGARCH(1,1)-t | -0.0727 | 0.4787 | 0.1973 | -0.0843 | 0.8367 | nu=6.81 | 0.8367 | 3.9 | 4811.1 | 4839.6 |
| EGARCH(1,1)-skewt | -0.0246 | 0.4825 | 0.1987 | -0.0827 | 0.8352 | eta=6.73, lambda=0.050 | 0.8352 | 3.8 | 4812.1 | 4845.2 |

### Diagnostics on the in-sample fits

| Model | LB stat | LB p-value | ARCH stat | ARCH p-value |
|---|---|---|---|---|
| GARCH(1,1)-t | 18.31 | 0.0500 | 18.31 | 0.0499 |
| GARCH(1,1)-skewt | 18.47 | 0.0476 | 18.45 | 0.0479 |
| GJR-GARCH(1,1)-normal | 16.33 | 0.0906 | 15.90 | 0.1025 |
| GJR-GARCH(1,1)-t | 16.57 | 0.0845 | 16.06 | 0.0979 |
| GJR-GARCH(1,1)-skewt | 16.72 | 0.0808 | 16.19 | 0.0943 |
| EGARCH(1,1)-normal | 19.50 | 0.0343 | 18.58 | 0.0459 |
| EGARCH(1,1)-t | 21.45 | 0.0182 | 20.27 | 0.0268 |
| EGARCH(1,1)-skewt | 21.62 | 0.0172 | 20.40 | 0.0256 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| GARCH(1,1)-t | 0.2783 | 73.96 | 0.245 | 1.336 | -7.200 |
| GARCH(1,1)-skewt | 0.2800 | 74.21 | 0.249 | 1.352 | -7.523 |
| GJR-GARCH(1,1)-normal | 0.2758 | 71.27 | 0.287 | 1.470 | -8.897 |
| GJR-GARCH(1,1)-t | 0.2783 | 71.89 | 0.271 | 1.313 | -6.935 |
| GJR-GARCH(1,1)-skewt | 0.2789 | 72.01 | 0.271 | 1.316 | -7.008 |
| EGARCH(1,1)-normal | 0.2635 | 71.48 | 0.242 | 1.201 | -4.981 |
| EGARCH(1,1)-t | 0.2678 | 71.97 | 0.240 | 1.116 | -4.034 |
| EGARCH(1,1)-skewt | 0.2682 | 72.00 | 0.242 | 1.117 | -4.099 |
| GARCH(1,1)-normal | 0.2845 | 74.96 | 0.263 | 1.509 | -9.815 |
| Constant | 0.4641 | 157.44 | 0.000 | n/a | n/a |
| EWMA (0.94) | 0.2684 | 76.68 | 0.154 | 1.126 | 0.914 |

Diebold-Mariano EGARCH(1,1)-normal vs GARCH(1,1)-normal: statistic -1.59, p-value 0.1112.

### VaR backtest

Expected violations over 212 test days: 10.6 at 95 percent, 2.1 at 99 percent.

| Model | VaR95 viol | VaR95 rate | Kupiec p (95%) | Christoffersen p (95%) | VaR99 viol | VaR99 rate | Kupiec p (99%) | Christoffersen p (99%) |
|---|---|---|---|---|---|---|---|---|
| GARCH(1,1)-t | 7 | 0.033 | 0.2278 | 0.3800 | 2 | 0.009 | 0.9334 | 0.9776 |
| GARCH(1,1)-skewt | 8 | 0.038 | 0.3926 | 0.5062 | 3 | 0.014 | 0.5675 | 0.8133 |
| GJR-GARCH(1,1)-normal | 7 | 0.033 | 0.2278 | 0.3800 | 3 | 0.014 | 0.5675 | 0.8133 |
| GJR-GARCH(1,1)-t | 7 | 0.033 | 0.2278 | 0.3800 | 2 | 0.009 | 0.9334 | 0.9776 |
| GJR-GARCH(1,1)-skewt | 7 | 0.033 | 0.2278 | 0.3800 | 3 | 0.014 | 0.5675 | 0.8133 |
| EGARCH(1,1)-normal | 6 | 0.028 | 0.1157 | 0.2434 | 3 | 0.014 | 0.5675 | 0.8133 |
| EGARCH(1,1)-t | 6 | 0.028 | 0.1157 | 0.2434 | 3 | 0.014 | 0.5675 | 0.8133 |
| EGARCH(1,1)-skewt | 8 | 0.038 | 0.3926 | 0.5062 | 3 | 0.014 | 0.5675 | 0.8133 |
| GARCH(1,1)-normal | 7 | 0.033 | 0.2278 | 0.3800 | 3 | 0.014 | 0.5675 | 0.8133 |
| Constant | 3 | 0.014 | 0.0049 | 0.0183 | 1 | 0.005 | 0.3887 | 0.6864 |
| EWMA (0.94) | 9 | 0.042 | 0.6051 | 0.5858 | 5 | 0.024 | 0.0908 | 0.2120 |

## Skipped

No data file: EUR/USD.

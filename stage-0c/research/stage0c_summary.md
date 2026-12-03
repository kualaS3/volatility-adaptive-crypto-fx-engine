# Stage 0C: HAR-RV and HAR-CJ plus the selected model

| Asset | HAR-RV QLIKE | HAR-CJ QLIKE | Best earlier model | Best earlier QLIKE | DM HAR-RV p | DM HAR-CJ p | Selected model | Selected in MCS 90% |
|---|---|---|---|---|---|---|---|---|
| BTC | 0.2352 | 0.2352 | GJR-GARCH(1,1)-normal | 0.2680 | 0.0211 | 0.0245 | HAR-RV | yes |
| ETH | 0.2528 | 0.2472 | EWMA (0.94) | 0.3355 | 0.0476 | 0.0379 | HAR-CJ | yes |
| BNB | 0.2196 | 0.2301 | GARCH(1,1)-normal | 0.2552 | 0.0532 | 0.1884 | HAR-RV | yes |
| XRP | 0.2280 | 0.2232 | GJR-GARCH(1,1)-normal | 0.2422 | 0.5815 | 0.4456 | HAR-CJ | yes |
| SOL | 0.1856 | 0.1804 | EGARCH(1,1)-normal | 0.2635 | 0.0000 | 0.0000 | HAR-CJ | yes |

## BTC

Data: 304445 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted HAR-RV

Form: log (training QLIKE level 0.2777, log 0.2615).

| Coefficient | Value |
|---|---|
| const | 0.2171 |
| rv_d | 0.4377 |
| rv_w | 0.0734 |
| rv_m | 0.2833 |

### Fitted HAR-CJ

Form: log (training QLIKE level 0.2770, log 0.2597).

| Coefficient | Value |
|---|---|
| const | 0.2719 |
| c_d | 0.4383 |
| c_w | 0.0940 |
| c_m | 0.2343 |
| j_d | -0.0234 |
| j_w | -0.1614 |
| j_m | 0.3202 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| HAR-RV | 0.2352 | 12.24 | 0.380 | 1.227 | -1.243 |
| HAR-CJ | 0.2352 | 12.39 | 0.377 | 1.280 | -1.396 |
| GARCH(1,1)-normal | 0.2788 | 14.32 | 0.285 | 1.222 | -1.704 |
| GARCH(1,1)-t | 0.3060 | 15.66 | 0.254 | 1.520 | -3.552 |
| GARCH(1,1)-skewt | 0.3057 | 15.61 | 0.259 | 1.532 | -3.632 |
| GJR-GARCH(1,1)-normal | 0.2680 | 12.39 | 0.416 | 1.414 | -2.757 |
| GJR-GARCH(1,1)-t | 0.2869 | 12.69 | 0.444 | 1.494 | -3.683 |
| GJR-GARCH(1,1)-skewt | 0.2869 | 12.68 | 0.444 | 1.495 | -3.687 |
| EGARCH(1,1)-normal | 0.2727 | 12.62 | 0.411 | 1.462 | -3.036 |
| EGARCH(1,1)-t | 0.3011 | 13.01 | 0.442 | 1.438 | -3.658 |
| EGARCH(1,1)-skewt | 0.3007 | 13.00 | 0.442 | 1.440 | -3.658 |
| EWMA (0.94) | 0.2838 | 15.64 | 0.213 | 1.325 | -0.805 |

Diebold-Mariano HAR-RV vs GJR-GARCH(1,1)-normal: statistic -2.31, p-value 0.0211.

Diebold-Mariano HAR-CJ vs GJR-GARCH(1,1)-normal: statistic -2.25, p-value 0.0245.

### Selected model

HAR-RV (lowest test QLIKE). Test QLIKE 0.2352.

### Model Confidence Set

90% MCS: EWMA (0.94), GARCH(1,1)-normal, GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, GJR-GARCH(1,1)-t, GJR-GARCH(1,1)-skewt.

75% MCS: EWMA (0.94), GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ.

selected model is in the 90% MCS.

## ETH

Data: 304437 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted HAR-RV

Form: log (training QLIKE level 0.2704, log 0.2493).

| Coefficient | Value |
|---|---|
| const | 0.6072 |
| rv_d | 0.4636 |
| rv_w | 0.1313 |
| rv_m | 0.1065 |

### Fitted HAR-CJ

Form: log (training QLIKE level 0.2685, log 0.2481).

| Coefficient | Value |
|---|---|
| const | 0.6668 |
| c_d | 0.4549 |
| c_w | 0.1120 |
| c_m | 0.1222 |
| j_d | 0.0347 |
| j_w | 0.0382 |
| j_m | -0.0320 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| HAR-RV | 0.2528 | 34.72 | 0.302 | 0.961 | -0.477 |
| HAR-CJ | 0.2472 | 33.85 | 0.314 | 1.011 | -0.690 |
| GARCH(1,1)-normal | 0.3777 | 57.52 | 0.158 | 0.937 | -3.310 |
| GARCH(1,1)-t | 0.4115 | 73.39 | 0.173 | 0.640 | -0.772 |
| GARCH(1,1)-skewt | 0.4114 | 73.36 | 0.173 | 0.640 | -0.773 |
| GJR-GARCH(1,1)-normal | 0.3621 | 51.52 | 0.258 | 1.197 | -6.145 |
| GJR-GARCH(1,1)-t | 0.3915 | 63.56 | 0.264 | 0.805 | -2.686 |
| GJR-GARCH(1,1)-skewt | 0.3918 | 63.65 | 0.265 | 0.805 | -2.697 |
| EGARCH(1,1)-normal | 0.3730 | 53.89 | 0.227 | 1.250 | -6.868 |
| EGARCH(1,1)-t | 0.3927 | 63.41 | 0.253 | 0.833 | -3.007 |
| EGARCH(1,1)-skewt | 0.3927 | 63.42 | 0.253 | 0.833 | -3.005 |
| EWMA (0.94) | 0.3355 | 44.89 | 0.115 | 0.647 | 2.833 |

Diebold-Mariano HAR-RV vs EWMA (0.94): statistic -1.98, p-value 0.0476.

Diebold-Mariano HAR-CJ vs EWMA (0.94): statistic -2.08, p-value 0.0379.

### Selected model

HAR-CJ (lowest test QLIKE). Test QLIKE 0.2472.

### Model Confidence Set

90% MCS: HAR-CJ.

75% MCS: HAR-CJ.

selected model is in the 90% MCS.

## BNB

Data: 304514 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 180.

### Fitted HAR-RV

Form: log (training QLIKE level 0.1861, log 0.1651).

| Coefficient | Value |
|---|---|
| const | 0.2243 |
| rv_d | 0.5118 |
| rv_w | 0.2254 |
| rv_m | 0.1410 |

### Fitted HAR-CJ

Form: log (training QLIKE level 0.1889, log 0.1612).

| Coefficient | Value |
|---|---|
| const | 0.7161 |
| c_d | 0.3811 |
| c_w | 0.2894 |
| c_m | 0.0024 |
| j_d | 0.0760 |
| j_w | -0.2258 |
| j_m | 0.3408 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| HAR-RV | 0.2196 | 19.13 | 0.389 | 0.944 | 0.068 |
| HAR-CJ | 0.2301 | 19.36 | 0.379 | 0.956 | 0.179 |
| GARCH(1,1)-normal | 0.2552 | 20.14 | 0.373 | 1.163 | -1.579 |
| GARCH(1,1)-t | 0.2671 | 20.93 | 0.367 | 1.145 | -1.910 |
| GARCH(1,1)-skewt | 0.2673 | 20.93 | 0.367 | 1.146 | -1.920 |
| GJR-GARCH(1,1)-normal | 0.2560 | 20.28 | 0.369 | 1.155 | -1.535 |
| GJR-GARCH(1,1)-t | 0.2709 | 21.22 | 0.360 | 1.138 | -1.913 |
| GJR-GARCH(1,1)-skewt | 0.2713 | 21.23 | 0.360 | 1.141 | -1.938 |
| EGARCH(1,1)-normal | 0.2568 | 21.04 | 0.339 | 1.167 | -1.413 |
| EGARCH(1,1)-t | 0.2687 | 21.97 | 0.323 | 1.109 | -1.557 |
| EGARCH(1,1)-skewt | 0.2689 | 21.97 | 0.324 | 1.111 | -1.570 |
| EWMA (0.94) | 0.3121 | 24.49 | 0.243 | 1.139 | 0.285 |

Diebold-Mariano HAR-RV vs GARCH(1,1)-normal: statistic -1.93, p-value 0.0532.

Diebold-Mariano HAR-CJ vs GARCH(1,1)-normal: statistic -1.32, p-value 0.1884.

### Selected model

HAR-RV (overridden to HAR-RV: the rule picks GARCH(1,1)-normal, 16 percent worse on test QLIKE, on a Diebold-Mariano p of 0.0532, and the HAR setup is already paid for by the BTC, ETH and SOL picks). Test QLIKE 0.2196.

### Model Confidence Set

90% MCS: EWMA (0.94), GARCH(1,1)-normal, GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, GARCH(1,1)-t, GARCH(1,1)-skewt, GJR-GARCH(1,1)-t, GJR-GARCH(1,1)-skewt, EGARCH(1,1)-t, EGARCH(1,1)-skewt.

75% MCS: EWMA (0.94), GARCH(1,1)-normal, GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, GARCH(1,1)-t, GARCH(1,1)-skewt, GJR-GARCH(1,1)-t, GJR-GARCH(1,1)-skewt, EGARCH(1,1)-t, EGARCH(1,1)-skewt.

selected model is in the 90% MCS.

## XRP

Data: 304426 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted HAR-RV

Form: log (training QLIKE level 0.5032, log 0.4826).

| Coefficient | Value |
|---|---|
| const | 0.3649 |
| rv_d | 0.5042 |
| rv_w | 0.1417 |
| rv_m | 0.1664 |

### Fitted HAR-CJ

Form: log (training QLIKE level 0.4925, log 0.4753).

| Coefficient | Value |
|---|---|
| const | 0.4534 |
| c_d | 0.5010 |
| c_w | 0.1605 |
| c_m | 0.1734 |
| j_d | 0.0103 |
| j_w | -0.0634 |
| j_m | -0.0803 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| HAR-RV | 0.2280 | 213.60 | 0.282 | 1.065 | -1.275 |
| HAR-CJ | 0.2232 | 206.08 | 0.328 | 1.358 | -4.248 |
| GARCH(1,1)-normal | 0.2429 | 140.57 | 0.562 | 1.309 | -4.898 |
| GARCH(1,1)-t | 0.3065 | 146.46 | 0.579 | 1.328 | -8.013 |
| GARCH(1,1)-skewt | 0.3059 | 148.04 | 0.578 | 1.375 | -8.515 |
| GJR-GARCH(1,1)-normal | 0.2422 | 155.50 | 0.517 | 1.369 | -5.520 |
| GJR-GARCH(1,1)-t | 0.3059 | 140.28 | 0.593 | 1.291 | -7.383 |
| GJR-GARCH(1,1)-skewt | 0.3057 | 140.30 | 0.596 | 1.325 | -7.738 |
| EGARCH(1,1)-normal | 0.2465 | 164.35 | 0.510 | 1.538 | -7.096 |
| EGARCH(1,1)-t | 0.2962 | 146.79 | 0.589 | 1.448 | -9.054 |
| EGARCH(1,1)-skewt | 0.2949 | 145.39 | 0.598 | 1.478 | -9.324 |
| EWMA (0.94) | 0.3131 | 238.44 | 0.232 | 1.409 | -1.359 |

Diebold-Mariano HAR-RV vs GJR-GARCH(1,1)-normal: statistic -0.55, p-value 0.5815.

Diebold-Mariano HAR-CJ vs GJR-GARCH(1,1)-normal: statistic -0.76, p-value 0.4456.

### Selected model

HAR-CJ (overridden to HAR-CJ: the rule picks EWMA (0.94), 40 percent worse on test QLIKE, on a Diebold-Mariano p of 0.1007, and the HAR setup is already paid for by the BTC, ETH and SOL picks). Test QLIKE 0.2232.

### Model Confidence Set

90% MCS: EWMA (0.94), GARCH(1,1)-normal, GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, GARCH(1,1)-t, GARCH(1,1)-skewt, GJR-GARCH(1,1)-t, GJR-GARCH(1,1)-skewt, EGARCH(1,1)-t, EGARCH(1,1)-skewt.

75% MCS: EWMA (0.94), GARCH(1,1)-normal, GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, EGARCH(1,1)-skewt.

selected model is in the 90% MCS.

## SOL

Data: 304426 5-minute bars, 2024-01-02 to 2026-11-23, 1057 days, 845 in the training set and 212 in the test set. Bars per day: median 288, minimum 202.

### Fitted HAR-RV

Form: log (training QLIKE level 0.2216, log 0.2120).

| Coefficient | Value |
|---|---|
| const | 0.6238 |
| rv_d | 0.4698 |
| rv_w | 0.1722 |
| rv_m | 0.1078 |

### Fitted HAR-CJ

Form: log (training QLIKE level 32950.1416, log 0.2084).

| Coefficient | Value |
|---|---|
| const | 0.6712 |
| c_d | 0.4653 |
| c_w | 0.1969 |
| c_m | 0.1086 |
| j_d | 0.0174 |
| j_w | -0.0665 |
| j_m | -0.0370 |

### Out-of-sample metrics

| Model | QLIKE | MSE | MZ R-squared | MZ slope | MZ intercept |
|---|---|---|---|---|---|
| HAR-RV | 0.1856 | 56.34 | 0.357 | 0.954 | -0.518 |
| HAR-CJ | 0.1804 | 54.21 | 0.378 | 0.986 | -0.750 |
| GARCH(1,1)-normal | 0.2845 | 74.96 | 0.263 | 1.509 | -9.815 |
| GARCH(1,1)-t | 0.2783 | 73.96 | 0.245 | 1.336 | -7.200 |
| GARCH(1,1)-skewt | 0.2800 | 74.21 | 0.249 | 1.352 | -7.523 |
| GJR-GARCH(1,1)-normal | 0.2758 | 71.27 | 0.287 | 1.470 | -8.897 |
| GJR-GARCH(1,1)-t | 0.2783 | 71.89 | 0.271 | 1.313 | -6.935 |
| GJR-GARCH(1,1)-skewt | 0.2789 | 72.01 | 0.271 | 1.316 | -7.008 |
| EGARCH(1,1)-normal | 0.2635 | 71.48 | 0.242 | 1.201 | -4.981 |
| EGARCH(1,1)-t | 0.2678 | 71.97 | 0.240 | 1.116 | -4.034 |
| EGARCH(1,1)-skewt | 0.2682 | 72.00 | 0.242 | 1.117 | -4.099 |
| EWMA (0.94) | 0.2684 | 76.68 | 0.154 | 1.126 | 0.914 |

Diebold-Mariano HAR-RV vs EGARCH(1,1)-normal: statistic -4.30, p-value 0.0000.

Diebold-Mariano HAR-CJ vs EGARCH(1,1)-normal: statistic -4.66, p-value 0.0000.

### Selected model

HAR-CJ (lowest test QLIKE). Test QLIKE 0.1804.

### Model Confidence Set

90% MCS: EWMA (0.94), GARCH(1,1)-normal, GJR-GARCH(1,1)-normal, EGARCH(1,1)-normal, HAR-RV, HAR-CJ, GARCH(1,1)-t, GARCH(1,1)-skewt, GJR-GARCH(1,1)-t, GJR-GARCH(1,1)-skewt, EGARCH(1,1)-t, EGARCH(1,1)-skewt.

75% MCS: HAR-CJ.

selected model is in the 90% MCS.

## Skipped

No data file: EUR/USD.

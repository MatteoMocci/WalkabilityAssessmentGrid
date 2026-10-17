**Discrete class vs raters**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_sched | street_swin_base_ce | street_swin_base_ce_sched | Human (rater vs rater) | Δ street_swin_base_ordinal_sched − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_sched − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Accuracy (exact) | 0.367 ± 0.024 | 0.367 ± 0.019 | 0.366 ± 0.026 | 0.365 ± 0.020 | 0.306 ± 0.017 | -0.001 (0.820) | -0.002 (0.770) | -0.003 (0.557) |
| One-off accuracy | 0.842 ± 0.022 | 0.841 ± 0.024 | 0.847 ± 0.019 | 0.849 ± 0.017 | 0.742 ± 0.020 | -0.001 (0.734) | +0.004 (0.131) | +0.007 (0.027) |
| Macro-F1 | 0.301 ± 0.026 | 0.297 ± 0.038 | 0.294 ± 0.025 | 0.288 ± 0.023 | 0.293 ± 0.017 | -0.004 (0.695) | -0.008 (0.160) | -0.013 (0.027) |
| MAE | 0.815 ± 0.051 | 0.818 ± 0.043 | 0.812 ± 0.051 | 0.809 ± 0.038 | 1.030 ± 0.035 | +0.003 (0.432) | -0.002 (0.770) | -0.006 (0.432) |
| AMAE (macro MAE) | 0.930 ± 0.044 | 0.936 ± 0.039 | 0.937 ± 0.039 | 0.938 ± 0.045 | 1.108 ± 0.038 | +0.006 (0.322) | +0.008 (0.492) | +0.008 (0.232) |
| MMAE (worst-class MAE) | 1.480 ± 0.190 | 1.449 ± 0.249 | 1.487 ± 0.197 | 1.491 ± 0.201 | 1.514 ± 0.164 | -0.031 (0.770) | +0.008 (0.557) | +0.012 (1.000) |
| Quadratic weighted kappa | 0.451 ± 0.042 | 0.449 ± 0.047 | 0.446 ± 0.041 | 0.442 ± 0.049 | 0.342 ± 0.029 | -0.001 (0.846) | -0.005 (0.432) | -0.008 (0.275) |
| Krippendorff alpha (ordinal) | 0.440 ± 0.044 | 0.442 ± 0.049 | 0.440 ± 0.039 | 0.438 ± 0.047 | 0.336 ± 0.031 | +0.002 (0.695) | +0.000 (0.922) | -0.002 (0.922) |
| Krippendorff alpha (interval) | 0.446 ± 0.043 | 0.445 ± 0.048 | 0.443 ± 0.042 | 0.441 ± 0.050 | 0.343 ± 0.029 | -0.001 (1.000) | -0.003 (0.557) | -0.006 (0.625) |
| Recall class 1 | 0.245 ± 0.119 | 0.217 ± 0.143 | 0.217 ± 0.106 | 0.205 ± 0.106 | 0.357 ± 0.020 | -0.028 (0.375) | -0.028 (0.098) | -0.040 (0.322) |
| Recall class 5 | 0.028 ± 0.031 | 0.062 ± 0.121 | 0.025 ± 0.039 | 0.016 ± 0.015 | 0.182 ± 0.070 | +0.034 (0.688) | -0.004 (0.625) | -0.012 (0.383) |

**Discrete class, QWK-tuned thresholds**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_sched | street_swin_base_ce | street_swin_base_ce_sched | Human (rater vs rater) | Δ street_swin_base_ordinal_sched − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_sched − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Quadratic weighted kappa | 0.487 ± 0.041 | 0.482 ± 0.053 | 0.481 ± 0.048 | 0.478 ± 0.050 |  | -0.006 (0.557) | -0.007 (0.322) | -0.010 (0.770) |
| MAE | 0.889 ± 0.083 | 0.877 ± 0.067 | 0.881 ± 0.079 | 0.875 ± 0.067 |  | -0.012 (0.557) | -0.008 (0.426) | -0.014 (0.492) |
| Accuracy (exact) | 0.361 ± 0.036 | 0.361 ± 0.026 | 0.362 ± 0.027 | 0.364 ± 0.025 |  | -0.001 (0.922) | +0.001 (0.652) | +0.002 (0.770) |
| One-off accuracy | 0.801 ± 0.036 | 0.808 ± 0.030 | 0.808 ± 0.035 | 0.811 ± 0.032 |  | +0.007 (0.432) | +0.008 (0.232) | +0.010 (0.492) |
| Macro-F1 | 0.338 ± 0.030 | 0.336 ± 0.034 | 0.329 ± 0.031 | 0.337 ± 0.034 |  | -0.002 (0.770) | -0.008 (0.322) | -0.000 (0.846) |
| AMAE (macro MAE) | 0.930 ± 0.056 | 0.935 ± 0.058 | 0.939 ± 0.055 | 0.939 ± 0.057 |  | +0.005 (0.922) | +0.009 (0.492) | +0.009 (1.000) |
| Recall class 1 | 0.573 ± 0.097 | 0.571 ± 0.095 | 0.578 ± 0.095 | 0.519 ± 0.146 |  | -0.002 (1.000) | +0.005 (0.719) | -0.054 (0.322) |
| Recall class 5 | 0.222 ± 0.138 | 0.240 ± 0.185 | 0.204 ± 0.181 | 0.223 ± 0.167 |  | +0.018 (0.910) | -0.018 (0.547) | +0.002 (0.922) |

**Continuous score vs mean rating**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_sched | street_swin_base_ce | street_swin_base_ce_sched | Human (rater vs rater) | Δ street_swin_base_ordinal_sched − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_sched − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Spearman rho | 0.604 ± 0.054 | 0.603 ± 0.057 | 0.604 ± 0.055 | 0.598 ± 0.059 |  | -0.000 (0.922) | +0.000 (0.922) | -0.006 (0.922) |
| Kendall tau-b | 0.458 ± 0.047 | 0.458 ± 0.049 | 0.459 ± 0.047 | 0.453 ± 0.051 |  | -0.001 (1.000) | +0.000 (0.770) | -0.005 (0.770) |
| Pearson r | 0.632 ± 0.046 | 0.629 ± 0.052 | 0.631 ± 0.049 | 0.623 ± 0.055 |  | -0.003 (0.557) | -0.002 (0.557) | -0.009 (0.275) |
| R2 | 0.360 ± 0.086 | 0.357 ± 0.061 | 0.373 ± 0.075 | 0.373 ± 0.075 |  | -0.004 (0.432) | +0.012 (0.131) | +0.013 (0.492) |
| MAE | 0.621 ± 0.040 | 0.625 ± 0.024 | 0.616 ± 0.035 | 0.617 ± 0.032 |  | +0.004 (0.160) | -0.005 (0.232) | -0.004 (0.625) |
| RMSE | 0.780 ± 0.050 | 0.783 ± 0.030 | 0.773 ± 0.044 | 0.773 ± 0.040 |  | +0.003 (0.432) | -0.007 (0.105) | -0.008 (0.492) |

**Probabilities vs soft targets**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_sched | street_swin_base_ce | street_swin_base_ce_sched | Human (rater vs rater) | Δ street_swin_base_ordinal_sched − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_sched − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Cumulative BCE | 0.440 ± 0.018 | 0.445 ± 0.012 | 0.436 ± 0.016 | 0.438 ± 0.015 |  | +0.005 (0.275) | -0.004 (0.020) | -0.003 (0.770) |
| Brier P(Y>1) | 0.048 ± 0.008 | 0.050 ± 0.009 | 0.049 ± 0.009 | 0.050 ± 0.009 |  | +0.002 (0.020) | +0.001 (0.105) | +0.002 (0.160) |
| Brier P(Y>2) | 0.099 ± 0.013 | 0.100 ± 0.011 | 0.097 ± 0.012 | 0.098 ± 0.014 |  | +0.001 (0.193) | -0.002 (0.105) | -0.001 (0.557) |
| Brier P(Y>3) | 0.112 ± 0.014 | 0.113 ± 0.011 | 0.109 ± 0.010 | 0.108 ± 0.008 |  | +0.001 (0.557) | -0.003 (0.131) | -0.004 (0.275) |
| Brier P(Y>4) | 0.050 ± 0.008 | 0.050 ± 0.010 | 0.048 ± 0.007 | 0.049 ± 0.006 |  | +0.000 (0.922) | -0.001 (0.105) | -0.001 (0.922) |
| AUC P(Y>1), unanimous points | 0.950 ± 0.021 | 0.944 ± 0.031 | 0.944 ± 0.024 | 0.941 ± 0.033 |  | -0.006 (0.275) | -0.005 (0.027) | -0.009 (0.064) |
| AUC P(Y>2), unanimous points | 0.906 ± 0.027 | 0.905 ± 0.029 | 0.907 ± 0.028 | 0.902 ± 0.032 |  | -0.001 (0.557) | +0.001 (0.492) | -0.004 (0.846) |
| AUC P(Y>3), unanimous points | 0.850 ± 0.047 | 0.849 ± 0.050 | 0.848 ± 0.050 | 0.846 ± 0.055 |  | -0.001 (1.000) | -0.002 (0.375) | -0.004 (0.846) |
| AUC P(Y>4), unanimous points | 0.823 ± 0.062 | 0.846 ± 0.082 | 0.821 ± 0.066 | 0.822 ± 0.080 |  | +0.023 (0.193) | -0.002 (1.000) | -0.001 (0.695) |
| Predicted spread vs rater disagreement (rho) | 0.064 ± 0.052 | 0.029 ± 0.070 | 0.058 ± 0.054 | 0.047 ± 0.054 |  | -0.036 (0.064) | -0.006 (0.492) | -0.017 (0.193) |
| Monotonicity violations (%) | 0.154 ± 0.488 | 0.421 ± 0.676 | 0.000 ± 0.000 | 0.000 ± 0.000 |  | +0.267 (0.031) | -0.154 (1.000) | -0.154 (1.000) |

CE argmax decision (reference only): street_swin_base_ce: accuracy 0.367 ± 0.024, QWK 0.467 ± 0.032; street_swin_base_ce_sched: accuracy 0.367 ± 0.023, QWK 0.454 ± 0.045

Folds: 10 paired. Human column = one rater scored against the other on the same test points. Correlation ceiling for the continuous score, sqrt(ICC(1,2)): 0.714 ± 0.023. p = paired Wilcoxon signed-rank over folds.
QWK-tuned thresholds on P(Y>k) were tuned on: street_swin_base_ordinal: cross-fitted on other folds; street_swin_base_ordinal_sched: cross-fitted on other folds; street_swin_base_ce: cross-fitted on other folds; street_swin_base_ce_sched: cross-fitted on other folds

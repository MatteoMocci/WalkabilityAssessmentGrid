**Discrete class vs raters**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_qwk | street_swin_base_ce | street_swin_base_ce_qwk | Human (rater vs rater) | Δ street_swin_base_ordinal_qwk − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_qwk − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Accuracy (exact) | 0.367 ± 0.024 | 0.363 ± 0.026 | 0.366 ± 0.026 | 0.360 ± 0.023 | 0.306 ± 0.017 | -0.005 (0.160) | -0.002 (0.770) | -0.007 (0.084) |
| One-off accuracy | 0.842 ± 0.022 | 0.837 ± 0.022 | 0.847 ± 0.019 | 0.837 ± 0.021 | 0.742 ± 0.020 | -0.005 (0.064) | +0.004 (0.131) | -0.005 (0.652) |
| Macro-F1 | 0.301 ± 0.026 | 0.308 ± 0.027 | 0.294 ± 0.025 | 0.298 ± 0.029 | 0.293 ± 0.017 | +0.006 (0.922) | -0.008 (0.160) | -0.004 (0.492) |
| MAE | 0.815 ± 0.051 | 0.827 ± 0.052 | 0.812 ± 0.051 | 0.834 ± 0.048 | 1.030 ± 0.035 | +0.013 (0.037) | -0.002 (0.770) | +0.019 (0.020) |
| AMAE (macro MAE) | 0.930 ± 0.044 | 0.938 ± 0.047 | 0.937 ± 0.039 | 0.944 ± 0.036 | 1.108 ± 0.038 | +0.008 (0.160) | +0.008 (0.492) | +0.014 (0.084) |
| MMAE (worst-class MAE) | 1.480 ± 0.190 | 1.466 ± 0.189 | 1.487 ± 0.197 | 1.445 ± 0.158 | 1.514 ± 0.164 | -0.013 (0.652) | +0.008 (0.557) | -0.034 (0.695) |
| Quadratic weighted kappa | 0.451 ± 0.042 | 0.449 ± 0.043 | 0.446 ± 0.041 | 0.450 ± 0.038 | 0.342 ± 0.029 | -0.001 (0.557) | -0.005 (0.432) | -0.000 (0.846) |
| Krippendorff alpha (ordinal) | 0.440 ± 0.044 | 0.438 ± 0.046 | 0.440 ± 0.039 | 0.436 ± 0.037 | 0.336 ± 0.031 | -0.002 (0.846) | +0.000 (0.922) | -0.004 (0.557) |
| Krippendorff alpha (interval) | 0.446 ± 0.043 | 0.446 ± 0.045 | 0.443 ± 0.042 | 0.446 ± 0.040 | 0.343 ± 0.029 | -0.000 (0.846) | -0.003 (0.557) | +0.000 (1.000) |
| Recall class 1 | 0.245 ± 0.119 | 0.264 ± 0.095 | 0.217 ± 0.106 | 0.262 ± 0.122 | 0.357 ± 0.020 | +0.019 (1.000) | -0.028 (0.098) | +0.016 (0.742) |
| Recall class 5 | 0.028 ± 0.031 | 0.048 ± 0.044 | 0.025 ± 0.039 | 0.048 ± 0.095 | 0.182 ± 0.070 | +0.020 (0.125) | -0.004 (0.625) | +0.020 (0.938) |

**Discrete class, QWK-tuned thresholds**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_qwk | street_swin_base_ce | street_swin_base_ce_qwk | Human (rater vs rater) | Δ street_swin_base_ordinal_qwk − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_qwk − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Quadratic weighted kappa | 0.487 ± 0.041 | 0.466 ± 0.049 | 0.481 ± 0.048 | 0.466 ± 0.044 |  | -0.021 (0.002) | -0.007 (0.322) | -0.021 (0.002) |
| MAE | 0.889 ± 0.083 | 0.895 ± 0.075 | 0.881 ± 0.079 | 0.910 ± 0.094 |  | +0.006 (0.770) | -0.008 (0.426) | +0.021 (0.492) |
| Accuracy (exact) | 0.361 ± 0.036 | 0.352 ± 0.026 | 0.362 ± 0.027 | 0.353 ± 0.032 |  | -0.009 (0.232) | +0.001 (0.652) | -0.008 (0.496) |
| One-off accuracy | 0.801 ± 0.036 | 0.802 ± 0.033 | 0.808 ± 0.035 | 0.795 ± 0.040 |  | +0.001 (0.846) | +0.008 (0.232) | -0.006 (0.492) |
| Macro-F1 | 0.338 ± 0.030 | 0.327 ± 0.039 | 0.329 ± 0.031 | 0.327 ± 0.032 |  | -0.011 (0.131) | -0.008 (0.322) | -0.011 (0.232) |
| AMAE (macro MAE) | 0.930 ± 0.056 | 0.953 ± 0.061 | 0.939 ± 0.055 | 0.962 ± 0.066 |  | +0.023 (0.037) | +0.009 (0.492) | +0.032 (0.014) |
| Recall class 1 | 0.573 ± 0.097 | 0.504 ± 0.107 | 0.578 ± 0.095 | 0.524 ± 0.108 |  | -0.069 (0.131) | +0.005 (0.719) | -0.049 (0.203) |
| Recall class 5 | 0.222 ± 0.138 | 0.181 ± 0.121 | 0.204 ± 0.181 | 0.202 ± 0.163 |  | -0.041 (0.301) | -0.018 (0.547) | -0.020 (0.625) |

**Continuous score vs mean rating**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_qwk | street_swin_base_ce | street_swin_base_ce_qwk | Human (rater vs rater) | Δ street_swin_base_ordinal_qwk − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_qwk − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Spearman rho | 0.604 ± 0.054 | 0.591 ± 0.049 | 0.604 ± 0.055 | 0.596 ± 0.050 |  | -0.013 (0.004) | +0.000 (0.922) | -0.008 (0.375) |
| Kendall tau-b | 0.458 ± 0.047 | 0.446 ± 0.043 | 0.459 ± 0.047 | 0.451 ± 0.043 |  | -0.012 (0.010) | +0.000 (0.770) | -0.007 (0.432) |
| Pearson r | 0.632 ± 0.046 | 0.619 ± 0.045 | 0.631 ± 0.049 | 0.623 ± 0.044 |  | -0.013 (0.002) | -0.002 (0.557) | -0.009 (0.084) |
| R2 | 0.360 ± 0.086 | 0.328 ± 0.085 | 0.373 ± 0.075 | 0.330 ± 0.065 |  | -0.033 (0.002) | +0.012 (0.131) | -0.030 (0.131) |
| MAE | 0.621 ± 0.040 | 0.633 ± 0.039 | 0.616 ± 0.035 | 0.635 ± 0.031 |  | +0.013 (0.105) | -0.005 (0.232) | +0.014 (0.160) |
| RMSE | 0.780 ± 0.050 | 0.800 ± 0.049 | 0.773 ± 0.044 | 0.800 ± 0.043 |  | +0.020 (0.002) | -0.007 (0.105) | +0.019 (0.131) |

**Probabilities vs soft targets**

| Metric | street_swin_base_ordinal | street_swin_base_ordinal_qwk | street_swin_base_ce | street_swin_base_ce_qwk | Human (rater vs rater) | Δ street_swin_base_ordinal_qwk − street_swin_base_ordinal (p) | Δ street_swin_base_ce − street_swin_base_ordinal (p) | Δ street_swin_base_ce_qwk − street_swin_base_ordinal (p) |
|---|---|---|---|---|---|---|---|---|
| Cumulative BCE | 0.440 ± 0.018 | 0.490 ± 0.059 | 0.436 ± 0.016 | 0.474 ± 0.047 |  | +0.050 (0.027) | -0.004 (0.020) | +0.034 (0.275) |
| Brier P(Y>1) | 0.048 ± 0.008 | 0.052 ± 0.007 | 0.049 ± 0.009 | 0.053 ± 0.008 |  | +0.004 (0.014) | +0.001 (0.105) | +0.005 (0.002) |
| Brier P(Y>2) | 0.099 ± 0.013 | 0.107 ± 0.013 | 0.097 ± 0.012 | 0.104 ± 0.009 |  | +0.008 (0.006) | -0.002 (0.105) | +0.005 (0.375) |
| Brier P(Y>3) | 0.112 ± 0.014 | 0.124 ± 0.018 | 0.109 ± 0.010 | 0.122 ± 0.017 |  | +0.012 (0.037) | -0.003 (0.131) | +0.010 (0.275) |
| Brier P(Y>4) | 0.050 ± 0.008 | 0.052 ± 0.009 | 0.048 ± 0.007 | 0.053 ± 0.012 |  | +0.002 (0.105) | -0.001 (0.105) | +0.003 (0.322) |
| AUC P(Y>1), unanimous points | 0.950 ± 0.021 | 0.943 ± 0.021 | 0.944 ± 0.024 | 0.937 ± 0.019 |  | -0.007 (0.037) | -0.005 (0.027) | -0.013 (0.027) |
| AUC P(Y>2), unanimous points | 0.906 ± 0.027 | 0.898 ± 0.025 | 0.907 ± 0.028 | 0.906 ± 0.024 |  | -0.009 (0.002) | +0.001 (0.492) | -0.001 (0.770) |
| AUC P(Y>3), unanimous points | 0.850 ± 0.047 | 0.838 ± 0.044 | 0.848 ± 0.050 | 0.838 ± 0.046 |  | -0.012 (0.027) | -0.002 (0.375) | -0.012 (0.064) |
| AUC P(Y>4), unanimous points | 0.823 ± 0.062 | 0.817 ± 0.086 | 0.821 ± 0.066 | 0.799 ± 0.087 |  | -0.006 (0.375) | -0.002 (1.000) | -0.024 (0.695) |
| Predicted spread vs rater disagreement (rho) | 0.064 ± 0.052 | 0.056 ± 0.038 | 0.058 ± 0.054 | 0.053 ± 0.045 |  | -0.008 (0.160) | -0.006 (0.492) | -0.011 (0.625) |
| Monotonicity violations (%) | 0.154 ± 0.488 | 0.761 ± 1.151 | 0.000 ± 0.000 | 0.000 ± 0.000 |  | +0.607 (0.125) | -0.154 (1.000) | -0.154 (1.000) |

CE argmax decision (reference only): street_swin_base_ce: accuracy 0.367 ± 0.024, QWK 0.467 ± 0.032; street_swin_base_ce_qwk: accuracy 0.359 ± 0.020, QWK 0.459 ± 0.029

Folds: 10 paired. Human column = one rater scored against the other on the same test points. Correlation ceiling for the continuous score, sqrt(ICC(1,2)): 0.714 ± 0.023. p = paired Wilcoxon signed-rank over folds.
QWK-tuned thresholds on P(Y>k) were tuned on: street_swin_base_ordinal: cross-fitted on other folds; street_swin_base_ordinal_qwk: cross-fitted on other folds; street_swin_base_ce: cross-fitted on other folds; street_swin_base_ce_qwk: cross-fitted on other folds

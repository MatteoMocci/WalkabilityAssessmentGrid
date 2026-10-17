**Discrete class vs raters**

| Metric | street_googlenet_ordinal | aerial_googlenet_ordinal | avg_googlenet_ordinal | late_googlenet_ordinal | dual_googlenet_ordinal | Human (rater vs rater) | Δ aerial_googlenet_ordinal − street_googlenet_ordinal (p) | Δ avg_googlenet_ordinal − street_googlenet_ordinal (p) | Δ late_googlenet_ordinal − street_googlenet_ordinal (p) | Δ dual_googlenet_ordinal − street_googlenet_ordinal (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy (exact) | 0.362 ± 0.023 | 0.340 ± 0.016 | 0.360 ± 0.021 | 0.357 ± 0.022 | 0.366 ± 0.021 | 0.306 ± 0.017 | -0.022 (0.014) | -0.002 (0.695) | -0.005 (0.322) | +0.004 (0.432) |
| One-off accuracy | 0.849 ± 0.014 | 0.822 ± 0.018 | 0.852 ± 0.014 | 0.842 ± 0.014 | 0.847 ± 0.014 | 0.742 ± 0.020 | -0.027 (0.004) | +0.003 (0.432) | -0.008 (0.098) | -0.003 (0.432) |
| Macro-F1 | 0.288 ± 0.026 | 0.263 ± 0.010 | 0.276 ± 0.016 | 0.279 ± 0.020 | 0.285 ± 0.016 | 0.293 ± 0.017 | -0.025 (0.027) | -0.013 (0.037) | -0.009 (0.084) | -0.003 (0.625) |
| MAE | 0.809 ± 0.035 | 0.859 ± 0.033 | 0.806 ± 0.035 | 0.824 ± 0.034 | 0.807 ± 0.032 | 1.030 ± 0.035 | +0.050 (0.004) | -0.003 (0.492) | +0.015 (0.084) | -0.002 (0.652) |
| AMAE (macro MAE) | 0.939 ± 0.046 | 1.006 ± 0.030 | 0.948 ± 0.043 | 0.958 ± 0.049 | 0.944 ± 0.043 | 1.108 ± 0.038 | +0.067 (0.002) | +0.010 (0.105) | +0.020 (0.010) | +0.006 (0.492) |
| MMAE (worst-class MAE) | 1.554 ± 0.157 | 1.682 ± 0.125 | 1.588 ± 0.166 | 1.617 ± 0.248 | 1.588 ± 0.184 | 1.514 ± 0.164 | +0.128 (0.004) | +0.034 (0.023) | +0.063 (0.275) | +0.034 (0.203) |
| Quadratic weighted kappa | 0.437 ± 0.046 | 0.368 ± 0.036 | 0.425 ± 0.041 | 0.418 ± 0.046 | 0.429 ± 0.044 | 0.342 ± 0.029 | -0.069 (0.002) | -0.012 (0.064) | -0.019 (0.049) | -0.008 (0.232) |
| Krippendorff alpha (ordinal) | 0.438 ± 0.043 | 0.361 ± 0.044 | 0.430 ± 0.039 | 0.421 ± 0.043 | 0.431 ± 0.042 | 0.336 ± 0.031 | -0.077 (0.002) | -0.009 (0.084) | -0.018 (0.105) | -0.007 (0.275) |
| Krippendorff alpha (interval) | 0.437 ± 0.046 | 0.367 ± 0.036 | 0.424 ± 0.041 | 0.414 ± 0.052 | 0.428 ± 0.045 | 0.343 ± 0.029 | -0.069 (0.002) | -0.012 (0.084) | -0.022 (0.049) | -0.008 (0.131) |
| Recall class 1 | 0.194 ± 0.083 | 0.171 ± 0.065 | 0.154 ± 0.053 | 0.157 ± 0.056 | 0.180 ± 0.057 | 0.357 ± 0.020 | -0.023 (0.322) | -0.040 (0.100) | -0.036 (0.275) | -0.014 (0.523) |
| Recall class 5 | 0.011 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.007 ± 0.022 | 0.000 ± 0.000 | 0.182 ± 0.070 | -0.011 (0.062) | -0.011 (0.062) | -0.004 (0.438) | -0.011 (0.062) |

**Discrete class, QWK-tuned thresholds**

| Metric | street_googlenet_ordinal | aerial_googlenet_ordinal | avg_googlenet_ordinal | late_googlenet_ordinal | dual_googlenet_ordinal | Human (rater vs rater) | Δ aerial_googlenet_ordinal − street_googlenet_ordinal (p) | Δ avg_googlenet_ordinal − street_googlenet_ordinal (p) | Δ late_googlenet_ordinal − street_googlenet_ordinal (p) | Δ dual_googlenet_ordinal − street_googlenet_ordinal (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| Quadratic weighted kappa | 0.473 ± 0.046 | 0.395 ± 0.039 | 0.466 ± 0.043 | 0.463 ± 0.028 | 0.472 ± 0.034 |  | -0.078 (0.002) | -0.007 (0.375) | -0.011 (0.232) | -0.002 (1.000) |
| MAE | 0.898 ± 0.059 | 0.938 ± 0.039 | 0.870 ± 0.036 | 0.892 ± 0.063 | 0.885 ± 0.041 |  | +0.041 (0.131) | -0.027 (0.131) | -0.005 (0.846) | -0.012 (0.322) |
| Accuracy (exact) | 0.357 ± 0.020 | 0.338 ± 0.017 | 0.363 ± 0.018 | 0.358 ± 0.021 | 0.356 ± 0.021 |  | -0.019 (0.037) | +0.006 (0.275) | +0.001 (0.770) | -0.001 (1.000) |
| One-off accuracy | 0.797 ± 0.032 | 0.781 ± 0.021 | 0.811 ± 0.015 | 0.799 ± 0.032 | 0.805 ± 0.017 |  | -0.016 (0.232) | +0.014 (0.160) | +0.002 (0.846) | +0.008 (0.275) |
| Macro-F1 | 0.327 ± 0.026 | 0.268 ± 0.024 | 0.333 ± 0.022 | 0.313 ± 0.023 | 0.318 ± 0.024 |  | -0.058 (0.004) | +0.006 (0.432) | -0.014 (0.084) | -0.009 (0.275) |
| AMAE (macro MAE) | 0.947 ± 0.048 | 1.034 ± 0.042 | 0.943 ± 0.043 | 0.960 ± 0.037 | 0.951 ± 0.041 |  | +0.087 (0.002) | -0.004 (0.322) | +0.013 (0.432) | +0.004 (0.846) |
| Recall class 1 | 0.569 ± 0.089 | 0.489 ± 0.132 | 0.512 ± 0.119 | 0.519 ± 0.137 | 0.561 ± 0.125 |  | -0.081 (0.203) | -0.058 (0.203) | -0.050 (0.275) | -0.009 (0.846) |
| Recall class 5 | 0.217 ± 0.144 | 0.026 ± 0.047 | 0.164 ± 0.113 | 0.181 ± 0.163 | 0.146 ± 0.106 |  | -0.191 (0.004) | -0.053 (0.055) | -0.036 (0.557) | -0.071 (0.039) |

**Continuous score vs mean rating**

| Metric | street_googlenet_ordinal | aerial_googlenet_ordinal | avg_googlenet_ordinal | late_googlenet_ordinal | dual_googlenet_ordinal | Human (rater vs rater) | Δ aerial_googlenet_ordinal − street_googlenet_ordinal (p) | Δ avg_googlenet_ordinal − street_googlenet_ordinal (p) | Δ late_googlenet_ordinal − street_googlenet_ordinal (p) | Δ dual_googlenet_ordinal − street_googlenet_ordinal (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| Spearman rho | 0.580 ± 0.053 | 0.470 ± 0.053 | 0.572 ± 0.050 | 0.570 ± 0.044 | 0.568 ± 0.053 |  | -0.110 (0.002) | -0.008 (0.375) | -0.010 (0.375) | -0.012 (0.232) |
| Kendall tau-b | 0.436 ± 0.046 | 0.344 ± 0.043 | 0.429 ± 0.045 | 0.428 ± 0.039 | 0.426 ± 0.047 |  | -0.092 (0.002) | -0.007 (0.432) | -0.009 (0.322) | -0.010 (0.232) |
| Pearson r | 0.608 ± 0.049 | 0.524 ± 0.047 | 0.603 ± 0.044 | 0.597 ± 0.043 | 0.601 ± 0.049 |  | -0.085 (0.002) | -0.006 (0.625) | -0.012 (0.160) | -0.008 (0.492) |
| R2 | 0.366 ± 0.062 | 0.269 ± 0.050 | 0.360 ± 0.051 | 0.338 ± 0.063 | 0.356 ± 0.063 |  | -0.097 (0.002) | -0.006 (0.695) | -0.028 (0.037) | -0.010 (0.432) |
| MAE | 0.628 ± 0.029 | 0.681 ± 0.031 | 0.637 ± 0.026 | 0.639 ± 0.030 | 0.635 ± 0.034 |  | +0.053 (0.002) | +0.010 (0.131) | +0.011 (0.049) | +0.007 (0.275) |
| RMSE | 0.778 ± 0.034 | 0.836 ± 0.035 | 0.782 ± 0.031 | 0.795 ± 0.036 | 0.784 ± 0.038 |  | +0.058 (0.002) | +0.004 (0.557) | +0.017 (0.027) | +0.006 (0.432) |

**Probabilities vs soft targets**

| Metric | street_googlenet_ordinal | aerial_googlenet_ordinal | avg_googlenet_ordinal | late_googlenet_ordinal | dual_googlenet_ordinal | Human (rater vs rater) | Δ aerial_googlenet_ordinal − street_googlenet_ordinal (p) | Δ avg_googlenet_ordinal − street_googlenet_ordinal (p) | Δ late_googlenet_ordinal − street_googlenet_ordinal (p) | Δ dual_googlenet_ordinal − street_googlenet_ordinal (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| Cumulative BCE | 0.436 ± 0.012 | 0.458 ± 0.012 | 0.437 ± 0.009 | 0.448 ± 0.013 | 0.438 ± 0.011 |  | +0.022 (0.002) | +0.001 (0.695) | +0.012 (0.002) | +0.002 (0.770) |
| Brier P(Y>1) | 0.049 ± 0.007 | 0.052 ± 0.008 | 0.048 ± 0.007 | 0.050 ± 0.009 | 0.049 ± 0.007 |  | +0.003 (0.010) | -0.001 (0.322) | +0.001 (0.131) | -0.000 (0.232) |
| Brier P(Y>2) | 0.099 ± 0.013 | 0.109 ± 0.012 | 0.098 ± 0.012 | 0.104 ± 0.015 | 0.099 ± 0.013 |  | +0.010 (0.002) | -0.000 (0.625) | +0.005 (0.002) | -0.000 (0.275) |
| Brier P(Y>3) | 0.109 ± 0.008 | 0.123 ± 0.013 | 0.110 ± 0.009 | 0.113 ± 0.011 | 0.110 ± 0.010 |  | +0.014 (0.002) | +0.001 (0.695) | +0.004 (0.105) | +0.002 (0.432) |
| Brier P(Y>4) | 0.048 ± 0.008 | 0.053 ± 0.012 | 0.049 ± 0.009 | 0.050 ± 0.010 | 0.049 ± 0.009 |  | +0.005 (0.004) | +0.001 (0.105) | +0.002 (0.010) | +0.002 (0.020) |
| AUC P(Y>1), unanimous points | 0.936 ± 0.028 | 0.913 ± 0.043 | 0.933 ± 0.034 | 0.931 ± 0.037 | 0.934 ± 0.034 |  | -0.023 (0.027) | -0.003 (0.492) | -0.005 (0.770) | -0.002 (0.557) |
| AUC P(Y>2), unanimous points | 0.894 ± 0.032 | 0.854 ± 0.039 | 0.893 ± 0.032 | 0.893 ± 0.028 | 0.896 ± 0.029 |  | -0.040 (0.002) | -0.001 (0.652) | -0.001 (0.695) | +0.002 (0.625) |
| AUC P(Y>3), unanimous points | 0.840 ± 0.047 | 0.768 ± 0.047 | 0.835 ± 0.045 | 0.833 ± 0.043 | 0.830 ± 0.048 |  | -0.072 (0.002) | -0.005 (0.625) | -0.007 (0.322) | -0.010 (0.275) |
| AUC P(Y>4), unanimous points | 0.813 ± 0.079 | 0.666 ± 0.085 | 0.794 ± 0.074 | 0.790 ± 0.086 | 0.790 ± 0.075 |  | -0.147 (0.004) | -0.019 (0.375) | -0.023 (0.160) | -0.023 (0.232) |
| Predicted spread vs rater disagreement (rho) | 0.046 ± 0.053 | 0.044 ± 0.044 | 0.049 ± 0.045 | 0.071 ± 0.054 | 0.066 ± 0.056 |  | -0.002 (1.000) | +0.004 (0.922) | +0.025 (0.375) | +0.020 (0.275) |
| Monotonicity violations (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |  | +0.000 (nan) | +0.000 (nan) | +0.000 (nan) | +0.000 (nan) |

Folds: 10 paired. Human column = one rater scored against the other on the same test points. Correlation ceiling for the continuous score, sqrt(ICC(1,2)): 0.714 ± 0.023. p = paired Wilcoxon signed-rank over folds.
QWK-tuned thresholds on P(Y>k) were tuned on: street_googlenet_ordinal: validation fold; aerial_googlenet_ordinal: validation fold; avg_googlenet_ordinal: validation fold; late_googlenet_ordinal: validation fold; dual_googlenet_ordinal: validation fold

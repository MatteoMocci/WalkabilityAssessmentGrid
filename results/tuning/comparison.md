# Tuned vs baseline on the 7 report folds (1, 2, 4, 5, 7, 8, 9), never used for selection

Mean ± SD over folds; Δ and p = paired Wilcoxon against the baseline, fold by fold.

| Config | Accuracy | Macro-F1 | QWK | MAE^M | Recall 1 | Recall 2 | Recall 3 |
|---|---|---|---|---|---|---|---|
| baseline | 0.594 ± 0.040 | 0.567 ± 0.054 | 0.508 ± 0.068 | 0.454 ± 0.054 | 0.592 ± 0.062 | 0.654 ± 0.094 | 0.458 ± 0.205 |
| t15 | 0.592 ± 0.043 (Δ -0.002, p=0.844) | 0.572 ± 0.050 (Δ +0.005, p=1.000) | 0.504 ± 0.071 (Δ -0.005, p=0.938) | 0.453 ± 0.055 (Δ -0.001, p=0.812) | 0.583 ± 0.125 (Δ -0.010, p=0.469) | 0.665 ± 0.097 (Δ +0.010, p=0.812) | 0.467 ± 0.089 (Δ +0.009, p=0.469) |
| t02 | 0.582 ± 0.044 (Δ -0.012, p=0.375) | 0.565 ± 0.052 (Δ -0.001, p=0.938) | 0.494 ± 0.079 (Δ -0.015, p=0.469) | 0.460 ± 0.058 (Δ +0.006, p=0.812) | 0.599 ± 0.091 (Δ +0.006, p=1.000) | 0.629 ± 0.120 (Δ -0.025, p=0.812) | 0.483 ± 0.124 (Δ +0.024, p=1.000) |

Configurations:
- baseline: lr=5e-5, weight_decay=0.01, label_smoothing=0, finetune=full, schedule=constant, aug_copies=1, class_weights=none, monitor=loss
- t15: lr=2e-5, weight_decay=0.05, label_smoothing=0, finetune=full, schedule=constant, aug_copies=2, class_weights=none, monitor=loss
- t02: lr=2e-5, weight_decay=0.01, label_smoothing=0.2, finetune=full, schedule=constant, aug_copies=2, class_weights=none, monitor=f1

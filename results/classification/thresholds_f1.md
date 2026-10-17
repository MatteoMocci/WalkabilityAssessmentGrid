Class boosts tuned on each fold's validation predictions (objective: f1); mean ± SD over folds

| Run | Decision | Accuracy | Macro-F1 | QWK | Recall 1 | Recall 2 | Recall 3 | Boosts (mean over folds) |
|---|---|---|---|---|---|---|---|---|
| street_swin_base_cls3_t15 (10 folds) | argmax | 0.597 ± 0.037 | 0.565 ± 0.046 | 0.493 ± 0.068 | 0.565 ± 0.109 | 0.701 ± 0.103 | 0.420 ± 0.133 |  |
| street_swin_base_cls3_t15 (10 folds) | tuned boosts | 0.600 ± 0.024 | 0.572 ± 0.045 | 0.506 ± 0.077 | 0.626 ± 0.064 | 0.654 ± 0.093 | 0.450 ± 0.200 | 1.48 / 1.00 / 1.16 |
| street_swin_base_cls3 (10 folds) | argmax | 0.593 ± 0.035 | 0.550 ± 0.066 | 0.477 ± 0.104 | 0.557 ± 0.099 | 0.692 ± 0.106 | 0.403 ± 0.218 |  |
| street_swin_base_cls3 (10 folds) | tuned boosts | 0.599 ± 0.035 | 0.558 ± 0.059 | 0.489 ± 0.085 | 0.574 ± 0.105 | 0.685 ± 0.115 | 0.418 ± 0.235 | 1.22 / 1.00 / 1.17 |
| dual_swin_base_cls3 (10 folds) | argmax | 0.597 ± 0.030 | 0.565 ± 0.050 | 0.497 ± 0.078 | 0.524 ± 0.089 | 0.692 ± 0.105 | 0.466 ± 0.183 |  |
| dual_swin_base_cls3 (10 folds) | tuned boosts | 0.611 ± 0.028 | 0.586 ± 0.033 | 0.520 ± 0.052 | 0.595 ± 0.074 | 0.687 ± 0.095 | 0.466 ± 0.157 | 1.58 / 1.00 / 1.18 |

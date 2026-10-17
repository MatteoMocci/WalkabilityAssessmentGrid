Class boosts tuned on each fold's validation predictions (objective: f1); mean ± SD over folds

| Run | Decision | Accuracy | Macro-F1 | QWK | Recall 1 | Recall 2 | Recall 3 | Boosts (mean over folds) |
|---|---|---|---|---|---|---|---|---|
| street_swin_base_cls3_ord (10 folds) | argmax | 0.595 ± 0.037 | 0.566 ± 0.047 | 0.496 ± 0.071 | 0.583 ± 0.110 | 0.690 ± 0.094 | 0.425 ± 0.141 |  |
| street_swin_base_cls3_ord (10 folds) | tuned boosts | 0.598 ± 0.029 | 0.580 ± 0.038 | 0.515 ± 0.064 | 0.648 ± 0.073 | 0.626 ± 0.080 | 0.481 ± 0.151 | 1.61 / 1.00 / 1.31 |
| street_swin_base_cls3_t15 (10 folds) | argmax | 0.597 ± 0.037 | 0.565 ± 0.046 | 0.493 ± 0.068 | 0.565 ± 0.109 | 0.701 ± 0.103 | 0.420 ± 0.133 |  |
| street_swin_base_cls3_t15 (10 folds) | tuned boosts | 0.600 ± 0.024 | 0.572 ± 0.045 | 0.506 ± 0.077 | 0.626 ± 0.064 | 0.654 ± 0.093 | 0.450 ± 0.200 | 1.48 / 1.00 / 1.16 |

# Results of the ordinal walkability study

Every table below is regenerated from the saved test and validation predictions by `python study.py report`. Mean over the 10 spatial folds; full tables (mean ± SD, paired Wilcoxon tests against the first run, human reference) are in each experiment's `comparison.md`.

- QWK: 0.5 rule = class 1 + #{P(Y>k) > 0.5}; tuned = the four thresholds tuned for QWK on the validation fold (runs 01–04 have no saved validation predictions: their thresholds are cross-fitted on the other folds' test predictions).
- MAE and within-1: of the predicted class against each of the two raters; Spearman: of the continuous score 1 + Σ P(Y>k) against the mean rating.
- Human reference (one rater scored against the other): QWK 0.342, MAE 1.030, within-1 0.742.
- The p-values are approximate: the 10 folds share most of their training data.

## 01_ordinal_vs_ce: Ordinal head vs soft-label CE baseline (Swin-B, street)

Does the cumulative ordinal head beat a 5-class CE head trained on the same two ratings?

```
run                               QWK  QWK tuned        MAE   within-1   Spearman
street_swin_base_ordinal        0.451      0.487      0.815      0.842      0.604
street_swin_base_ce             0.446      0.481      0.812      0.847      0.604
```

Details: [`01_ordinal_vs_ce/comparison.md`](01_ordinal_vs_ce/comparison.md)

## 02_decoding_rules: from cumulative probabilities to a class

0.5 rule vs rounding the expected score vs thresholds tuned for QWK (cross-fitted), with per-class recall and confusion matrices.

Details: [`02_decoding_rules/decoding_comparison.txt`](02_decoding_rules/decoding_comparison.txt)

## 03_selection_on_qwk: Epoch selection on validation QWK instead of validation loss

Does choosing the epoch by validation QWK (as in Damandeh & Saberi) improve the test results?

```
run                                   QWK  QWK tuned        MAE   within-1   Spearman
street_swin_base_ordinal            0.451      0.487      0.815      0.842      0.604
street_swin_base_ordinal_qwk        0.449      0.466      0.827      0.837      0.591
street_swin_base_ce                 0.446      0.481      0.812      0.847      0.604
street_swin_base_ce_qwk             0.450      0.466      0.834      0.837      0.596
```

Details: [`03_selection_on_qwk/comparison.md`](03_selection_on_qwk/comparison.md)

## 04_lr_schedule: Warmup + cosine decay + layer-wise learning rates (Damandeh & Saberi recipe)

Does the article's training schedule reduce the early overfitting and improve the results?

```
run                                     QWK  QWK tuned        MAE   within-1   Spearman
street_swin_base_ordinal              0.451      0.487      0.815      0.842      0.604
street_swin_base_ordinal_sched        0.449      0.482      0.818      0.841      0.603
street_swin_base_ce                   0.446      0.481      0.812      0.847      0.604
street_swin_base_ce_sched             0.442      0.478      0.809      0.849      0.598
```

Details: [`04_lr_schedule/comparison.md`](04_lr_schedule/comparison.md)

## 05_finetuning_modes: Full fine-tuning vs frozen backbone vs head-then-last-stage (lpft)

Does training less of the backbone limit overfitting? (lpft_lrselected: learning rate chosen per fold on validation loss)

```
run                                               QWK  QWK tuned        MAE   within-1   Spearman
street_swin_base_ordinal_lr5e-5                 0.455      0.485      0.805      0.848      0.601
street_swin_base_ordinal_frozen_lr1e-3          0.441      0.478      0.805      0.848      0.601
street_swin_base_ordinal_lpft_lr5e-5            0.448      0.480      0.799      0.850      0.602
street_swin_base_ordinal_lpft_lrselected        0.457      0.484      0.795      0.852      0.607
```

Details: [`05_finetuning_modes/comparison.md`](05_finetuning_modes/comparison.md)

## 05b_lpft_learning_rates: Learning rates of the lpft last-stage phase

How sensitive is the best fine-tuning mode to its learning rate?

```
run                                           QWK  QWK tuned        MAE   within-1   Spearman
street_swin_base_ordinal_lpft_lr5e-5        0.448      0.480      0.799      0.850      0.602
street_swin_base_ordinal_lpft_lr1e-5        0.460      0.482      0.796      0.852      0.608
street_swin_base_ordinal_lpft_lr2e-5        0.455      0.478      0.796      0.851      0.603
street_swin_base_ordinal_lpft_lr1e-4        0.446      0.477      0.800      0.849      0.600
```

Details: [`05b_lpft_learning_rates/comparison.md`](05b_lpft_learning_rates/comparison.md)

## 06_coral: CORAL output layer (shared weights) vs independent thresholds

Does a rank-consistent CORAL head help? (prior: biases start at the training rates; fixed: reference initialisation)

```
run                                           QWK  QWK tuned        MAE   within-1   Spearman
street_swin_base_ordinal_lr5e-5             0.455      0.485      0.805      0.848      0.601
street_swin_base_ordinal_coral_prior        0.453      0.486      0.835      0.833      0.591
street_swin_base_ordinal_coral              0.457      0.466      0.995      0.754      0.581
```

Details: [`06_coral/comparison.md`](06_coral/comparison.md)

## 07_backbone_view_grid: 6 backbones × 5 views (ordinal head, full fine-tuning)

Views: street (4 Street View tiles), aerial (orthophoto), avg (average of the street-only and aerial-only probabilities), late (fusion head on the fixed trained encoders), dual (both encoders trained jointly).

```
QWK, 0.5 rule
                      street          aerial             avg            late            dual
  swin_base    0.450 ± 0.040   0.359 ± 0.032   0.437 ± 0.035   0.445 ± 0.036   0.450 ± 0.040
  vit_base     0.433 ± 0.044   0.357 ± 0.041   0.418 ± 0.045   0.427 ± 0.061   0.420 ± 0.042
  deit_base    0.436 ± 0.039   0.370 ± 0.034   0.421 ± 0.037   0.433 ± 0.042   0.443 ± 0.042
  vgg16        0.449 ± 0.038   0.367 ± 0.043   0.434 ± 0.043   0.448 ± 0.043   0.452 ± 0.042
  googlenet    0.437 ± 0.046   0.368 ± 0.036   0.425 ± 0.041   0.418 ± 0.046   0.429 ± 0.044
  alexnet      0.431 ± 0.045   0.339 ± 0.038   0.415 ± 0.040   0.416 ± 0.043   0.432 ± 0.027

QWK, tuned thresholds
                      street          aerial             avg            late            dual
  swin_base    0.484 ± 0.044   0.403 ± 0.045   0.479 ± 0.034   0.473 ± 0.048   0.489 ± 0.047
  vit_base     0.463 ± 0.048   0.411 ± 0.047   0.475 ± 0.041   0.456 ± 0.060   0.451 ± 0.048
  deit_base    0.478 ± 0.047   0.411 ± 0.040   0.471 ± 0.039   0.469 ± 0.046   0.483 ± 0.047
  vgg16        0.485 ± 0.042   0.412 ± 0.042   0.473 ± 0.039   0.477 ± 0.047   0.473 ± 0.046
  googlenet    0.473 ± 0.046   0.395 ± 0.039   0.466 ± 0.043   0.463 ± 0.028   0.472 ± 0.034
  alexnet      0.459 ± 0.042   0.386 ± 0.037   0.454 ± 0.045   0.436 ± 0.060   0.456 ± 0.041

Spearman, continuous score
                      street          aerial             avg            late            dual
  swin_base    0.603 ± 0.054   0.491 ± 0.050   0.593 ± 0.049   0.596 ± 0.050   0.604 ± 0.053
  vit_base     0.571 ± 0.057   0.484 ± 0.054   0.571 ± 0.054   0.573 ± 0.064   0.565 ± 0.054
  deit_base    0.592 ± 0.059   0.489 ± 0.047   0.586 ± 0.048   0.583 ± 0.055   0.594 ± 0.059
  vgg16        0.598 ± 0.056   0.476 ± 0.056   0.593 ± 0.051   0.594 ± 0.058   0.591 ± 0.055
  googlenet    0.580 ± 0.053   0.470 ± 0.053   0.572 ± 0.050   0.570 ± 0.044   0.568 ± 0.053
  alexnet      0.569 ± 0.051   0.452 ± 0.046   0.563 ± 0.049   0.548 ± 0.069   0.567 ± 0.055
```

Details: [`overview.txt`](07_backbone_view_grid/overview.txt) (also MAE, within-1, BCE), `by_view/<view>/comparison.md`, `by_backbone/<backbone>/comparison.md`

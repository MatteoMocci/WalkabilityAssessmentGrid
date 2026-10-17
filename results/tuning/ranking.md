# Hyperparameter search: 3-class Swin-B street, ranked by macro-F1 on tuning folds 0, 3, 6

| Rank | Config | Macro-F1 | Accuracy | lr | weight_decay | label_smoothing | finetune | schedule | aug_copies | class_weights | monitor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | t15 | 0.550 | 0.610 | 2e-5 | 0.05 | 0 | full | constant | 2 | none | loss |
| 2 | t03 | 0.541 | 0.578 | 1e-5 | 0.1 | 0.1 | lpft | constant | 2 | balanced | f1 |
| 3 | t02 | 0.541 | 0.607 | 2e-5 | 0.01 | 0.2 | full | constant | 2 | none | f1 |
| 4 | t06 | 0.540 | 0.563 | 1e-4 | 0.01 | 0.1 | lpft | constant | 2 | balanced | f1 |
| 5 | t12 | 0.531 | 0.562 | 1e-4 | 0.05 | 0.2 | lpft | constant | 1 | balanced | f1 |
| 6 | t14 | 0.528 | 0.589 | 1e-5 | 0.1 | 0.1 | lpft | constant | 1 | none | f1 |
| 7 | t04 | 0.524 | 0.548 | 5e-5 | 0.05 | 0.2 | full | cosine | 1 | balanced | f1 |
| 8 | t13 | 0.522 | 0.553 | 1e-4 | 0.01 | 0.1 | lpft | constant | 1 | balanced | f1 |
| 9 | t09 | 0.522 | 0.573 | 1e-5 | 0.1 | 0.2 | lpft | constant | 2 | balanced | f1 |
| 10 | t05 | 0.520 | 0.569 | 1e-4 | 0.01 | 0.2 | lpft | constant | 2 | balanced | f1 |
| 11 | t01 | 0.516 | 0.555 | 1e-5 | 0.05 | 0.2 | full | constant | 2 | balanced | f1 |
| 12 | t08 | 0.515 | 0.524 | 1e-5 | 0.1 | 0.2 | lpft | constant | 1 | balanced | loss |
| 13 | baseline | 0.512 | 0.591 | 5e-5 | 0.01 | 0 | full | constant | 1 | none | loss |
| 14 | t10 | 0.511 | 0.582 | 1e-4 | 0.05 | 0.1 | full | cosine | 2 | none | loss |
| 15 | t11 | 0.511 | 0.592 | 2e-5 | 0.1 | 0.2 | lpft | constant | 2 | none | f1 |
| 16 | t07 | 0.478 | 0.577 | 5e-5 | 0.05 | 0.2 | lpft | constant | 1 | none | loss |

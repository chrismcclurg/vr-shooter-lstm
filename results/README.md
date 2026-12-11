# results/

Not in git. Written by the scripts in `src/`.

| Path | Contents |
|---|---|
| `published/comparison.csv` | one row per set, model and horizon: our APE/FPE next to the published values and the percentage difference |
| `published/per_subject.csv` | the error of every model for every subject and fold |
| `published/tests.csv` | pairwise tests between models (Welch, as published, and Wilcoxon signed-rank) |
| `retrain/` | the same three files for retrained weights (`src/evaluate.py --weights results/retrain/weights`), plus the retrained weights themselves |
| `*.log` | run logs |

APE is the average path error and FPE the final-point error, in the dissertation's metres.

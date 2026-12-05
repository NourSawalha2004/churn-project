# Experiment Log

Log EVERY run, including failed or unhelpful ones. One row per run.

| Date | Who | Experiment | What was changed | Result (metric on validation/CV) | Kept? | Notes |
|---|---|---|---|---|---|---|
| 2026-12-05 | Setup | Smoke test | Baseline (most frequent), 5-fold CV on train | recall 0.000, F1 0.000, AUC 0.500, cost/customer 1.327 | Reference | Accuracy about 0.73 but useless |
| 2026-12-05 | Setup | Smoke test | Logistic Regression, scaled, threshold 0.5, 5-fold CV | recall 0.543, F1 0.593, AUC 0.846, cost/customer 0.683 | Placeholder model for app | Threshold not tuned yet |

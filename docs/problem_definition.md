# Problem Definition (draft, review together)

## Problem
Predict whether a telecom customer will **churn** (cancel the service) so the company can act before they leave.
Binary classification: `Churn = 1` (leaves) vs `Churn = 0` (stays).

## Intended user
The customer-retention team at a telecom company.

## Decision supported
Each month, for every active customer, the system outputs a churn score.
If the score is above the chosen threshold, the customer is **contacted with a retention offer** (discount, upgrade, support call).

## Cost of errors (ASSUMED, justify or adjust)
| Error | Meaning | Consequence | Relative cost |
|---|---|---|---|
| False Negative (FN) | Churner predicted as "stays" | Customer leaves, monthly revenue lost | **5** |
| False Positive (FP) | Loyal customer predicted as "churns" | Unneeded offer (cost of discount / call) | **1** |

Justification: losing a customer costs many months of revenue (average MonthlyCharges is about $65),
while a retention offer costs roughly one month's discount or less. So a missed churner is about 5x worse.
These values are set in `src/config.py` (`COST_FN`, `COST_FP`) and are used to choose the decision threshold
in Experiment 4. Try a sensitivity check (e.g. 3x and 10x) and report how the threshold changes.

**Consequence:** recall on the churn class matters more than accuracy. A model that predicts "no churn" for everyone
already reaches about 73% accuracy (baseline), which is why accuracy alone is not acceptable.

## Dataset
- **Name:** IBM Telco Customer Churn
- **Source (stable link):** https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv
  (same data is on Kaggle as "Telco Customer Churn", by BlastChar)
- **Size:** 7,043 customers, 19 input features + ID + target
- **Class balance:** 26.5% churn, 73.5% stay (imbalanced)

## Data issues found during setup
- `TotalCharges` stored as text; 11 blank values (all customers with `tenure = 0`, i.e. brand new). Converted to NaN, imputed with the median inside the pipeline.
- `customerID` is an identifier: dropped, never used as a feature.
- 22 rows are identical except `customerID`: kept, since they are different customers with common profiles.
- **Leakage check:** no feature is recorded after the churn event. Note that `TotalCharges` is about `tenure x MonthlyCharges`
  (strongly correlated, not leakage, but relevant for feature selection in Experiment 2).
- Note for limitations: the dataset is a single snapshot (fictional company, IBM sample). There is no date column, so a time-based split is not possible.

## Split
Stratified 80/20 holdout, `SEED = 42` -> `data/processed/train.csv` (5,634 rows) and `test.csv` (1,409 rows).
Churn rate is 26.5% in both. **The test set is not touched until the final evaluation.**

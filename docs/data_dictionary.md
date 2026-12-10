# Data Dictionary

**Dataset:** IBM Telco Customer Churn, 7,043 customers, 21 columns (1 ID + 19 input features + 1 target).
**Source:** https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv
**Unit of observation:** one row = one customer of a telecom company (single snapshot, no dates).

Churn rates below are from the training set (5,634 customers, overall churn 26.5%).

## Identifier and target

| Column | Type | Values | Description | Used? |
|---|---|---|---|---|
| customerID | Text | e.g. `7590-VHVEG` | Unique customer ID | **No**, identifier only, dropped |
| Churn | Binary (target) | Yes/No, encoded as 1/0 | Customer left the company in the last month | Target |

## Customer demographics

| Column | Type | Values | Description | Churn-rate notes |
|---|---|---|---|---|
| gender | Categorical | Male, Female | Customer gender | No relation (difference 0.002) |
| SeniorCitizen | Binary | 0, 1 | 1 = customer is 65 or older | 41.1% if senior vs 23.7% |
| Partner | Categorical | Yes, No | Has a partner | Higher churn if No |
| Dependents | Categorical | Yes, No | Has dependents (children, etc.) | Higher churn if No |

## Account information

| Column | Type | Values | Description | Churn-rate notes |
|---|---|---|---|---|
| tenure | Numeric (int) | 0 to 72 | Months the customer has stayed | Strongest numeric predictor: median 10 (churned) vs 38 (stayed) |
| Contract | Categorical | Month-to-month, One year, Two year | Contract term | 42.7% / 11.1% / 2.9% |
| PaperlessBilling | Categorical | Yes, No | Receives bills electronically | 33.8% if Yes |
| PaymentMethod | Categorical | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | How the customer pays | Electronic check 45.7% (highest) |
| MonthlyCharges | Numeric (float) | about $18 to $119 | Current monthly bill | Median $80 (churned) vs $64 (stayed) |
| TotalCharges | Numeric (float) | about $19 to $8,685 | Total amount billed so far | Stored as text in raw file; 11 blanks (all tenure = 0). Correlated 0.83 with tenure |

## Services

| Column | Type | Values | Description |
|---|---|---|---|
| PhoneService | Categorical | Yes, No | Has phone service (weak predictor, difference 0.026) |
| MultipleLines | Categorical | Yes, No, No phone service | Has multiple phone lines (weak predictor) |
| InternetService | Categorical | DSL, Fiber optic, No | Internet provider type. Fiber optic churn 42.1% |
| OnlineSecurity | Categorical | Yes, No, No internet service | Has online security add-on |
| OnlineBackup | Categorical | Yes, No, No internet service | Has online backup add-on |
| DeviceProtection | Categorical | Yes, No, No internet service | Has device protection add-on |
| TechSupport | Categorical | Yes, No, No internet service | Has tech support add-on |
| StreamingTV | Categorical | Yes, No, No internet service | Streams TV |
| StreamingMovies | Categorical | Yes, No, No internet service | Streams movies |

Note: the value "No internet service" repeats the same information across the six add-on columns
(customers with `InternetService = No`, churn rate 7.2%). This is redundant information.

## Preprocessing applied (see `src/preprocessing.py`)

| Feature group | Columns | Steps (fitted on training data only) |
|---|---|---|
| Numeric | tenure, MonthlyCharges, TotalCharges | Median imputation, then StandardScaler (optional, `scale=False` for Experiment 1) |
| Binary | SeniorCitizen | Most-frequent imputation |
| Categorical | the other 15 columns | Most-frequent imputation, then one-hot encoding |
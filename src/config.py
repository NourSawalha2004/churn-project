"""Shared settings. Do NOT change these after the split is made."""
from pathlib import Path

SEED = 42
TEST_SIZE = 0.20

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
THRESHOLD_PATH = ROOT / "models" / "threshold.json"

TARGET = "Churn"          # 1 = customer leaves, 0 = stays
ID_COL = "customerID"     # identifier only -> dropped (no predictive meaning)

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FEATURES = ["SeniorCitizen"]  # already 0/1
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Cost of errors (see docs/problem_definition.md). ASSUMED values - justify or change together.
COST_FN = 5.0   # missed churner: we lose the customer's revenue
COST_FP = 1.0   # retention offer sent to a customer who would have stayed

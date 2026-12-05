"""Run ONCE: cleans the raw file minimally and creates the fixed stratified train/test split.

    python src/make_split.py

Only row-level cleaning that does not learn anything from the data happens here
(fixing types, encoding the target). Anything that learns from data (imputation,
scaling, encoding) lives in preprocessing.py and is fitted on training data only.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_CSV, TRAIN_CSV, TEST_CSV, SEED, TEST_SIZE, TARGET, ID_COL


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)
    # TotalCharges is stored as text; 11 rows contain a blank " " (customers with tenure 0).
    # Convert to number -> blanks become NaN, which the pipeline imputes later.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def main():
    df = load_raw()
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)

    print(f"Total: {len(df)} | train: {len(train)} | test: {len(test)}")
    print(f"Churn rate  train: {train[TARGET].mean():.3f} | test: {test[TARGET].mean():.3f}")
    print(f"Overlapping IDs between train and test: {len(set(train[ID_COL]) & set(test[ID_COL]))}")


if __name__ == "__main__":
    main()

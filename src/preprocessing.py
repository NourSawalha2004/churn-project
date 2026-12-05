"""Shared preprocessing. Everything that learns from data is inside a scikit-learn
Pipeline, so it is fitted ONLY on the data passed to .fit() (training folds).

Usage:
    from preprocessing import load_train, load_test, build_preprocessor
    from sklearn.pipeline import Pipeline
    X_train, y_train = load_train()
    model = Pipeline([("prep", build_preprocessor(scale=True)), ("clf", LogisticRegression())])
    model.fit(X_train, y_train)
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (TRAIN_CSV, TEST_CSV, TARGET, ALL_FEATURES,
                    NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES)


def _split_xy(df: pd.DataFrame):
    # Only the agreed feature list is used -> customerID never reaches a model.
    return df[ALL_FEATURES].copy(), df[TARGET].to_numpy()


def load_train():
    return _split_xy(pd.read_csv(TRAIN_CSV))


def load_test():
    """Use ONLY for the final evaluation (and robustness copies in Experiment 5)."""
    return _split_xy(pd.read_csv(TEST_CSV))


def build_preprocessor(scale: bool = True, numeric=None, binary=None, categorical=None):
    """Return an unfitted ColumnTransformer.

    scale=False keeps numeric features raw (needed for Experiment 1).
    The feature lists can be overridden (useful for Experiment 2 / feature subsets).
    """
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    binary = BINARY_FEATURES if binary is None else binary
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps), list(numeric)))
    if binary:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), list(binary)))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(categorical)))

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)

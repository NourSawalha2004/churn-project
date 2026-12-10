"""Experiment 2: all features vs a selected subset vs PCA (Nour).

    python src/nour_exp2_features.py

5-fold stratified cross-validation on the TRAINING set only (test set untouched).
Selection and PCA are steps INSIDE the pipeline, so they are fitted on each fold's
training part only (no leakage from the validation fold).
"""
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from config import SEED, ROOT, NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES
from evaluate import evaluate
from preprocessing import load_train, build_preprocessor

X, y = load_train()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# ---- Manual subset, based on the EDA findings ----
# Dropped: gender (no relation), PhoneService & MultipleLines (very weak),
#          TotalCharges (0.83 correlated with tenure, roughly tenure x MonthlyCharges)
DROPPED = ["gender", "PhoneService", "MultipleLines", "TotalCharges"]
manual_num = [c for c in NUMERIC_FEATURES if c not in DROPPED]
manual_cat = [c for c in CATEGORICAL_FEATURES if c not in DROPPED]

mi = partial(mutual_info_classif, random_state=SEED)

SETTINGS = {
    "All features": lambda: [("prep", build_preprocessor(scale=True))],
    "Manual subset (EDA)": lambda: [("prep", build_preprocessor(scale=True, numeric=manual_num,
                                                                 categorical=manual_cat))],
    "SelectKBest MI (k=15)": lambda: [("prep", build_preprocessor(scale=True)),
                                      ("select", SelectKBest(mi, k=15))],
    "PCA (95% variance)": lambda: [("prep", build_preprocessor(scale=True)),
                                   ("pca", PCA(n_components=0.95, random_state=SEED))],
}
MODELS = {
    "KNN (k=15)": lambda: KNeighborsClassifier(n_neighbors=15),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
}

rows = []
for setting, steps in SETTINGS.items():
    # how many columns reach the model (fitted on the full train set, for reporting only)
    n_cols = Pipeline(steps()).fit(X, y).transform(X[:5]).shape[1]
    for model_name, make_model in MODELS.items():
        pipe = Pipeline(steps() + [("clf", make_model())])
        score = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        m = evaluate(y, score)
        rows.append({"setting": setting, "model": model_name, "n_columns": n_cols,
                     "recall": m["recall"], "f1": m["f1"], "roc_auc": m["roc_auc"]})
        print(f"done: {setting:24s} {model_name}")

results = pd.DataFrame(rows)
print()
print(results.round(3).to_string(index=False))

# ---- Which columns does SelectKBest keep? (fitted on full train set, for reporting) ----
sel = Pipeline(SETTINGS["SelectKBest MI (k=15)"]()).fit(X, y)
names = sel.named_steps["prep"].get_feature_names_out()
scores = sel.named_steps["select"].scores_
ranking = pd.Series(scores, index=names).sort_values(ascending=False)
print("\nTop 15 columns by mutual information (kept by SelectKBest):")
print(ranking.head(15).round(4).to_string())
print("\nLowest 5 columns:")
print(ranking.tail(5).round(4).to_string())

# ---- PCA: how many components for 95% variance ----
pca = Pipeline(SETTINGS["PCA (95% variance)"]()).fit(X).named_steps["pca"]
print(f"\nPCA keeps {pca.n_components_} components out of {len(names)} columns "
      f"({pca.explained_variance_ratio_.sum():.1%} of the variance)")

# ---- Plot ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric in zip(axes, ["f1", "roc_auc"]):
    pivot = results.pivot(index="setting", columns="model", values=metric).loc[list(SETTINGS)]
    pivot.plot(kind="bar", ax=ax, rot=10, color=["steelblue", "darkorange"])
    ax.set_title(f"Experiment 2: {metric} (5-fold CV, train set)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
plt.tight_layout()
out = ROOT / "docs" / "figures" / "exp2_features.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150)
print(f"\nFigure saved to {out.relative_to(ROOT)}")
plt.show()
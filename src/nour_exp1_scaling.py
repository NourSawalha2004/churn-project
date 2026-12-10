"""Experiment 1: raw vs scaled features for distance-based models (Nour).

    python src/nour_exp1_scaling.py

5-fold stratified cross-validation on the TRAINING set only (test set untouched).
In every fold the preprocessing is fitted on the fold's training part only.
Decision Tree is included as a control: it does not use distances, so scaling should not matter.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, ROOT, NUMERIC_FEATURES
from evaluate import evaluate
from nour_knn import KNNScratch
from preprocessing import load_train, build_preprocessor

K = 15
MODELS = {
    "KNN scratch (k=15)": lambda: KNNScratch(k=K),
    "KNN sklearn (k=15)": lambda: KNeighborsClassifier(n_neighbors=K),
    "SVM (RBF)": lambda: SVC(kernel="rbf", random_state=SEED),
    "Decision Tree (control)": lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED),
}


def score_of(model, A):
    """Score for class 1, used for ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(A)[:, 1]
    return model.decision_function(A)  # SVM without probability=True


X, y = load_train()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

rows = []
for scale in [False, True]:
    for name, make_model in MODELS.items():
        start = time.time()
        fold_metrics = []
        for tr_idx, val_idx in cv.split(X, y):
            prep = build_preprocessor(scale=scale).fit(X.iloc[tr_idx])   # fitted on fold-train only
            A_tr, A_val = prep.transform(X.iloc[tr_idx]), prep.transform(X.iloc[val_idx])
            model = make_model().fit(A_tr, y[tr_idx])
            m = evaluate(y[val_idx], y_score=score_of(model, A_val), y_pred=model.predict(A_val))
            fold_metrics.append(m)
        f = pd.DataFrame(fold_metrics)
        rows.append({
            "model": name, "features": "scaled" if scale else "raw",
            "recall": f["recall"].mean(), "f1": f["f1"].mean(),
            "roc_auc": f["roc_auc"].mean(), "roc_auc_std": f["roc_auc"].std(),
            "seconds": time.time() - start,
        })
        print(f"done: {name:25s} {'scaled' if scale else 'raw':6s} ({time.time() - start:.1f}s)")

results = pd.DataFrame(rows)
print()
print(results.round(3).to_string(index=False))

# ---- Why? Share of the squared distance that comes from each numeric feature (raw vs scaled) ----
print("\nShare of the average squared distance coming from each numeric feature:")
for scale in [False, True]:
    prep = build_preprocessor(scale=scale).fit(X)
    A = prep.transform(X)
    names = list(prep.get_feature_names_out())
    rng = np.random.default_rng(SEED)
    i, j = rng.integers(0, len(A), 2000), rng.integers(0, len(A), 2000)   # 2000 random pairs
    sq = ((A[i] - A[j]) ** 2).mean(axis=0)
    share = {col: sq[names.index(col)] / sq.sum() for col in NUMERIC_FEATURES}
    others = 1 - sum(share.values())
    print(f"  {'scaled' if scale else 'raw':6s}: " +
          ", ".join(f"{c} {s:.2%}" for c, s in share.items()) + f", all other 42 columns {others:.2%}")

# ---- Plot ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric in zip(axes, ["f1", "roc_auc"]):
    pivot = results.pivot(index="model", columns="features", values=metric).loc[list(MODELS)]
    pivot[["raw", "scaled"]].plot(kind="bar", ax=ax, color=["lightgray", "steelblue"], rot=15)
    ax.set_title(f"Experiment 1: {metric} (5-fold CV, train set)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
plt.tight_layout()
out = ROOT / "docs" / "figures" / "exp1_scaling.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150)
print(f"\nFigure saved to {out.relative_to(ROOT)}")
plt.show()
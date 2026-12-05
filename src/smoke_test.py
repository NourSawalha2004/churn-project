"""Checks that the shared setup works, and saves a PLACEHOLDER model for the app.

    python src/smoke_test.py

Tasneem later overwrites models/model.joblib and models/threshold.json with the final model.
"""
import json

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import SEED, MODEL_PATH, THRESHOLD_PATH
from evaluate import evaluate
from preprocessing import load_train, build_preprocessor

X, y = load_train()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for name, clf in [("baseline (most frequent)", DummyClassifier(strategy="most_frequent")),
                  ("logistic regression", LogisticRegression(max_iter=1000))]:
    pipe = Pipeline([("prep", build_preprocessor(scale=True)), ("clf", clf)])
    score = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    m = evaluate(y, score)
    print(f"{name:28s} recall={m['recall']:.3f} f1={m['f1']:.3f} "
          f"auc={m['roc_auc']:.3f} cost/customer={m['cost_per_customer']:.3f}")

# Placeholder model so the app can be built now.
placeholder = Pipeline([("prep", build_preprocessor(scale=True)),
                        ("clf", LogisticRegression(max_iter=1000))]).fit(X, y)
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(placeholder, MODEL_PATH)
THRESHOLD_PATH.write_text(json.dumps({"threshold": 0.5, "note": "placeholder"}, indent=2))
print(f"Placeholder saved to {MODEL_PATH.name} and {THRESHOLD_PATH.name}")

"""Verify KNNScratch against scikit-learn on the SAME inputs (Nour).

    python src/nour_knn_verify.py

Uses only the training set: it is split again into train / validation.
The test set is not touched.
"""
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from config import SEED
from preprocessing import load_train, build_preprocessor
from nour_knn import KNNScratch

# 1) Same inputs for both models: split train -> train/validation, fit preprocessing on train part only
X, y = load_train()
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
prep = build_preprocessor(scale=True).fit(X_tr)
A_tr, A_val = prep.transform(X_tr), prep.transform(X_val)
print("Train:", A_tr.shape, "| Validation:", A_val.shape)
print()

for k in [1, 5, 15]:
    # 2) My implementation
    start = time.time()
    mine = KNNScratch(k=k).fit(A_tr, y_tr)
    score_mine = mine.predict_proba(A_val)[:, 1]
    pred_mine = mine.predict(A_val)
    t_mine = time.time() - start

    # 3) scikit-learn with the same settings (brute force, Euclidean distance)
    start = time.time()
    sk = KNeighborsClassifier(n_neighbors=k, algorithm="brute", metric="euclidean").fit(A_tr, y_tr)
    score_sk = sk.predict_proba(A_val)[:, 1]
    pred_sk = sk.predict(A_val)
    t_sk = time.time() - start

    # 4) Compare
    diff_rows = np.where(~np.isclose(score_mine, score_sk))[0]
    print(f"k={k:2d} | same predictions: {np.mean(pred_mine == pred_sk):.2%} "
          f"| same scores: {np.mean(np.isclose(score_mine, score_sk)):.2%} "
          f"| time mine: {t_mine:.2f}s, sklearn: {t_sk:.2f}s")

    # 5) Explain every difference: is it a tie at the k-th neighbour?
    for i in diff_rows:
        d = np.sort(mine._distances_to(A_val[i]))
        tie = np.isclose(d[k - 1], d[k])
        print(f"      row {i}: mine={score_mine[i]:.3f}, sklearn={score_sk[i]:.3f}, "
              f"k-th distance={d[k-1]:.4f}, (k+1)-th distance={d[k]:.4f} -> "
              f"{'TIE (both answers valid)' if tie else 'NOT a tie, check!'}")
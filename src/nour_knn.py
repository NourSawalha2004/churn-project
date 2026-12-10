"""KNN classifier implemented from scratch with NumPy (Nour)."""
import numpy as np


class KNNScratch:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        # KNN does not learn anything: it just stores the training data.
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def _distances_to(self, x):
        # Euclidean distance from ONE sample x to ALL training samples.
        # self.X_train has shape (n_train, n_features), x has shape (n_features,)
        # NumPy broadcasting subtracts x from every row at once.
        diff = self.X_train - x
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.empty(len(X))
        for i, x in enumerate(X):
            d = self._distances_to(x)
            # indices of the k smallest distances
            # (stable sort: ties are broken by training order)
            nearest = np.argsort(d, kind="stable")[: self.k]
            # score = fraction of the k neighbours that churned
            scores[i] = self.y_train[nearest].mean()
        # return 2 columns like scikit-learn: [P(class 0), P(class 1)]
        return np.column_stack([1 - scores, scores])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
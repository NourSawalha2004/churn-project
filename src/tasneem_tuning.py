
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
    validation_curve
)
from sklearn.svm import SVC

from config import SEED, ROOT
from preprocessing import load_train
from tasneem_models import get_models


OUTPUT_DIR = ROOT / "results" / "tasneem"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Hyperparameter search spaces
PARAM_GRIDS = {
    "KNN": {
        "clf__n_neighbors": [3, 5, 11, 21, 31, 51, 101],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2]
    },

    "Naive Bayes": {
    "clf__var_smoothing": [
        1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 0.5, 1.0
    ]
},

    "Decision Tree": {
        "clf__max_depth": [3, 5, 8, 12, None],
        "clf__min_samples_split": [2, 10, 20],
        "clf__min_samples_leaf": [1, 5, 10]
    },

    "Random Forest": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [5, 10, None],
        "clf__min_samples_leaf": [1, 5, 10]
    },

    "Logistic Regression": {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced"]
    },

    "SVM": [
        {
            "clf__kernel": ["linear"],
            "clf__C": [0.1, 1, 10]
        },
        {
            "clf__kernel": ["rbf"],
            "clf__C": [0.1, 1, 10],
            "clf__gamma": ["scale", 0.01, 0.1]
        }
    ]
}


def get_development_split():

    X, y = load_train()

    return train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEED
    )


def plot_validation_curve(
    model, X, y, cv, param_name,
    param_range, model_name, xlabel
):

    train_scores, val_scores = validation_curve(
        model,
        X,
        y,
        param_name=param_name,
        param_range=param_range,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    train_std = train_scores.std(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(9, 6))

    plt.plot(
        param_range, train_mean,
        "o-", label="Training ROC-AUC"
    )

    plt.plot(
        param_range, val_mean,
        "s-", label="Validation ROC-AUC"
    )

    plt.fill_between(
        param_range,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.12
    )

    plt.fill_between(
        param_range,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.12
    )

    plt.xlabel(xlabel)
    plt.ylabel("ROC-AUC")
    plt.title(f"{model_name} - Validation Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_validation_curve"
    )

    plt.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300
    )

    plt.close()

    pd.DataFrame({
        xlabel: param_range,
        "train_auc": train_mean,
        "validation_auc": val_mean,
        "train_std": train_std,
        "validation_std": val_std,
        "gap": train_mean - val_mean
    }).to_csv(
        OUTPUT_DIR / f"{filename}.csv",
        index=False
    )


def main():

    # Reserve validation data for Experiment 4
    X_dev, X_val, y_dev, y_val = (
        get_development_split()
    )

    print("Development samples:", len(X_dev))
    print("Reserved validation samples:", len(X_val))

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    models = get_models()

    # Avoid unnecessary SVM probability estimation
    # during ROC-AUC hyperparameter tuning.
    models["SVM"].set_params(
        clf=SVC(random_state=SEED)
    )

    models["Random Forest"].set_params(
        clf__n_jobs=1
    )

    results = []
    best_params = {}

    for name, params in PARAM_GRIDS.items():

        print(f"\nTuning {name}...", flush=True)

        search = GridSearchCV(
            estimator=models[name],
            param_grid=params,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=True,
            refit=True,
            error_score="raise"
        )

        search.fit(X_dev, y_dev)

        idx = search.best_index_

        train_auc = search.cv_results_[
            "mean_train_score"
        ][idx]

        validation_auc = search.best_score_

        gap = train_auc - validation_auc

        best_params[name] = search.best_params_

        results.append({
            "model": name,
            "best_params": str(search.best_params_),
            "train_auc": train_auc,
            "validation_auc": validation_auc,
            "validation_std": search.cv_results_[
                "std_test_score"
            ][idx],
            "gap": gap
        })

        print("Best parameters:", search.best_params_)
        print(f"Training AUC:   {train_auc:.4f}")
        print(f"Validation AUC: {validation_auc:.4f}")
        print(f"Gap:            {gap:.4f}")

        filename = name.lower().replace(" ", "_")

        pd.DataFrame(search.cv_results_).to_csv(
            OUTPUT_DIR / f"{filename}_grid_search.csv",
            index=False
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_auc",
        ascending=False
    )

    results_df.to_csv(
        OUTPUT_DIR / "tuning_summary.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "best_params.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(best_params, f, indent=4)

    print("\nTUNING SUMMARY")
    print("=" * 60)

    print(
        results_df[
            [
                "model",
                "train_auc",
                "validation_auc",
                "gap"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nGenerating validation curves...")

    plot_validation_curve(
        models["Decision Tree"],
        X_dev,
        y_dev,
        cv,
        "clf__max_depth",
        [1, 2, 3, 5, 8, 12, 16, 25],
        "Decision Tree",
        "Maximum tree depth"
    )

    plot_validation_curve(
        models["KNN"],
        X_dev,
        y_dev,
        cv,
        "clf__n_neighbors",
        [1, 3, 5, 11, 21, 31, 51, 101],
        "KNN",
        "Number of neighbors (K)"
    )

    print("\nExperiment 3 completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

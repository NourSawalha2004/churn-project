
import json
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import SEED
from tasneem_models import get_models
from tasneem_tuning import (
    PARAM_GRIDS,
    OUTPUT_DIR,
    get_development_split
)


def main():

    X_dev, X_val, y_dev, y_val = get_development_split()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    models = get_models()

    summary_path = OUTPUT_DIR / "tuning_summary.csv"
    params_path = OUTPUT_DIR / "best_params.json"

    summary = pd.read_csv(summary_path)

    with open(params_path, encoding="utf-8") as f:
        best_params = json.load(f)

    # Preserve previous results for documentation
    summary.to_csv(
        OUTPUT_DIR / "tuning_summary_before_retuning.csv",
        index=False
    )

    for name in ["KNN", "Naive Bayes"]:

        print(f"\nRetuning {name}...", flush=True)

        old_auc = summary.loc[
            summary["model"] == name,
            "validation_auc"
        ].iloc[0]

        search = GridSearchCV(
            estimator=models[name],
            param_grid=PARAM_GRIDS[name],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=True,
            error_score="raise"
        )

        search.fit(X_dev, y_dev)

        idx = search.best_index_

        train_auc = search.cv_results_[
            "mean_train_score"
        ][idx]

        val_auc = search.best_score_

        val_std = search.cv_results_[
            "std_test_score"
        ][idx]

        gap = train_auc - val_auc

        best_params[name] = search.best_params_

        mask = summary["model"] == name

        summary.loc[mask, "best_params"] = str(
            search.best_params_
        )
        summary.loc[mask, "train_auc"] = train_auc
        summary.loc[mask, "validation_auc"] = val_auc
        summary.loc[mask, "validation_std"] = val_std
        summary.loc[mask, "gap"] = gap

        filename = name.lower().replace(" ", "_")

        pd.DataFrame(search.cv_results_).to_csv(
            OUTPUT_DIR / f"{filename}_expanded_grid_search.csv",
            index=False
        )

        print("Best parameters:", search.best_params_)
        print(f"Old validation AUC: {old_auc:.4f}")
        print(f"New validation AUC: {val_auc:.4f}")
        print(f"Improvement:        {val_auc - old_auc:.4f}")
        print(f"Training AUC:       {train_auc:.4f}")
        print(f"Gap:                {gap:.4f}")

    summary = summary.sort_values(
        "validation_auc",
        ascending=False
    )

    summary.to_csv(summary_path, index=False)

    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    print("\nUPDATED TUNING SUMMARY")
    print("=" * 60)

    print(
        summary[
            ["model", "train_auc", "validation_auc", "gap"]
        ].round(4).to_string(index=False)
    )

    print("\nRetuning completed successfully.")


if __name__ == "__main__":
    main()

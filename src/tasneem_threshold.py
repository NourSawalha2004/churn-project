
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, ConfusionMatrixDisplay

from config import SEED, COST_FN, COST_FP
from evaluate import evaluate, best_threshold
from tasneem_models import get_models
from tasneem_tuning import (
    OUTPUT_DIR,
    get_development_split
)


def prepare_svm(model):

    # Calibrate the complete pipeline to avoid leakage
    model.set_params(
        clf=SVC(
            random_state=SEED
        )
    )

    return model


def calibrate_svm(model):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    return CalibratedClassifierCV(
        estimator=model,
        method="sigmoid",
        cv=cv,
        ensemble=False
    )


def main():

    X_dev, X_val, y_dev, y_val = (
        get_development_split()
    )

    print("Development samples:", len(X_dev))
    print("Validation samples:", len(X_val))

    with open(
        OUTPUT_DIR / "best_params.json",
        encoding="utf-8"
    ) as f:
        best_params = json.load(f)

    models = get_models()

    results = []
    sensitivity_results = []
    saved_scores = {}

    # Include endpoints for always-positive
    # and always-negative decisions
    thresholds = np.linspace(0, 1, 101)
    thresholds = np.append(
        thresholds,
        np.nextafter(1.0, 2.0)
    )

    # ROC curves
    fig_roc, ax_roc = plt.subplots(
        figsize=(9, 7)
    )

    # Confusion matrices
    fig_cm, axes = plt.subplots(
        2, 4, figsize=(17, 9)
    )

    axes = axes.ravel()

    # Threshold cost curves
    fig_cost, ax_cost = plt.subplots(
        figsize=(10, 7)
    )

    for i, (name, model) in enumerate(
        models.items()
    ):

        print(f"\nEvaluating {name}...", flush=True)

        if name == "SVM":
            model = prepare_svm(model)

        # Evaluate before tuning
        if name == "SVM":
            initial_model = calibrate_svm(model)
        else:
            initial_model = model

        initial_model.fit(X_dev, y_dev)

        initial_scores = initial_model.predict_proba(
            X_val
        )[:, 1]

        initial_metrics = evaluate(
            y_val,
            initial_scores,
            threshold=0.5
        )

        results.append({
            "model": name,
            "stage": "Before tuning",
            "threshold": 0.5,
            **initial_metrics
        })

        # Apply optimized hyperparameters
        if name in best_params:
            model.set_params(
                **best_params[name]
            )

        if name == "SVM":
            model = calibrate_svm(model)

        model.fit(X_dev, y_dev)

        scores = model.predict_proba(
            X_val
        )[:, 1]

        saved_scores[name] = scores

        # Tuned model at default threshold
        default_metrics = evaluate(
            y_val,
            scores,
            threshold=0.5
        )

        results.append({
            "model": name,
            "stage": "After tuning",
            "threshold": 0.5,
            **default_metrics
        })

        # Optimize threshold on validation only
        threshold, cost = best_threshold(
            y_val,
            scores,
            thresholds=thresholds
        )

        optimized_metrics = evaluate(
            y_val,
            scores,
            threshold=threshold
        )

        results.append({
            "model": name,
            "stage": "Optimized threshold",
            "threshold": threshold,
            **optimized_metrics
        })

        print(f"Best threshold: {threshold:.4f}")

        print(
            f"Recall: "
            f"{optimized_metrics['recall']:.4f}"
        )

        print(
            f"F1: "
            f"{optimized_metrics['f1']:.4f}"
        )

        print(
            f"ROC-AUC: "
            f"{optimized_metrics['roc_auc']:.4f}"
        )

        print(
            f"Cost/customer before threshold: "
            f"{default_metrics['cost_per_customer']:.4f}"
        )

        print(
            f"Cost/customer after threshold: "
            f"{optimized_metrics['cost_per_customer']:.4f}"
        )

        # ROC curve
        fpr, tpr, _ = roc_curve(
            y_val, scores
        )

        ax_roc.plot(
            fpr,
            tpr,
            label=(
                f"{name} "
                f"(AUC={optimized_metrics['roc_auc']:.3f})"
            )
        )

        # Confusion matrix at optimized threshold
        predictions = (
            scores >= threshold
        ).astype(int)

        ConfusionMatrixDisplay.from_predictions(
            y_val,
            predictions,
            labels=[0, 1],
            display_labels=["Stay", "Churn"],
            cmap="Blues",
            colorbar=False,
            ax=axes[i]
        )

        axes[i].set_title(
            f"{name}\nThreshold={threshold:.2f}"
        )

        # Evaluate each candidate threshold
        curve_rows = []

        for t in thresholds:

            metrics = evaluate(
                y_val,
                scores,
                threshold=t
            )

            curve_rows.append({
                "threshold": t,
                **metrics
            })

        curve_df = pd.DataFrame(curve_rows)

        filename = name.lower().replace(" ", "_")

        curve_df.to_csv(
            OUTPUT_DIR /
            f"{filename}_threshold_curve.csv",
            index=False
        )

        ax_cost.plot(
            curve_df["threshold"],
            curve_df["cost_per_customer"],
            label=name
        )

        # Sensitivity analysis:
        # change FN cost without modifying config.py
        for fn_cost in [3, 5, 10]:

            costs = (
                fn_cost * curve_df["fn"]
                + COST_FP * curve_df["fp"]
            )

            idx = costs.idxmin()
            row = curve_df.loc[idx]

            sensitivity_results.append({
                "model": name,
                "fn_cost": fn_cost,
                "fp_cost": COST_FP,
                "threshold": row["threshold"],
                "recall": row["recall"],
                "precision": row["precision"],
                "fn": int(row["fn"]),
                "fp": int(row["fp"]),
                "total_cost": costs.loc[idx],
                "cost_per_customer": (
                    costs.loc[idx] / len(y_val)
                )
            })

    # Save ROC curves
    ax_roc.plot(
        [0, 1], [0, 1], "k--",
        label="Random classifier"
    )

    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves - Validation Set")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)

    fig_roc.tight_layout()
    fig_roc.savefig(
        OUTPUT_DIR / "roc_curves.png",
        dpi=300
    )

    # Save confusion matrices
    axes[-1].axis("off")

    fig_cm.suptitle(
        "Confusion Matrices at Optimized Thresholds"
    )

    fig_cm.tight_layout()
    fig_cm.savefig(
        OUTPUT_DIR / "confusion_matrices.png",
        dpi=300
    )

    # Save threshold-cost curves
    ax_cost.set_xlabel("Decision Threshold")
    ax_cost.set_ylabel("Cost per Customer")
    ax_cost.set_title(
        "Decision Threshold vs. Error Cost"
    )

    ax_cost.legend()
    ax_cost.grid(alpha=0.3)

    fig_cost.tight_layout()
    fig_cost.savefig(
        OUTPUT_DIR / "threshold_cost_curves.png",
        dpi=300
    )

    plt.close("all")

    # Save all evaluation results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    sensitivity_df = pd.DataFrame(
        sensitivity_results
    )

    sensitivity_df.to_csv(
        OUTPUT_DIR / "cost_sensitivity.csv",
        index=False
    )

    # Save validation predictions
    scores_df = pd.DataFrame({
        "actual": y_val,
        **saved_scores
    })

    scores_df.to_csv(
        OUTPUT_DIR / "validation_scores.csv",
        index=False
    )

    # Compare optimized models
    final_results = results_df[
        results_df["stage"] == "Optimized threshold"
    ].sort_values("cost_per_customer")

    final_results.to_csv(
        OUTPUT_DIR / "optimized_models.csv",
        index=False
    )

    columns = [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "fp",
        "fn",
        "cost_per_customer"
    ]

    print("\nOPTIMIZED MODEL COMPARISON")
    print("=" * 80)

    print(
        final_results[columns]
        .round(4)
        .to_string(index=False)
    )

    # Select best actual classifier,
    # excluding the reference baseline
    candidates = final_results[
        final_results["model"] != "Baseline"
    ]

    best = candidates.iloc[0]

    selection = {
        "model": best["model"],
        "threshold": float(best["threshold"]),
        "parameters": best_params[best["model"]],
        "validation_cost_per_customer": float(
            best["cost_per_customer"]
        ),
        "validation_roc_auc": float(
            best["roc_auc"]
        )
    }

    with open(
        OUTPUT_DIR / "selected_model.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(selection, f, indent=4)

    print("\nSELECTED MODEL")
    print(json.dumps(selection, indent=4))

    print("\nExperiment 4 completed successfully.")


if __name__ == "__main__":
    main()


import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import load_test
from evaluate import evaluate
from tasneem_models import get_models
from tasneem_tuning import (
    OUTPUT_DIR,
    get_development_split
)


def analyze_group(df, feature):

    rows = []

    for value, group in df.groupby(
        feature, observed=True, dropna=False
    ):

        counts = group["error_type"].value_counts()

        tp = int(counts.get("TP", 0))
        tn = int(counts.get("TN", 0))
        fp = int(counts.get("FP", 0))
        fn = int(counts.get("FN", 0))

        n = len(group)

        rows.append({
            "feature": feature,
            "group": str(value),
            "customers": n,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,

            "churn_rate": (
                (tp + fn) / n
            ),

            "error_rate": (
                (fp + fn) / n
            ),

            "false_positive_rate": (
                fp / (fp + tn)
                if fp + tn > 0 else np.nan
            ),

            "false_negative_rate": (
                fn / (fn + tp)
                if fn + tp > 0 else np.nan
            ),

            "cost_per_customer": (
                (5 * fn + fp) / n
            )
        })

    return pd.DataFrame(rows)


def main():

    # Load the fixed model selection
    with open(
        OUTPUT_DIR / "selected_model.json",
        encoding="utf-8"
    ) as f:

        selection = json.load(f)

    model_name = selection["model"]
    threshold = selection["threshold"]

    # Reproduce the selected model
    X_dev, X_val, y_dev, y_val = (
        get_development_split()
    )

    model = get_models()[model_name]

    model.set_params(
        **selection["parameters"]
    )

    model.fit(X_dev, y_dev)

    # Verify validation reproducibility
    val_scores = model.predict_proba(
        X_val
    )[:, 1]

    val_metrics = evaluate(
        y_val,
        val_scores,
        threshold=threshold
    )

    if not np.isclose(
        val_metrics["cost_per_customer"],
        selection["validation_cost_per_customer"]
    ):
        raise RuntimeError(
            "Validation reproducibility check failed."
        )

    # Load holdout test data
    X_test, y_test = load_test()

    scores = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        scores >= threshold
    ).astype(int)

    # Build an error analysis dataset
    df = X_test.copy().reset_index(drop=True)

    df["actual"] = np.asarray(y_test)
    df["predicted"] = predictions
    df["churn_score"] = scores

    df["error_type"] = np.select(
        [
            (df["actual"] == 1)
            & (df["predicted"] == 1),

            (df["actual"] == 0)
            & (df["predicted"] == 0),

            (df["actual"] == 0)
            & (df["predicted"] == 1),

            (df["actual"] == 1)
            & (df["predicted"] == 0)
        ],
        ["TP", "TN", "FP", "FN"],
        default="Unknown"
    )

    # Check consistency with Experiment 5
    counts = df["error_type"].value_counts()

    expected = {
        "TP": 330,
        "TN": 628,
        "FP": 407,
        "FN": 44
    }

    for key, value in expected.items():

        if counts.get(key, 0) != value:

            raise RuntimeError(
                f"Unexpected count for {key}"
            )

    print("\nERROR COUNTS")
    print("=" * 60)
    print(counts.to_string())

    # Create tenure groups
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 months",
            "13-24 months",
            "25-48 months",
            "49-72 months"
        ]
    )

    # Create monthly charge groups
    df["charge_group"] = pd.cut(
        df["MonthlyCharges"],
        bins=[-np.inf, 35, 70, np.inf],
        labels=[
            "Low (<=35)",
            "Medium (35-70)",
            "High (>70)"
        ]
    )

    features = [
        "Contract",
        "tenure_group",
        "charge_group",
        "InternetService",
        "TechSupport",
        "PaymentMethod"
    ]

    tables = []

    # Calculate subgroup error metrics
    for feature in features:

        table = analyze_group(df, feature)
        tables.append(table)

        print(f"\nANALYSIS BY {feature}")
        print("=" * 80)

        columns = [
            "group",
            "customers",
            "FP",
            "FN",
            "false_positive_rate",
            "false_negative_rate",
            "cost_per_customer"
        ]

        print(
            table[columns]
            .round(4)
            .to_string(index=False)
        )

    summary = pd.concat(
        tables,
        ignore_index=True
    )

    # Compare numerical feature averages
    numeric_summary = df.groupby(
        "error_type"
    )[
        [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "churn_score"
        ]
    ].agg(["mean", "median", "std"])

    print("\nNUMERICAL FEATURE SUMMARY")
    print("=" * 80)
    print(numeric_summary.round(4))

    # Save detailed results
    summary.to_csv(
        OUTPUT_DIR / "error_group_summary.csv",
        index=False
    )

    numeric_summary.to_csv(
        OUTPUT_DIR / "error_numeric_summary.csv"
    )

    df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    df[df["error_type"] == "FP"].to_csv(
        OUTPUT_DIR / "false_positives.csv",
        index=False
    )

    df[df["error_type"] == "FN"].to_csv(
        OUTPUT_DIR / "false_negatives.csv",
        index=False
    )

    # Plot subgroup error rates
    for feature in [
        "Contract",
        "tenure_group",
        "charge_group"
    ]:

        subset = summary[
            summary["feature"] == feature
        ]

        x = np.arange(len(subset))
        width = 0.35

        plt.figure(figsize=(10, 6))

        plt.bar(
            x - width / 2,
            subset["false_positive_rate"],
            width,
            label="False Positive Rate"
        )

        plt.bar(
            x + width / 2,
            subset["false_negative_rate"],
            width,
            label="False Negative Rate"
        )

        plt.xticks(
            x,
            subset["group"],
            rotation=15
        )

        plt.ylabel("Error Rate")
        plt.ylim(0, 1)
        plt.title(f"Classification Errors by {feature}")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"error_by_{feature.lower()}.png",
            dpi=300
        )

        plt.close()

    # Plot predicted score distributions
    plt.figure(figsize=(10, 6))

    bins = np.linspace(0, 1, 31)

    for error_type in ["TP", "TN", "FP", "FN"]:

        subset = df[
            df["error_type"] == error_type
        ]

        plt.hist(
            subset["churn_score"],
            bins=bins,
            alpha=0.45,
            label=error_type,
            density=True
        )

    plt.axvline(
        threshold,
        color="black",
        linestyle="--",
        label=f"Threshold = {threshold}"
    )

    plt.xlabel("Predicted Churn Score")
    plt.ylabel("Density")
    plt.title("Churn Score Distribution by Prediction Outcome")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "error_score_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nERROR ANALYSIS COMPLETED")
    print("Model:", model_name)
    print("Threshold:", threshold)
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

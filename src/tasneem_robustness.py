
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import SEED, NUMERIC_FEATURES
from preprocessing import load_test
from evaluate import evaluate
from tasneem_models import get_models

from tasneem_tuning import (
    OUTPUT_DIR,
    get_development_split
)


REPEATS = 5

MISSING_LEVELS = [0.05, 0.10, 0.20, 0.30]
NOISE_LEVELS = [0.05, 0.10, 0.20, 0.30]
SHIFT_LEVELS = [0.60, 0.75, 0.90]


# Simulate randomly missing feature values
def add_missing_values(X, rate, rng):

    X_modified = X.copy(deep=True)

    for col in X_modified.columns:

        mask = rng.random(len(X_modified)) < rate

        if pd.api.types.is_numeric_dtype(
            X_modified[col]
        ):
            X_modified[col] = (
                X_modified[col].astype(float)
            )

        X_modified.loc[mask, col] = np.nan

    return X_modified


# Add Gaussian measurement noise
def add_noise(X, rate, rng, train_std):

    X_modified = X.copy(deep=True)

    for col in NUMERIC_FEATURES:

        noise = rng.normal(
            loc=0,
            scale=rate * train_std[col],
            size=len(X_modified)
        )

        X_modified[col] = (
            X_modified[col].astype(float) + noise
        )

        # Prevent negative charges or tenure
        X_modified[col] = (
            X_modified[col].clip(lower=0)
        )

        if col == "tenure":

            X_modified[col] = (
                X_modified[col]
                .round()
                .clip(upper=72)
            )

    return X_modified


# Simulate a different customer population
def distribution_shift(X, y, target_ratio, rng):

    monthly = np.where(
        X["Contract"].to_numpy() == "Month-to-month"
    )[0]

    other = np.where(
        X["Contract"].to_numpy() != "Month-to-month"
    )[0]

    n = len(X)

    n_monthly = int(round(n * target_ratio))
    n_other = n - n_monthly

    monthly_indices = rng.choice(
        monthly,
        size=n_monthly,
        replace=True
    )

    other_indices = rng.choice(
        other,
        size=n_other,
        replace=True
    )

    indices = np.concatenate([
        monthly_indices,
        other_indices
    ])

    rng.shuffle(indices)

    return (
        X.iloc[indices].reset_index(drop=True),
        y[indices]
    )


def evaluate_scenario(
    model, X, y, threshold,
    scenario, level, repeat
):

    scores = model.predict_proba(X)[:, 1]

    metrics = evaluate(
        y,
        scores,
        threshold=threshold
    )

    return {
        "scenario": scenario,
        "level": level,
        "repeat": repeat,
        "churn_rate": float(np.mean(y)),
        **metrics
    }


def main():

    # Read the fixed selection from Experiment 4
    with open(
        OUTPUT_DIR / "selected_model.json",
        encoding="utf-8"
    ) as f:

        selection = json.load(f)

    model_name = selection["model"]
    threshold = selection["threshold"]
    parameters = selection["parameters"]

    if model_name != "Random Forest":
        raise ValueError(
            "Expected the selected Random Forest."
        )

    # Reproduce the Experiment 4 model
    X_dev, X_val, y_dev, y_val = (
        get_development_split()
    )

    model = get_models()[model_name]

    model.set_params(**parameters)
    model.fit(X_dev, y_dev)

    # Verify the selected model on validation
    val_scores = model.predict_proba(
        X_val
    )[:, 1]

    val_metrics = evaluate(
        y_val,
        val_scores,
        threshold=threshold
    )

    expected_cost = selection[
        "validation_cost_per_customer"
    ]

    if not np.isclose(
        val_metrics["cost_per_customer"],
        expected_cost
    ):
        raise RuntimeError(
            "Validation result differs from "
            "Experiment 4. Check reproducibility."
        )

    # Access holdout test data after selection
    X_test, y_test = load_test()

    # Noise scale estimated from development only
    train_std = X_dev[
        NUMERIC_FEATURES
    ].std()

    results = []

    print("Selected model:", model_name)
    print("Fixed threshold:", threshold)
    print("Development samples:", len(X_dev))
    print("Test samples:", len(X_test))

    print("\nEvaluating clean test data...")

    clean = evaluate_scenario(
        model,
        X_test,
        y_test,
        threshold,
        "Clean",
        0,
        0
    )

    results.append(clean)

    # Missing values experiments
    for rate in MISSING_LEVELS:

        print(
            f"Missing values: {rate:.0%}",
            flush=True
        )

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                SEED + 1000 + repeat
            )

            X_modified = add_missing_values(
                X_test,
                rate,
                rng
            )

            results.append(
                evaluate_scenario(
                    model,
                    X_modified,
                    y_test,
                    threshold,
                    "Missing Values",
                    rate,
                    repeat + 1
                )
            )

    # Noise experiments
    for rate in NOISE_LEVELS:

        print(
            f"Gaussian noise: {rate:.0%}",
            flush=True
        )

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                SEED + 2000 + repeat
            )

            X_modified = add_noise(
                X_test,
                rate,
                rng,
                train_std
            )

            results.append(
                evaluate_scenario(
                    model,
                    X_modified,
                    y_test,
                    threshold,
                    "Gaussian Noise",
                    rate,
                    repeat + 1
                )
            )

    # Distribution shift experiments
    original_ratio = (
        X_test["Contract"] == "Month-to-month"
    ).mean()

    print(
        "\nOriginal monthly contract ratio:",
        round(original_ratio, 4)
    )

    for ratio in SHIFT_LEVELS:

        print(
            f"Monthly contract ratio: {ratio:.0%}",
            flush=True
        )

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                SEED + 3000 + repeat
            )

            X_shifted, y_shifted = (
                distribution_shift(
                    X_test,
                    y_test,
                    ratio,
                    rng
                )
            )

            results.append(
                evaluate_scenario(
                    model,
                    X_shifted,
                    y_shifted,
                    threshold,
                    "Distribution Shift",
                    ratio,
                    repeat + 1
                )
            )

    # Save individual experiment runs
    raw = pd.DataFrame(results)

    raw.to_csv(
        OUTPUT_DIR / "robustness_all_runs.csv",
        index=False
    )

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "cost_per_customer",
        "fp",
        "fn",
        "churn_rate"
    ]

    # Calculate means and standard deviations
    summary = raw.groupby(
        ["scenario", "level"]
    )[metrics].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary["cost_change"] = (
        summary["cost_per_customer_mean"]
        - clean["cost_per_customer"]
    )

    summary["auc_drop"] = (
        clean["roc_auc"]
        - summary["roc_auc_mean"]
    )

    summary["recall_drop"] = (
        clean["recall"]
        - summary["recall_mean"]
    )

    summary.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False
    )

    # Generate robustness plots
    for scenario in [
        "Missing Values",
        "Gaussian Noise",
        "Distribution Shift"
    ]:

        subset = summary[
            summary["scenario"] == scenario
        ].sort_values("level")

        x = subset["level"] * 100

        if scenario == "Distribution Shift":
            xlabel = "Monthly contract share (%)"
        elif scenario == "Gaussian Noise":
            xlabel = "Noise (% of training std)"
        else:
            xlabel = "Missing feature rate (%)"

        filename = (
            scenario.lower().replace(" ", "_")
        )

        # Performance metrics
        plt.figure(figsize=(9, 6))

        for metric in ["recall", "f1", "roc_auc"]:

            plt.errorbar(
                x,
                subset[f"{metric}_mean"],
                yerr=subset[f"{metric}_std"],
                marker="o",
                capsize=4,
                label=metric.upper()
            )

            plt.axhline(
                clean[metric],
                linestyle="--",
                alpha=0.4
            )

        plt.xlabel(xlabel)
        plt.ylabel("Performance")
        plt.title(
            f"Robustness - {scenario}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{filename}_performance.png",
            dpi=300
        )

        plt.close()

        # Cost plot
        plt.figure(figsize=(9, 6))

        plt.errorbar(
            x,
            subset["cost_per_customer_mean"],
            yerr=subset["cost_per_customer_std"],
            marker="o",
            capsize=4,
            label="Perturbed data"
        )

        plt.axhline(
            clean["cost_per_customer"],
            linestyle="--",
            label="Clean test reference"
        )

        plt.xlabel(xlabel)
        plt.ylabel("Cost per customer")

        plt.title(
            f"Error Cost - {scenario}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{filename}_cost.png",
            dpi=300
        )

        plt.close()

    print("\nCLEAN TEST RESULTS")
    print("=" * 65)

    for key, value in clean.items():
        print(f"{key}: {value}")

    print("\nROBUSTNESS SUMMARY")
    print("=" * 65)

    columns = [
        "scenario",
        "level",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "cost_per_customer_mean",
        "cost_change",
        "auc_drop"
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nExperiment 5 completed successfully.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

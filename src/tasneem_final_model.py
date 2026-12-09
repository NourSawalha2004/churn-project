
import json
import joblib
import numpy as np
import pandas as pd

from config import (
    MODEL_PATH,
    THRESHOLD_PATH,
    ALL_FEATURES
)

from preprocessing import load_test
from evaluate import evaluate
from tasneem_models import get_models

from tasneem_tuning import (
    OUTPUT_DIR,
    get_development_split
)


def main():

    # Load the selected model configuration
    with open(
        OUTPUT_DIR / "selected_model.json",
        encoding="utf-8"
    ) as f:
        selection = json.load(f)

    model_name = selection["model"]
    threshold = float(selection["threshold"])
    parameters = selection["parameters"]

    print("Selected model:", model_name)
    print("Selected threshold:", threshold)
    print("Parameters:", parameters)

    # Reproduce the evaluated model
    X_dev, X_val, y_dev, y_val = (
        get_development_split()
    )

    model = get_models()[model_name]
    model.set_params(**parameters)

    print("\nTraining final model...")

    model.fit(X_dev, y_dev)

    # Verify validation performance
    val_scores = model.predict_proba(X_val)[:, 1]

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

    # Verify consistency with the previous test results
    X_test, y_test = load_test()

    test_scores = model.predict_proba(X_test)[:, 1]

    test_metrics = evaluate(
        y_test,
        test_scores,
        threshold=threshold
    )

    expected_counts = {
        "tn": 628,
        "fp": 407,
        "fn": 44,
        "tp": 330
    }

    for key, expected in expected_counts.items():

        if test_metrics[key] != expected:

            raise RuntimeError(
                f"Unexpected test result for {key}"
            )

    print("Previous test results reproduced successfully.")

    # Create destination directories
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    THRESHOLD_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the complete preprocessing and model pipeline
    joblib.dump(
        model,
        MODEL_PATH,
        compress=3
    )

    # Save the decision threshold
    threshold_data = {
        "model": model_name,
        "threshold": threshold,
        "cost_fn": 5,
        "cost_fp": 1,
        "score_calibrated": False,
        "note": "Threshold selected using validation data."
    }

    with open(
        THRESHOLD_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            threshold_data,
            f,
            indent=4
        )

    print("\nModel saved to:", MODEL_PATH)
    print("Threshold saved to:", THRESHOLD_PATH)

    # Reload the saved artifacts
    loaded_model = joblib.load(MODEL_PATH)

    with open(
        THRESHOLD_PATH,
        encoding="utf-8"
    ) as f:

        loaded_threshold = json.load(f)["threshold"]

    # Verify saved model predictions
    loaded_scores = loaded_model.predict_proba(
        X_test
    )[:, 1]

    if not np.allclose(test_scores, loaded_scores):

        raise RuntimeError(
            "Saved model predictions do not match."
        )

    if not np.isclose(threshold, loaded_threshold):

        raise RuntimeError(
            "Saved threshold does not match."
        )

    print("\nSaved model verification: PASSED")
    print("Saved threshold verification: PASSED")

    # Simulate a single customer prediction
    sample = X_test.iloc[[0]][ALL_FEATURES].copy()

    sample_score = float(
        loaded_model.predict_proba(sample)[0, 1]
    )

    sample_prediction = int(
        sample_score >= loaded_threshold
    )

    print("\nSINGLE CUSTOMER PREDICTION")
    print("=" * 60)
    print("Churn score:", round(sample_score, 4))

    print(
        "Prediction:",
        "Churn" if sample_prediction == 1
        else "No Churn"
    )

    print("Actual class:", int(y_test[0]))

    # Save final test metrics
    pd.DataFrame([
        {
            "model": model_name,
            "threshold": threshold,
            **test_metrics
        }
    ]).to_csv(
        OUTPUT_DIR / "final_test_metrics.csv",
        index=False
    )

    print("\nFINAL TEST METRICS")
    print("=" * 60)

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nModel size:")

    print(
        round(
            MODEL_PATH.stat().st_size / 1024,
            2
        ),
        "KB"
    )

    print("\nFINAL MODEL EXPORT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()

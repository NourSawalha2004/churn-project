
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from config import SEED, ROOT
from preprocessing import load_train, build_preprocessor
from evaluate import evaluate


# Define all classifiers
def get_models():
    return {
        "Baseline": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", DummyClassifier(strategy="most_frequent"))
        ]),

        "KNN": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", KNeighborsClassifier(n_neighbors=5))
        ]),

        "Naive Bayes": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", GaussianNB())
        ]),

        "Decision Tree": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", DecisionTreeClassifier(random_state=SEED))
        ]),

        "Random Forest": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                random_state=SEED,
                n_jobs=-1
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", LogisticRegression(
                max_iter=1000,
                random_state=SEED
            ))
        ]),

        "SVM": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", SVC(
                kernel="rbf",
                C=1.0,
                probability=True,
                random_state=SEED
            ))
        ])
    }


def main():

    # Load training data only
    X, y = load_train()

    # Fixed stratified 5-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    models = get_models()
    results = []

    print("Training samples:", len(X))
    print("Number of features:", X.shape[1])
    print("=" * 60)

    for name, model in models.items():

        print(f"Evaluating {name}...", flush=True)

        # Out-of-fold predictions
        scores = cross_val_predict(
            model,
            X,
            y,
            cv=cv,
            method="predict_proba"
        )[:, 1]

        # Evaluate using the default threshold
        metrics = evaluate(
            y,
            y_score=scores,
            threshold=0.5
        )

        results.append({
            "model": name,
            **metrics
        })

    # Convert results into a table
    results_df = pd.DataFrame(results)

    # Sort by cost (lower is better)
    results_df = results_df.sort_values(
        "cost_per_customer"
    )

    # Display all important metrics
    columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "cost_per_customer"
    ]

    print("\nINITIAL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    # Save results for the technical report
    output_dir = ROOT / "results" / "tasneem"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "initial_models.csv"
    results_df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

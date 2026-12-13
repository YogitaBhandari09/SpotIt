
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


DATA_PATH = Path("outputs/ml_dataset.csv")
MODEL_PATH = Path("outputs/spotit_classifier.joblib")

FEATURES = [
    "area",
    "perimeter",
    "circularity",
    "aspect_ratio",
    "solidity"
]


def main():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["label"]

    print("\nSPOTIT - MODEL TRAINING")
    print("=" * 55)

    print("Total samples:", len(df))
    print("Features:", FEATURES)

    # Split data into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Baseline: always predict the majority class.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)
    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    # Build the ML pipeline.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train model.
    model.fit(X_train, y_train)

    # Make predictions.
    predictions = model.predict(X_test)

    # Evaluate model.
    accuracy = accuracy_score(y_test, predictions)

    print("\nMODEL PERFORMANCE")
    print("-" * 55)

    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Model accuracy:    {accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["apple", "orange"]
    ))

    # Save trained model.
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()

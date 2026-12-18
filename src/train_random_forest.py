
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "temporal_dataset"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

VARIANT = "full"

def calculate_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Confusion_Matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


def main():
    print("=" * 65)
    print("RANDOM FOREST BASELINE")
    print("=" * 65)

    # Load normalized features.
    X = np.load(
        DATA / f"transaction_features_{VARIANT}_normalized.npy",
        mmap_mode="r"
    )

    labels = np.load(
        DATA / "transaction_labels.npy"
    )

    splits = np.load(
        DATA / "supervised_split_indices.npz"
    )

    train_idx = splits["train_indices"]
    val_idx = split["validation_indices"]
    test_idx = splits["test_indices"]

    # Binary labels: illicit=1, licit=0.
    y = (labels == 1).astype(np.int8)

    X_train = np.asarray(X[train_idx], dtype=np.float32)
    X_val = np.asarray(X[val_idx], dtype=np.float32)
    X_test = np.asarray(X[test_idx], dtype=np.float32)

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    print("\nDataset shapes:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    print("\nTraining class distribution:")
    print("Illicit:", int((y_train == 1).sum()))
    print("Licit:", int((y_train == 0).sum()))

    # Train Random Forest.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    print("\nGenerating validation predictions...")
    val_probabilities = model.predict_proba(X_val)[:, 1]

    # Select threshold using validation F1 only.
    thresholds = np.arange(0.10, 0.91, 0.01)

    threshold_scores = [
        f1_score(
            y_val,
            (val_probabilities >= threshold).astype(int),
            zero_division=0
        )
        for threshold in thresholds
    ]

    best_index = int(np.argmax(threshold_scores))
    best_threshold = float(thresholds[best_index])

    print("\nBest validation threshold:", best_threshold)
    print("Validation F1:", threshold_scores[best_index])

    val_metrics = calculate_metrics(
        y_val,
        val_probabilities,
        best_threshold
    )

    print("\nValidation metrics:")
    for key, value in val_metrics.items():
        print(f"{key}: {value}")

    # Evaluate the test set only after threshold selection.
    print("\nGenerating test predictions...")
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold
    )

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            (test_probabilities >= best_threshold).astype(int),
            target_names=["Licit", "Illicit"],
            zero_division=0
        )
    )

    # Save model.
    model_path = MODELS / f"random_forest_{VARIANT}.joblib"
    joblib.dump(model, model_path)

    # Save results.
    results = {
        "Model": "Random Forest",
        "Feature_Variant": VARIANT,
        "Features": X.shape[1],
        "Threshold": best_threshold,
        **{
            key: value
            for key, value in test_metrics.items()
            if key != "Confusion_Matrix"
        }
    }

    results_path = RESULTS / f"random_forest_{VARIANT}.csv"

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False
    )

    print("\nModel saved:", model_path)
    print("Results saved:", results_path)
    print("\nRandom Forest experiment completed!")


if __name__ == "__main__":
    main()

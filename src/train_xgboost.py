
import os
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

TEMPORAL_DIR = os.path.join(
    PROCESSED_DIR, "temporal_dataset"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
FEATURE_VARIANTS = {
    "local_only": "transaction_features_local_only_normalized.npy",
    "local_plus_other": "transaction_features_local_plus_other_normalized.npy",
    "full": "transaction_features_full_normalized.npy"
}

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ============================================================
# LOAD LABELS AND SPLITS
# ============================================================

print("=" * 65)
print("XGBOOST BASELINE")
print("=" * 65)

TEMPORAL_DIR = os.path.join(
    PROCESSED_DIR, "temporal_dataset"
)

labels = np.load(
    os.path.join(TEMPORAL_DIR, "transaction_labels.npy")
)

split = np.load(
    os.path.join(TEMPORAL_DIR, "supervised_split_indices.npz")
)

train_idx = split["train_indices"]
val_idx = split["validation_indices"]
test_idx = split["test_indices"]

# Binary labels:
# Illicit (1) -> 1
# Licit (2)   -> 0

y = (labels == 1).astype(np.int32)

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

print("\nDataset split sizes:")
print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Testing:", len(test_idx))

print("\nTraining class distribution:")
print("Illicit:", int(np.sum(y_train == 1)))
print("Licit:", int(np.sum(y_train == 0)))

# Calculate class imbalance ratio using training data only.
scale_pos_weight = (
    np.sum(y_train == 0) / np.sum(y_train == 1)
)

print("\nScale positive weight:", round(scale_pos_weight, 4))

# ============================================================
# THRESHOLD SELECTION
# ============================================================

def find_best_threshold(y_true, probabilities):

    thresholds = np.arange(0.10, 0.91, 0.01)

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold, best_f1


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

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


# ============================================================
# TRAIN EACH FEATURE VARIANT
# ============================================================

all_results = []

for variant, filename in FEATURE_VARIANTS.items():

    print("\n" + "=" * 65)
    print("FEATURE VARIANT:", variant.upper())
    print("=" * 65)

    feature_path = os.path.join(TEMPORAL_DIR, filename)

    X = np.load(feature_path, mmap_mode="r")

    print("\nFeature matrix shape:", X.shape)

    X_train = X[train_idx]
    X_val = X[val_idx]
    X_test = X[test_idx]

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=8,
        random_state=42
    )

    print("\nTraining XGBoost...")

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    print("Best iteration:", model.best_iteration)

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nGenerating validation predictions...")

    val_probabilities = model.predict_proba(X_val)[:, 1]

    best_threshold, best_val_f1 = find_best_threshold(
        y_val,
        val_probabilities
    )

    val_metrics = evaluate_model(
        y_val,
        val_probabilities,
        best_threshold
    )

    print("\nBest validation threshold:", best_threshold)
    print("Validation F1:", best_val_f1)

    print("\nValidation metrics:")

    for metric, value in val_metrics.items():
        print(f"{metric}: {value}")

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    print("\nGenerating test predictions...")

    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = evaluate_model(
        y_test,
        test_probabilities,
        best_threshold
    )

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS:", variant.upper())
    print("=" * 65)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            target_names=["Licit", "Illicit"],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        f"xgboost_{variant}.json"
    )

    model.save_model(model_path)

    print("Model saved:", model_path)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    result = {
        "Model": "XGBoost",
        "Feature_Variant": variant,
        "Feature_Count": X.shape[1],
        "Best_Iteration": model.best_iteration,
        "Best_Threshold": best_threshold,
        "Validation_F1": best_val_f1
    }

    result.update(test_metrics)

    all_results.append(result)

    del X, X_train, X_val, X_test
    del model

# ============================================================
# SAVE COMPARISON RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_path = os.path.join(
    RESULT_DIR,
    "xgboost_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 65)
print("XGBOOST EXPERIMENTS COMPLETED")
print("=" * 65)

print("\nFinal comparison:")
print(
    results_df[
        [
            "Feature_Variant",
            "PR_AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "F1"
        ]
    ].to_string(index=False)
)

print("\nResults saved:", results_path)

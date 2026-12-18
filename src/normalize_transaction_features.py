
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "temporal_dataset"

VARIANTS = [
    "local_only",
    "local_plus_other",
    "full"
]

# Transaction time steps
transaction_time = np.load(
    DATA / "transaction_time.npy"
)

# Fit preprocessing only on training-period transactions.
train_fit_mask = (
    (transaction_time >= 1)
    & (transaction_time <= 29)
)

train_fit_indices = np.flatnonzero(train_fit_mask)

print("=" * 65)
print("TRAINING-ONLY FEATURE NORMALIZATION")
print("=" * 65)

print("Training-period transactions:", len(train_fit_indices))
print("Validation transactions:", int(
    ((transaction_time >= 30) & (transaction_time <= 39)).sum()
))
print("Test transactions:", int(
    ((transaction_time >= 40) & (transaction_time <= 49)).sum()
))


for variant in VARIANTS:

    print("\n" + "-" * 60)
    print("Processing:", variant)

    input_path = DATA / f"transaction_features_{variant}.npy"

    X = np.load(input_path, mmap_mode="r")

    print("Input shape:", X.shape)

    # Fit median imputation on training-period data only.
    imputer = SimpleImputer(strategy="median")

    X_train = np.asarray(
        X[train_fit_indices],
        dtype=np.float32
    )

    X_train_imputed = imputer.fit_transform(X_train)

    # Fit scaler only on training-period data.
    scaler = StandardScaler()

    scaler.fit(X_train_imputed)

    # Transform the complete feature matrix in batches.
    output_path = DATA / f"transaction_features_{variant}_normalized.npy"

    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=X.shape
    )

    batch_size = 20000

    for start in range(0, len(X), batch_size):

        end = min(start + batch_size, len(X))

        batch = np.asarray(
            X[start:end],
            dtype=np.float32
        )

        batch = imputer.transform(batch)
        batch = scaler.transform(batch)

        output[start:end] = batch.astype(np.float32)

        print(f"Processed rows {start} to {end}")

    output.flush()

    # Save fitted preprocessing objects.
    joblib.dump(
        imputer,
        DATA / f"{variant}_imputer.joblib"
    )

    joblib.dump(
        scaler,
        DATA / f"{variant}_scaler.joblib"
    )

    print("Saved normalized features:", output_path.name)

    # Verify normalized training data.
    normalized_train = np.asarray(
        output[train_fit_indices]
    )

    print(
        "Training mean (first 5 features):",
        np.round(normalized_train.mean(axis=0)[:5], 4)
    )

    print(
        "Training std (first 5 features):",
        np.round(normalized_train.std(axis=0)[:5], 4)
    )

print("\nAll feature variants normalized successfully!")

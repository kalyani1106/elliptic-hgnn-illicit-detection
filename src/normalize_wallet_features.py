
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from pathlib import Path

BASE = Path("data/processed/temporal_dataset")
CUTOFF = 29
BATCH_SIZE = 50000

print("Loading wallet observations...")

X = np.load(
    BASE / "wallet_observation_features.npy",
    mmap_mode="r"
)
times = np.load(
    BASE / "wallet_observation_times.npy",
    mmap_mode="r"
)

total_rows, num_features = X.shape

# Fit scaler using training-period observations only
scaler = StandardScaler()

print("\nFitting scaler on training-period observations...")

for start in range(0, total_rows, BATCH_SIZE):
    end = min(start + BATCH_SIZE, total_rows)

    batch = X[start:end]
    batch_times = times[start:end]

    train_mask = batch_times <= CUTOFF

    if np.any(train_mask):
        scaler.partial_fit(batch[train_mask])

    if start % 200000 == 0:
        print(f"Processed training data: {end}/{total_rows}")

print("\nScaler fitting completed.")

# Transform all observations in batches
output_path = BASE / "wallet_observation_features_normalized.npy"

X_normalized = np.lib.format.open_memmap(
    output_path,
    mode="w+",
    dtype=np.float32,
    shape=(total_rows, num_features)
)

print("\nNormalizing all wallet observations...")

for start in range(0, total_rows, BATCH_SIZE):
    end = min(start + BATCH_SIZE, total_rows)

    batch = X[start:end]
    X_normalized[start:end] = scaler.transform(batch)

    if start % 200000 == 0:
        print(f"Normalized: {end}/{total_rows}")

X_normalized.flush()

# Save fitted scaler
joblib.dump(
    scaler,
    BASE / "wallet_feature_scaler.joblib"
)

print("\nNormalization completed!")
print("Output:", output_path)
print("Shape:", X_normalized.shape)
print("Dtype:", X_normalized.dtype)

# Verify training-period statistics
sample = np.asarray(X_normalized[:10000])
print("First 5 feature means:", sample.mean(axis=0)[:5])

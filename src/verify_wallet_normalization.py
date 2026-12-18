
import numpy as np
from pathlib import Path

BASE = Path("data/processed/temporal_dataset")

X = np.load(
    BASE / "wallet_observation_features_normalized.npy",
    mmap_mode="r"
)
times = np.load(
    BASE / "wallet_observation_times.npy",
    mmap_mode="r"
)

count = 0
sum_x = np.zeros(X.shape[1], dtype=np.float64)
sum_x2 = np.zeros(X.shape[1], dtype=np.float64)

BATCH_SIZE = 50000

for start in range(0, len(times), BATCH_SIZE):
    end = min(start + BATCH_SIZE, len(times))

    mask = times[start:end] <= 29
    if not np.any(mask):
        continue

    batch = np.asarray(X[start:end][mask], dtype=np.float64)

    count += len(batch)
    sum_x += batch.sum(axis=0)
    sum_x2 += (batch ** 2).sum(axis=0)

means = sum_x / count
variances = sum_x2 / count - means ** 2
stds = np.sqrt(np.maximum(variances, 0))

print("Training observations checked:", count)
print("Mean of first 5 features:", means[:5])
print("Std of first 5 features:", stds[:5])
print("All values finite:", np.isfinite(X).all())
print("Normalization file shape:", X.shape)


from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
DATA = PROCESSED / "temporal_dataset"

# Read the actual processed CSV column order.
columns = pd.read_csv(
    PROCESSED / "transactions_processed.csv",
    nrows=0
).columns.tolist()

excluded = {"txId", "class", "Time step", "node_idx"}

actual_features = [
    c for c in columns if c not in excluded
]

X = np.load(
    DATA / "transaction_features.npy",
    mmap_mode="r"
)

print("=" * 60)
print("VERIFYING TRANSACTION FEATURE ORDER")
print("=" * 60)

print("CSV feature columns:", len(actual_features))
print("Feature matrix shape:", X.shape)

if len(actual_features) != X.shape[1]:
    raise ValueError(
        "Feature column count does not match feature matrix width."
    )

local = [
    c for c in actual_features
    if c.startswith("Local_feature_")
]

aggregate = [
    c for c in actual_features
    if c.startswith("Aggregate_feature_")
]

other = [
    c for c in actual_features
    if not c.startswith("Local_feature_")
    and not c.startswith("Aggregate_feature_")
]

print("\nFeature groups:")
print("Local:", len(local))
print("Aggregate:", len(aggregate))
print("Other:", len(other))

assert len(local) == 93
assert len(aggregate) == 72
assert len(other) == 17

# Select columns using their actual positions in the matrix.
variants = {
    "local_only": local,
    "local_plus_other": local + other,
    "full": actual_features
}

for name, selected_columns in variants.items():

    indices = np.array(
        [actual_features.index(c) for c in selected_columns],
        dtype=np.int64
    )

    output = DATA / f"transaction_features_{name}.npy"

    np.save(
        output,
        np.asarray(X[:, indices], dtype=np.float32)
    )

    print(
        f"\n{name}: {len(selected_columns)} features"
    )
    print("Saved:", output.name)

# Save exact feature names for reproducibility.
for name, selected_columns in variants.items():
    with open(DATA / f"{name}_columns.txt", "w") as f:
        f.write("\n".join(selected_columns))

print("\nFeature order verified and variants regenerated!")


from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

FILE = PROCESSED / "transactions_processed.csv"

df = pd.read_csv(
    FILE,
    usecols=["txId", "Time step", "class"],
    dtype={"txId": str}
)

# Chronological split
train_mask = df["Time step"].between(1, 29)
val_mask = df["Time step"].between(30, 39)
test_mask = df["Time step"].between(40, 49)

# Verify no overlapping or missing time steps
assert not (train_mask & val_mask).any()
assert not (train_mask & test_mask).any()
assert not (val_mask & test_mask).any()

assert (train_mask | val_mask | test_mask).all()

print("CHRONOLOGICAL SPLIT SUMMARY")
print("============================")

for name, mask in [
    ("TRAIN", train_mask),
    ("VALIDATION", val_mask),
    ("TEST", test_mask)
]:
    subset = df.loc[mask]

    known = subset[subset["class"].isin([1, 2])]

    illicit = int((known["class"] == 1).sum())
    licit = int((known["class"] == 2).sum())
    unknown = int((subset["class"] == 3).sum())

    percentage = (
        illicit / (illicit + licit) * 100
        if illicit + licit > 0 else 0
    )

    print(f"\n{name}")
    print("Time range:",
          subset["Time step"].min(),
          "to",
          subset["Time step"].max())
    print("Total transactions:", len(subset))
    print("Illicit:", illicit)
    print("Licit:", licit)
    print("Unknown:", unknown)
    print(f"Illicit among known labels: {percentage:.2f}%")

# Create graph-index-aligned masks
mappings = np.load(PROCESSED / "node_mappings.npz")
transaction_ids = mappings["transaction_ids"].astype(str)

tx_to_idx = {
    tx_id: i for i, tx_id in enumerate(transaction_ids)
}

df["node_idx"] = df["txId"].map(tx_to_idx)

if df["node_idx"].isna().any():
    raise ValueError("Transaction mapping failed.")

df = df.sort_values("node_idx")

train_indices = df.loc[train_mask, "node_idx"].to_numpy(dtype=np.int64)
val_indices = df.loc[val_mask, "node_idx"].to_numpy(dtype=np.int64)
test_indices = df.loc[test_mask, "node_idx"].to_numpy(dtype=np.int64)

np.savez_compressed(
    PROCESSED / "temporal_split.npz",
    train_indices=train_indices,
    val_indices=val_indices,
    test_indices=test_indices
)

print("\nSaved:", PROCESSED / "temporal_split.npz")
print("Temporal split created successfully!")

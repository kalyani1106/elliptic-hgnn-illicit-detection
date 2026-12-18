
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

GRAPH_FILE = PROCESSED / "heterogeneous_graph_topology.pt"

print("Loading graph topology...")

data = torch.load(
    GRAPH_FILE,
    map_location="cpu",
    weights_only=False
)

mappings = np.load(PROCESSED / "node_mappings.npz")
transaction_ids = mappings["transaction_ids"].astype(str)

tx_to_idx = {
    tx_id: idx
    for idx, tx_id in enumerate(transaction_ids)
}

print("Transaction nodes:", len(tx_to_idx))

print("\nLoading transaction dataset...")

df = pd.read_csv(
    PROCESSED / "transactions_processed.csv",
    dtype={"txId": str}
)

df["node_idx"] = df["txId"].map(tx_to_idx)

if df["node_idx"].isna().any():
    raise ValueError("Transaction ID mapping failed.")

df = df.sort_values("node_idx").reset_index(drop=True)

# Verify alignment with graph node ordering
if not np.array_equal(
    df["node_idx"].to_numpy(dtype=np.int64),
    np.arange(len(transaction_ids))
):
    raise ValueError("Transaction ordering mismatch.")

# Exclude IDs, labels, time and temporary mapping column
excluded = {
    "txId",
    "class",
    "Time step",
    "node_idx"
}

feature_columns = [
    col for col in df.columns
    if col not in excluded
]

# Validate expected number of model features
if len(feature_columns) != 182:
    raise ValueError(
        f"Expected 182 features, found {len(feature_columns)}"
    )

# Convert model features to float32
features = df[feature_columns].to_numpy(
    dtype=np.float32
)

labels = df["class"].to_numpy(dtype=np.int64)
time_steps = df["Time step"].to_numpy(dtype=np.int64)

# Attach to graph
data["transaction"].x = torch.tensor(
    features,
    dtype=torch.float32
)

data["transaction"].y = torch.tensor(
    labels,
    dtype=torch.long
)

data["transaction"].time_step = torch.tensor(
    time_steps,
    dtype=torch.long
)

print("\nTRANSACTION FEATURE SUMMARY")
print("===========================")
print("Feature matrix:", data["transaction"].x.shape)
print("Labels:", data["transaction"].y.shape)
print("Time steps:", data["transaction"].time_step.shape)
print("Model features:", len(feature_columns))
print(
    "Missing feature values:",
    int(torch.isnan(data["transaction"].x).sum())
)

print("\nClass distribution:")

for label in [1, 2, 3]:
    count = int((data["transaction"].y == label).sum())
    print(f"Class {label}: {count}")

output_file = PROCESSED / "heterogeneous_graph_features.pt"

torch.save(data, output_file)

print("\nSaved graph:", output_file)
print("Corrected feature attachment completed!")

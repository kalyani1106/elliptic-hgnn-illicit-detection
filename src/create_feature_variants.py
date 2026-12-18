
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "temporal_dataset"

X = np.load(
    DATA / "transaction_features.npy",
    mmap_mode="r"
)

with open(DATA / "wallet_feature_columns.txt") as f:
    wallet_columns = [line.strip() for line in f]

# Transaction feature names are reconstructed from the
# inspected dataset schema.
local_columns = [
    f"Local_feature_{i}" for i in range(1, 94)
]

aggregate_columns = [
    f"Aggregate_feature_{i}" for i in range(1, 73)
]

other_columns = [
    "in_txs_degree",
    "out_txs_degree",
    "total_BTC",
    "fees",
    "size",
    "num_input_addresses",
    "num_output_addresses",
    "in_BTC_min",
    "in_BTC_max",
    "in_BTC_mean",
    "in_BTC_median",
    "in_BTC_total",
    "out_BTC_min",
    "out_BTC_max",
    "out_BTC_mean",
    "out_BTC_median",
    "out_BTC_total"
]

all_columns = local_columns + aggregate_columns + other_columns

assert len(all_columns) == X.shape[1] == 182

variants = {
    "local_only": local_columns,
    "local_plus_other": local_columns + other_columns,
    "full": all_columns
}

for name, columns in variants.items():
    indices = np.array(
        [all_columns.index(c) for c in columns],
        dtype=np.int64
    )

    output = DATA / f"transaction_features_{name}.npy"

    np.save(output, np.asarray(X[:, indices], dtype=np.float32))

    print(
        f"{name}: {len(indices)} features -> {output.name}"
    )

print("\nFeature variants created successfully!")

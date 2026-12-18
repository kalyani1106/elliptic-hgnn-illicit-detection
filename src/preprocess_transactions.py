
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

print("Loading transaction features...")

features = pd.read_csv(
    RAW / "txs_features.csv"
)

print("Original transaction rows:", len(features))

print("\nLoading transaction labels...")

labels = pd.read_csv(
    RAW / "txs_classes.csv"
)

# Validate transaction IDs
if features["txId"].duplicated().any():
    raise ValueError("Duplicate transaction IDs found in features.")

if labels["txId"].duplicated().any():
    raise ValueError("Duplicate transaction IDs found in labels.")

# Merge features and labels
transactions = features.merge(
    labels,
    on="txId",
    how="left",
    validate="one_to_one"
)

if transactions["class"].isna().any():
    raise ValueError("Some transactions have missing labels.")

# Separate missing feature values from missing labels
missing_features = transactions.isna().sum()
missing_features = missing_features[missing_features > 0]

print("\nMissing feature values:")
print(missing_features)

print("\nClass distribution:")
print(transactions["class"].value_counts().sort_index())

print("\nTransaction dataset summary")
print("---------------------------")
print("Total transactions:", len(transactions))
print("Unique transaction IDs:", transactions["txId"].nunique())
print("Number of columns:", len(transactions.columns))
print("Time steps:",
      transactions["Time step"].min(),
      "to",
      transactions["Time step"].max())

# Save processed data
output_file = PROCESSED / "transactions_processed.csv"

transactions.to_csv(output_file, index=False)

print("\nSaved to:", output_file)
print("Transaction preprocessing completed!")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

# Step 1: Load wallet features
print("Loading wallet features...")

features = pd.read_csv(
    RAW / "wallets_features.csv",
    dtype={"address": str}
)

print("Original rows:", len(features))

# Step 2: Remove repeated address-time records
features_clean = features.drop_duplicates(
    subset=["address", "Time step"],
    keep="first"
).copy()

print("Rows after deduplication:", len(features_clean))

# Step 3: Load wallet class labels
print("\nLoading wallet labels...")

labels = pd.read_csv(
    RAW / "wallets_classes.csv",
    dtype={"address": str}
)

# Verify one label per wallet
if labels["address"].duplicated().any():
    raise ValueError("Duplicate wallet addresses found in labels.")

# Step 4: Attach labels to wallet-time records
wallet_data = features_clean.merge(
    labels,
    on="address",
    how="left",
    validate="many_to_one"
)

# Step 5: Validate the result
if wallet_data["class"].isna().any():
    raise ValueError("Some wallet records do not have class labels.")

print("\nPROCESSED WALLET DATASET")
print("------------------------")
print("Total rows:", len(wallet_data))
print("Unique wallets:", wallet_data["address"].nunique())
print("Unique wallet-time pairs:",
      wallet_data[["address", "Time step"]].drop_duplicates().shape[0])

print("\nClass distribution:")
print(wallet_data["class"].value_counts().sort_index())

# Step 6: Save processed data
output_file = PROCESSED / "wallets_processed.csv"

wallet_data.to_csv(output_file, index=False)

print("\nSaved to:", output_file)
print("Wallet preprocessing completed successfully!")

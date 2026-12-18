
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "raw" / "wallets_features.csv"

print("Loading wallet features...")
df = pd.read_csv(FILE, dtype={"address": str})

key_columns = ["address", "Time step"]
feature_columns = [
    col for col in df.columns
    if col not in key_columns
]

print("Total rows:", len(df))

# Create a hash for each complete feature row.
df["_feature_hash"] = pd.util.hash_pandas_object(
    df[feature_columns],
    index=False
).values

# Count distinct feature combinations for each address-time pair.
pair_analysis = (
    df.groupby(key_columns)["_feature_hash"]
    .nunique()
    .reset_index(name="unique_feature_versions")
)

# Pairs with more than one distinct feature combination.
conflicting_pairs = pair_analysis[
    pair_analysis["unique_feature_versions"] > 1
]

repeated_pairs = (
    df.groupby(key_columns)
    .size()
    .reset_index(name="occurrences")
)

repeated_pairs = repeated_pairs[
    repeated_pairs["occurrences"] > 1
]

print("\nGLOBAL DUPLICATE VERIFICATION")
print("-----------------------------")
print("Unique address-time pairs:", len(pair_analysis))
print("Repeated address-time pairs:", len(repeated_pairs))
print("Pairs with different feature values:", len(conflicting_pairs))
print(
    "Pairs with identical feature values:",
    len(repeated_pairs) - len(conflicting_pairs)
)

if len(conflicting_pairs) > 0:
    print("\nSample conflicting address-time pairs:")
    print(conflicting_pairs.head(10).to_string(index=False))

    sample = conflicting_pairs.iloc[0]
    address = sample["address"]
    timestep = sample["Time step"]

    print("\nExample of different records:")
    print(
        df[
            (df["address"] == address) &
            (df["Time step"] == timestep)
        ][key_columns + feature_columns].to_string(index=False)
    )

print("\nVerification completed.")

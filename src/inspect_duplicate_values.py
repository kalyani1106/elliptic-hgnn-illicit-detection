
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "raw" / "wallets_features.csv"

# Select one highly repeated wallet-time pair
TARGET_ADDRESS = "3P9wZeSQN44aozpCzjvCzW3bkM8RdZnYng"
TARGET_TIME = 10

print("Loading selected wallet-time records...")

df = pd.read_csv(
    FILE,
    dtype={"address": str}
)

selected = df[
    (df["address"] == TARGET_ADDRESS) &
    (df["Time step"] == TARGET_TIME)
]

print("\nNumber of matching rows:", len(selected))

print("\nSelected records:")
print(selected.to_string(index=False))

# Check whether all feature rows are identical
feature_columns = [
    col for col in selected.columns
    if col not in ["address", "Time step"]
]

unique_feature_rows = selected[feature_columns].drop_duplicates()

print("\nDuplicate investigation")
print("-----------------------")
print("Total records:", len(selected))
print("Unique feature combinations:", len(unique_feature_rows))
print("All feature rows identical:",
      len(unique_feature_rows) == 1)

print("\nAnalysis completed.")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "transactions_processed.csv"

df = pd.read_csv(FILE, nrows=5)

excluded = {"txId", "class"}
feature_columns = [
    col for col in df.columns
    if col not in excluded
]

print("TOTAL COLUMNS:", len(df.columns))
print("EXCLUDED COLUMNS:", excluded)
print("FEATURE COLUMNS:", len(feature_columns))

print("\nALL COLUMNS:")
for i, col in enumerate(df.columns, start=1):
    print(i, repr(col), df[col].dtype)

print("\nFEATURE COLUMN TYPES:")
print(df[feature_columns].dtypes.value_counts())

print("\nNON-NUMERIC FEATURE COLUMNS:")
print(
    df[feature_columns]
    .select_dtypes(exclude="number")
    .columns.tolist()
)

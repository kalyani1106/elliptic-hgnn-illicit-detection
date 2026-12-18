
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

df = pd.read_csv(
    DATA / "transactions_processed.csv",
    nrows=5
)

columns = [
    c for c in df.columns
    if c not in ["txId", "class", "Time step", "node_idx"]
]

groups = {
    "Local features": [
        c for c in columns if c.startswith("Local_feature_")
    ],
    "Aggregate features": [
        c for c in columns if c.startswith("Aggregate_feature_")
    ],
    "Other attributes": [
        c for c in columns
        if not c.startswith("Local_feature_")
        and not c.startswith("Aggregate_feature_")
    ]
}

print("=" * 60)
print("TRANSACTION FEATURE GROUP INSPECTION")
print("=" * 60)

for group, features in groups.items():
    print(f"\n{group}: {len(features)}")
    for feature in features:
        print("  ", feature)

print("\nTotal feature count:", len(columns))

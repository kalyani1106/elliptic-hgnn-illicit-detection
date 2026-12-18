
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CHUNK_SIZE = 200_000

def inspect_file(filename, label_column=None, time_column=None):
    path = DATA_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)

    total_rows = 0
    class_counts = {}
    time_steps = set()
    missing_counts = {}
    duplicate_keys = set()

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):

        total_rows += len(chunk)

        if label_column and label_column in chunk.columns:
            counts = chunk[label_column].value_counts(dropna=False)
            for key, value in counts.items():
                class_counts[key] = class_counts.get(key, 0) + value

        if time_column and time_column in chunk.columns:
            time_steps.update(chunk[time_column].dropna().unique())

        for column in chunk.columns:
            missing_counts[column] = (
                missing_counts.get(column, 0)
                + int(chunk[column].isna().sum())
            )

        if filename in (
            "wallets_features.csv",
            "wallets_features_classes_combined.csv"
        ):
            if "address" in chunk.columns and "Time step" in chunk.columns:
                keys = zip(chunk["address"], chunk["Time step"])
                duplicate_keys.update(keys)

    print("Total rows:", total_rows)

    if class_counts:
        print("Class distribution:", class_counts)

    if time_steps:
        print("Time steps:", sorted(time_steps))

    if duplicate_keys:
        print("Unique wallet-time combinations:", len(duplicate_keys))

    missing = {k: v for k, v in missing_counts.items() if v > 0}
    print("Columns containing missing values:", missing)


inspect_file("txs_features.csv", time_column="Time step")
inspect_file("txs_classes.csv", label_column="class")

inspect_file("wallets_features.csv", time_column="Time step")
inspect_file("wallets_classes.csv", label_column="class")

inspect_file(
    "wallets_features_classes_combined.csv",
    label_column="class",
    time_column="Time step"
)

print("\nDataset analysis completed.")

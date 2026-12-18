
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

files = [
    "txs_features.csv",
    "txs_classes.csv",
    "txs_edgelist.csv",
    "wallets_features.csv",
    "wallets_classes.csv",
    "AddrAddr_edgelist.csv",
    "AddrTx_edgelist.csv",
    "TxAddr_edgelist.csv",
    "wallets_features_classes_combined.csv",
]

for filename in files:
    path = DATA_DIR / filename

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")

    if not path.exists():
        print("File not found!")
        continue

    try:
        # Read only five rows to avoid loading large files into RAM.
        df = pd.read_csv(path, nrows=5)

        print("Columns:")
        print(df.columns.tolist())

        print("\nSample data:")
        print(df.head().to_string(index=False))

        print("\nData types:")
        print(df.dtypes.to_string())

    except Exception as error:
        print(f"Could not inspect file: {error}")

print("\nDataset inspection completed.")

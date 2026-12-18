
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

files = {
    "txs_edgelist.csv": ["txId1", "txId2"],
    "AddrAddr_edgelist.csv": ["input_address", "output_address"],
    "AddrTx_edgelist.csv": ["input_address", "txId"],
    "TxAddr_edgelist.csv": ["txId", "output_address"]
}

print("EDGE STRUCTURE INVESTIGATION")
print("============================")

for filename, columns in files.items():

    print(f"\nFILE: {filename}")
    df = pd.read_csv(RAW / filename, dtype=str)

    print("Columns:", df.columns.tolist())
    print("Total edges:", len(df))

    # Count duplicate directed relationships
    duplicate_count = df.duplicated(
        subset=columns
    ).sum()

    print("Duplicate directed edges:", duplicate_count)

    # Check self-loops where source and target use same ID type
    if filename in ["txs_edgelist.csv", "AddrAddr_edgelist.csv"]:
        self_loops = (df[columns[0]] == df[columns[1]]).sum()
        print("Self-loops:", self_loops)

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

print("\nInvestigation completed.")

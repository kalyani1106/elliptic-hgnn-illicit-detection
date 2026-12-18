
from pathlib import Path
import pandas as pd
import sqlite3

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

DB = PROCESSED / "addraddr_aggregation.sqlite"

if DB.exists():
    DB.unlink()

conn = sqlite3.connect(DB)

conn.execute("""
CREATE TABLE edges (
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    weight INTEGER NOT NULL,
    PRIMARY KEY (source, target)
)
""")

total_rows = 0

print("Aggregating wallet-to-wallet relationships...")

for chunk in pd.read_csv(
    RAW / "AddrAddr_edgelist.csv",
    dtype=str,
    chunksize=100_000
):
    total_rows += len(chunk)

    counts = (
        chunk.groupby(
            ["input_address", "output_address"]
        )
        .size()
        .reset_index(name="weight")
    )

    conn.executemany("""
        INSERT INTO edges(source, target, weight)
        VALUES (?, ?, ?)
        ON CONFLICT(source, target)
        DO UPDATE SET weight = weight + excluded.weight
    """, counts.itertuples(index=False, name=None))

    conn.commit()

unique_pairs = conn.execute(
    "SELECT COUNT(*) FROM edges"
).fetchone()[0]

self_loops = conn.execute("""
    SELECT COUNT(*) FROM edges WHERE source = target
""").fetchone()[0]

duplicate_records = total_rows - unique_pairs

print("\nAGGREGATION SUMMARY")
print("-------------------")
print("Original edge rows:", total_rows)
print("Unique directed pairs:", unique_pairs)
print("Repeated edge records:", duplicate_records)
print("Unique self-loop pairs:", self_loops)

output_file = PROCESSED / "addraddr_weighted.csv"

cursor = conn.execute("""
    SELECT source, target, weight
    FROM edges
    WHERE source != target
""")

result = pd.DataFrame(
    cursor.fetchall(),
    columns=["input_address", "output_address", "weight"]
)

result.to_csv(output_file, index=False)

print("\nSelf-loops excluded from processed graph:", self_loops)
print("Processed edges:", len(result))
print("Saved to:", output_file)

conn.close()

print("\nWallet edge preprocessing completed!")

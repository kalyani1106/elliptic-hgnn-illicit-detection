
from pathlib import Path
import pandas as pd
import sqlite3

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "processed" / "wallet_check.sqlite"

if DB.exists():
    DB.unlink()

conn = sqlite3.connect(DB)

conn.execute("""
CREATE TABLE wallet_keys (
    address TEXT NOT NULL,
    timestep INTEGER NOT NULL,
    occurrences INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (address, timestep)
)
""")

total_rows = 0

for chunk in pd.read_csv(
    RAW / "wallets_features.csv",
    usecols=["address", "Time step"],
    chunksize=100_000
):
    total_rows += len(chunk)

    counts = (
        chunk.groupby(["address", "Time step"])
        .size()
        .reset_index(name="count")
    )

    for address, timestep, count in counts.itertuples(
        index=False, name=None
    ):
        conn.execute("""
            INSERT INTO wallet_keys(address, timestep, occurrences)
            VALUES (?, ?, ?)
            ON CONFLICT(address, timestep)
            DO UPDATE SET occurrences = occurrences + excluded.occurrences
        """, (address, int(timestep), int(count)))

    conn.commit()

unique_pairs = conn.execute(
    "SELECT COUNT(*) FROM wallet_keys"
).fetchone()[0]

duplicate_rows = total_rows - unique_pairs

repeated_pairs = conn.execute("""
    SELECT COUNT(*) FROM wallet_keys WHERE occurrences > 1
""").fetchone()[0]

max_occurrences = conn.execute("""
    SELECT MAX(occurrences) FROM wallet_keys
""").fetchone()[0]

unique_addresses = conn.execute("""
    SELECT COUNT(DISTINCT address) FROM wallet_keys
""").fetchone()[0]

print("\nWALLET DUPLICATE ANALYSIS")
print("-------------------------")
print("Total feature rows:", total_rows)
print("Unique address-time pairs:", unique_pairs)
print("Repeated address-time pairs:", repeated_pairs)
print("Extra duplicate rows:", duplicate_rows)
print("Maximum occurrences of one pair:", max_occurrences)
print("Unique wallet addresses:", unique_addresses)

print("\nTop 10 repeated address-time pairs:")
for row in conn.execute("""
    SELECT address, timestep, occurrences
    FROM wallet_keys
    WHERE occurrences > 1
    ORDER BY occurrences DESC
    LIMIT 10
"""):
    print(row)

conn.close()
print("\nAnalysis completed.")

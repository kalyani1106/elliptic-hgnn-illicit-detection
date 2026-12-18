
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

print("Loading valid node IDs...")

# Load transaction IDs
tx_df = pd.read_csv(
    PROCESSED / "transactions_processed.csv",
    usecols=["txId"],
    dtype={"txId": str}
)

transaction_ids = set(tx_df["txId"])

# Load wallet IDs
wallet_df = pd.read_csv(
    PROCESSED / "wallets_processed.csv",
    usecols=["address"],
    dtype={"address": str}
)

wallet_ids = set(wallet_df["address"])

print("Unique transaction IDs:", len(transaction_ids))
print("Unique wallet IDs:", len(wallet_ids))


# Relationship file configuration
relationships = {
    "txs_edgelist.csv": {
        "source": "txId1",
        "target": "txId2",
        "source_type": "transaction",
        "target_type": "transaction"
    },
    "AddrAddr_edgelist.csv": {
        "source": "input_address",
        "target": "output_address",
        "source_type": "wallet",
        "target_type": "wallet"
    },
    "AddrTx_edgelist.csv": {
        "source": "input_address",
        "target": "txId",
        "source_type": "wallet",
        "target_type": "transaction"
    },
    "TxAddr_edgelist.csv": {
        "source": "txId",
        "target": "output_address",
        "source_type": "transaction",
        "target_type": "wallet"
    }
}

valid_ids = {
    "transaction": transaction_ids,
    "wallet": wallet_ids
}

print("\nRELATIONSHIP VALIDATION")
print("=======================")

for filename, config in relationships.items():

    source_col = config["source"]
    target_col = config["target"]

    source_valid = valid_ids[config["source_type"]]
    target_valid = valid_ids[config["target_type"]]

    total_edges = 0
    invalid_source = 0
    invalid_target = 0
    invalid_edges = 0

    print(f"\nChecking: {filename}")

    for chunk in pd.read_csv(
        RAW / filename,
        dtype=str,
        chunksize=200_000
    ):

        source = chunk[source_col]
        target = chunk[target_col]

        source_missing = source.isna() | ~source.isin(source_valid)
        target_missing = target.isna() | ~target.isin(target_valid)

        invalid_source += int(source_missing.sum())
        invalid_target += int(target_missing.sum())

        invalid_edges += int(
            (source_missing | target_missing).sum()
        )

        total_edges += len(chunk)

    print("Total edges:", total_edges)
    print("Invalid source endpoints:", invalid_source)
    print("Invalid target endpoints:", invalid_target)
    print("Edges with at least one invalid endpoint:", invalid_edges)

    if invalid_edges == 0:
        print("Status: ALL ENDPOINTS VALID")
    else:
        print("Status: INVESTIGATION REQUIRED")

print("\nRelationship validation completed.")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

print("Loading transaction time information...")

tx = pd.read_csv(
    PROCESSED / "transactions_processed.csv",
    usecols=["txId", "Time step"],
    dtype={"txId": str}
)

tx_time = dict(zip(tx["txId"], tx["Time step"]))

print("Transactions loaded:", len(tx_time))

print("\nLoading wallet observation information...")

wallets = pd.read_csv(
    PROCESSED / "wallets_processed.csv",
    usecols=["address", "Time step"],
    dtype={"address": str}
)

# Earliest recorded observation for each wallet.
# If this is <= transaction time, at least one wallet
# feature observation was available by that time.
wallet_first_time = (
    wallets.groupby("address")["Time step"].min().to_dict()
)

print("Wallets loaded:", len(wallet_first_time))


# --------------------------------------------------
# 1. Transaction-to-transaction temporal analysis
# --------------------------------------------------

print("\nTRANSACTION EDGE TIME ANALYSIS")
print("==============================")

edges = pd.read_csv(
    RAW / "txs_edgelist.csv",
    dtype=str
)

edges["source_time"] = edges["txId1"].map(tx_time)
edges["target_time"] = edges["txId2"].map(tx_time)

if edges[["source_time", "target_time"]].isna().any().any():
    raise ValueError("Transaction edge contains unknown transaction ID.")

same_time = (
    edges["source_time"] == edges["target_time"]
).sum()

source_before_target = (
    edges["source_time"] < edges["target_time"]
).sum()

source_after_target = (
    edges["source_time"] > edges["target_time"]
).sum()

print("Total transaction edges:", len(edges))
print("Same time step:", same_time)
print("Source earlier than target:", source_before_target)
print("Source later than target:", source_after_target)

print("\nTime difference (target - source):")
print(
    (edges["target_time"] - edges["source_time"])
    .describe()
)


# --------------------------------------------------
# 2. Wallet-to-transaction temporal availability
# --------------------------------------------------

def inspect_wallet_transaction_edges(
    filename,
    wallet_column,
    transaction_column
):
    print(f"\nChecking {filename}...")

    total = 0
    available = 0
    unavailable = 0

    for chunk in pd.read_csv(
        RAW / filename,
        dtype=str,
        chunksize=100_000
    ):
        transaction_times = chunk[
            transaction_column
        ].map(tx_time)

        wallet_first_times = chunk[
            wallet_column
        ].map(wallet_first_time)

        if transaction_times.isna().any():
            raise ValueError(
                f"Unknown transaction ID in {filename}"
            )

        if wallet_first_times.isna().any():
            raise ValueError(
                f"Unknown wallet address in {filename}"
            )

        # At least one wallet observation exists
        # at or before the transaction's time step.
        valid = (
            wallet_first_times <= transaction_times
        )

        total += len(chunk)
        available += int(valid.sum())
        unavailable += int((~valid).sum())

    print("Total edges:", total)
    print("Wallet has prior/as-of observation:", available)
    print("No wallet observation available yet:", unavailable)


print("\nWALLET FEATURE AVAILABILITY")
print("===========================")

inspect_wallet_transaction_edges(
    "AddrTx_edgelist.csv",
    "input_address",
    "txId"
)

inspect_wallet_transaction_edges(
    "TxAddr_edgelist.csv",
    "output_address",
    "txId"
)

print("\nTemporal edge investigation completed!")


from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUT = PROCESSED / "temporal_dataset"

OUTPUT.mkdir(parents=True, exist_ok=True)

NUM_TIME_STEPS = 49


def save_array(name, array):
    path = OUTPUT / f"{name}.npy"
    np.save(path, array)
    print(f"Saved {name}: {array.shape}")


def load_mappings():
    print("\nLoading node mappings...")

    mappings = np.load(
        PROCESSED / "node_mappings.npz",
        allow_pickle=True
    )

    tx_ids = mappings["transaction_ids"].astype(str)
    wallet_ids = mappings["wallet_ids"].astype(str)

    tx_to_idx = {value: i for i, value in enumerate(tx_ids)}
    wallet_to_idx = {
        value: i for i, value in enumerate(wallet_ids)
    }

    print("Transaction nodes:", len(tx_ids))
    print("Wallet nodes:", len(wallet_ids))

    return tx_ids, wallet_ids, tx_to_idx, wallet_to_idx


def build_transaction_data(tx_ids, tx_to_idx):
    print("\nBuilding transaction data...")

    transactions = pd.read_csv(
        PROCESSED / "transactions_processed.csv",
        dtype={"txId": str}
    )

    transactions["node_idx"] = transactions["txId"].map(tx_to_idx)

    if transactions["node_idx"].isna().any():
        raise ValueError("Some transaction IDs could not be mapped.")

    transactions["node_idx"] = transactions[
        "node_idx"
    ].astype(np.int64)

    transactions = transactions.sort_values("node_idx")

    if len(transactions) != len(tx_ids):
        raise ValueError("Transaction count does not match node mappings.")

    if not np.array_equal(
        transactions["node_idx"].to_numpy(),
        np.arange(len(tx_ids))
    ):
        raise ValueError("Transaction node ordering is inconsistent.")

    transaction_time = transactions[
        "Time step"
    ].to_numpy(dtype=np.int8)

    graph = torch.load(
        PROCESSED / "heterogeneous_graph_features.pt",
        map_location="cpu",
        weights_only=False
    )

    transaction_labels = (
        graph["transaction"].y.cpu().numpy().copy()
    )

    transaction_features = (
        graph["transaction"].x.cpu().numpy().copy()
    )

    save_array("transaction_time", transaction_time)
    save_array("transaction_labels", transaction_labels)
    save_array("transaction_features", transaction_features)

    # Store transaction indexes for each time step.
    time_indices = {}

    for step in range(1, NUM_TIME_STEPS + 1):
        indices = np.flatnonzero(transaction_time == step)
        time_indices[f"step_{step:02d}"] = indices

        print(f"Time step {step:02d}: {len(indices)} transactions")

    np.savez_compressed(
        OUTPUT / "transaction_time_indices.npz",
        **time_indices
    )

    return transaction_time


def build_wallet_observations(wallet_ids, wallet_to_idx):
    print("\nBuilding wallet observation history...")

    wallets = pd.read_csv(
        PROCESSED / "wallets_processed.csv",
        dtype={"address": str}
    )

    wallets["wallet_idx"] = wallets["address"].map(wallet_to_idx)

    if wallets["wallet_idx"].isna().any():
        raise ValueError("Some wallet addresses could not be mapped.")

    wallets["wallet_idx"] = wallets[
        "wallet_idx"
    ].astype(np.int64)

    feature_columns = [
        col for col in wallets.columns
        if col not in [
            "address",
            "wallet_idx",
            "Time step",
            "class"
        ]
    ]

    if len(feature_columns) != 55:
        raise ValueError(
            f"Expected 55 wallet features, found {len(feature_columns)}"
        )

    wallets = wallets.sort_values(
        ["wallet_idx", "Time step"]
    ).reset_index(drop=True)

    if wallets.duplicated(
        subset=["wallet_idx", "Time step"]
    ).any():
        raise ValueError("Duplicate wallet-time observations detected.")

    wallet_indices = wallets[
        "wallet_idx"
    ].to_numpy(dtype=np.int64)

    observation_times = wallets[
        "Time step"
    ].to_numpy(dtype=np.int8)

    feature_matrix = wallets[
        feature_columns
    ].to_numpy(dtype=np.float32, copy=True)

    feature_matrix = np.nan_to_num(
        feature_matrix,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Pointer array: observations for wallet i are between
    # wallet_ptr[i] and wallet_ptr[i + 1].
    counts = np.bincount(
        wallet_indices,
        minlength=len(wallet_ids)
    )

    wallet_ptr = np.zeros(
        len(wallet_ids) + 1,
        dtype=np.int64
    )

    wallet_ptr[1:] = np.cumsum(counts)

    save_array("wallet_observation_indices", wallet_indices)
    save_array("wallet_observation_times", observation_times)
    save_array("wallet_observation_features", feature_matrix)
    save_array("wallet_observation_ptr", wallet_ptr)

    with open(OUTPUT / "wallet_feature_columns.txt", "w") as file:
        file.write("\n".join(feature_columns))

    print("Wallet observations:", len(wallets))
    print("Wallet feature count:", len(feature_columns))

    return wallet_indices, observation_times, wallet_ptr


def build_transaction_edges(tx_to_idx, transaction_time):
    print("\nBuilding transaction-to-transaction edges...")

    edges = pd.read_csv(
        RAW / "txs_edgelist.csv",
        dtype=str
    )

    source = edges["txId1"].map(tx_to_idx)
    target = edges["txId2"].map(tx_to_idx)

    if source.isna().any() or target.isna().any():
        raise ValueError("Unknown transaction endpoint found.")

    source = source.to_numpy(dtype=np.int64)
    target = target.to_numpy(dtype=np.int64)

    source_time = transaction_time[source]
    target_time = transaction_time[target]

    if not np.array_equal(source_time, target_time):
        raise ValueError(
            "Cross-time transaction edges detected. "
            "Investigate before continuing."
        )

    save_array(
        "transaction_edge_index",
        np.stack([source, target], axis=0)
    )

    save_array("transaction_edge_time", source_time)


def build_wallet_transaction_edges(
    tx_to_idx,
    wallet_to_idx,
    transaction_time
):
    print("\nBuilding wallet-to-transaction edges...")

    addr_tx = pd.read_csv(
        RAW / "AddrTx_edgelist.csv",
        dtype=str
    )

    wallet = addr_tx["input_address"].map(wallet_to_idx)
    transaction = addr_tx["txId"].map(tx_to_idx)

    if wallet.isna().any() or transaction.isna().any():
        raise ValueError("Unknown endpoint in AddrTx edges.")

    wallet = wallet.to_numpy(dtype=np.int64)
    transaction = transaction.to_numpy(dtype=np.int64)

    save_array(
        "wallet_transaction_edge_index",
        np.stack([wallet, transaction], axis=0)
    )

    save_array(
        "wallet_transaction_edge_time",
        transaction_time[transaction]
    )

    print("\nBuilding transaction-to-wallet edges...")

    tx_addr = pd.read_csv(
        RAW / "TxAddr_edgelist.csv",
        dtype=str
    )

    transaction = tx_addr["txId"].map(tx_to_idx)
    wallet = tx_addr["output_address"].map(wallet_to_idx)

    if wallet.isna().any() or transaction.isna().any():
        raise ValueError("Unknown endpoint in TxAddr edges.")

    transaction = transaction.to_numpy(dtype=np.int64)
    wallet = wallet.to_numpy(dtype=np.int64)

    save_array(
        "transaction_wallet_edge_index",
        np.stack([transaction, wallet], axis=0)
    )

    save_array(
        "transaction_wallet_edge_time",
        transaction_time[transaction]
    )


def build_split_indices(transaction_time, labels):
    print("\nBuilding supervised split indexes...")

    splits = {
        "train": (1, 29),
        "validation": (30, 39),
        "test": (40, 49)
    }

    arrays = {}

    for name, (start, end) in splits.items():
        time_mask = (
            (transaction_time >= start)
            & (transaction_time <= end)
        )

        known_mask = (labels == 1) | (labels == 2)

        indices = np.flatnonzero(time_mask & known_mask)

        arrays[f"{name}_indices"] = indices

        print(
            f"{name.title()}: {len(indices)} known-label transactions"
        )

    np.savez_compressed(
        OUTPUT / "supervised_split_indices.npz",
        **arrays
    )


def main():
    print("=" * 65)
    print("BUILDING TEMPORAL HETEROGENEOUS GRAPH DATASET")
    print("=" * 65)

    (
        tx_ids,
        wallet_ids,
        tx_to_idx,
        wallet_to_idx
    ) = load_mappings()

    transaction_time = build_transaction_data(
        tx_ids,
        tx_to_idx
    )

    build_wallet_observations(
        wallet_ids,
        wallet_to_idx
    )

    build_transaction_edges(
        tx_to_idx,
        transaction_time
    )

    build_wallet_transaction_edges(
        tx_to_idx,
        wallet_to_idx,
        transaction_time
    )

    labels = np.load(
        OUTPUT / "transaction_labels.npy"
    )

    build_split_indices(
        transaction_time,
        labels
    )

    print("\n" + "=" * 65)
    print("TEMPORAL DATASET CREATED SUCCESSFULLY!")
    print("Output directory:", OUTPUT)
    print("=" * 65)


if __name__ == "__main__":
    main()

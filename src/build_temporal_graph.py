
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

DEVICE = "cpu"

SPLITS = {
    "train": (1, 29),
    "validation": (30, 39),
    "test": (40, 49),
}


def load_data():
    print("Loading graph topology and features...")

    graph = torch.load(
        PROCESSED / "heterogeneous_graph_features.pt",
        map_location="cpu",
        weights_only=False
    )

    mappings = np.load(
        PROCESSED / "node_mappings.npz",
        allow_pickle=True
    )

    tx_ids = mappings["transaction_ids"].astype(str)
    wallet_ids = mappings["wallet_ids"].astype(str)

    tx_to_idx = {tx: i for i, tx in enumerate(tx_ids)}
    wallet_to_idx = {
        wallet: i for i, wallet in enumerate(wallet_ids)
    }

    transactions = pd.read_csv(
        PROCESSED / "transactions_processed.csv",
        dtype={"txId": str}
    )

    wallets = pd.read_csv(
        PROCESSED / "wallets_processed.csv",
        dtype={"address": str}
    )

    return (
        graph,
        tx_ids,
        wallet_ids,
        tx_to_idx,
        wallet_to_idx,
        transactions,
        wallets
    )


def get_latest_wallet_features(wallets, wallet_ids, wallet_to_idx, time_step):
    """
    Select the latest wallet observation with Time step <= time_step.
    """

    available = wallets[
        wallets["Time step"] <= time_step
    ].copy()

    latest = (
        available.sort_values("Time step")
        .drop_duplicates("address", keep="last")
    )

    feature_columns = [
        col for col in latest.columns
        if col not in ["address", "Time step", "class"]
    ]

    feature_matrix = np.zeros(
        (len(wallet_ids), len(feature_columns)),
        dtype=np.float32
    )

    observed = np.zeros(len(wallet_ids), dtype=bool)

    indices = latest["address"].map(wallet_to_idx).to_numpy()
    valid = pd.notna(indices)

    indices = indices[valid].astype(int)

    values = latest.loc[
        valid, feature_columns
    ].to_numpy(dtype=np.float32)

    feature_matrix[indices] = values
    observed[indices] = True

    feature_matrix = np.nan_to_num(
        feature_matrix,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return (
        torch.tensor(feature_matrix, dtype=torch.float32),
        torch.tensor(observed, dtype=torch.bool)
    )


def build_split(
    split_name,
    start_time,
    end_time,
    graph,
    tx_ids,
    wallet_ids,
    tx_to_idx,
    wallet_to_idx,
    transactions,
    wallets
):
    print(f"\nBuilding {split_name.upper()} graph...")

    tx_split = transactions[
        transactions["Time step"].between(
            start_time, end_time
        )
    ].copy()

    tx_split["node_idx"] = tx_split["txId"].map(tx_to_idx)

    if tx_split["node_idx"].isna().any():
        raise ValueError("Transaction mapping failed.")

    tx_indices = tx_split["node_idx"].to_numpy(dtype=np.int64)

    local_tx_map = {
        global_idx: local_idx
        for local_idx, global_idx in enumerate(tx_indices)
    }

    tx_time = dict(
        zip(tx_split["txId"], tx_split["Time step"])
    )

    # Transaction features and labels
    x_tx = graph["transaction"].x[tx_indices]
    y_tx = graph["transaction"].y[tx_indices]
    time_tx = graph["transaction"].time_step[tx_indices]

    # Select only edges whose two endpoints are in this split.
    tx_edges = pd.read_csv(
        RAW / "txs_edgelist.csv",
        dtype=str
    )

    tx_edges["source_idx"] = tx_edges["txId1"].map(tx_to_idx)
    tx_edges["target_idx"] = tx_edges["txId2"].map(tx_to_idx)

    tx_edges = tx_edges.dropna(
        subset=["source_idx", "target_idx"]
    )

    tx_edges["source_idx"] = tx_edges["source_idx"].astype(int)
    tx_edges["target_idx"] = tx_edges["target_idx"].astype(int)

    tx_edges = tx_edges[
        tx_edges["source_idx"].isin(local_tx_map)
        & tx_edges["target_idx"].isin(local_tx_map)
    ]

    tx_edge_index = torch.tensor(
        [
            [
                local_tx_map[i]
                for i in tx_edges["source_idx"]
            ],
            [
                local_tx_map[i]
                for i in tx_edges["target_idx"]
            ]
        ],
        dtype=torch.long
    )

    # Wallet -> Transaction relation
    addr_tx = pd.read_csv(
        RAW / "AddrTx_edgelist.csv",
        dtype=str
    )

    addr_tx = addr_tx[
        addr_tx["txId"].isin(tx_time)
    ].copy()

    addr_tx["wallet_idx"] = addr_tx[
        "input_address"
    ].map(wallet_to_idx)

    addr_tx["tx_idx"] = addr_tx["txId"].map(
        lambda x: local_tx_map[tx_to_idx[x]]
    )

    if addr_tx["wallet_idx"].isna().any():
        raise ValueError("Unknown wallet in AddrTx edges.")

    wallet_tx_edge_index = torch.tensor(
        [
            addr_tx["wallet_idx"].to_numpy(dtype=np.int64),
            addr_tx["tx_idx"].to_numpy(dtype=np.int64)
        ],
        dtype=torch.long
    )

    # Transaction -> Wallet relation
    tx_addr = pd.read_csv(
        RAW / "TxAddr_edgelist.csv",
        dtype=str
    )

    tx_addr = tx_addr[
        tx_addr["txId"].isin(tx_time)
    ].copy()

    tx_addr["wallet_idx"] = tx_addr[
        "output_address"
    ].map(wallet_to_idx)

    tx_addr["tx_idx"] = tx_addr["txId"].map(
        lambda x: local_tx_map[tx_to_idx[x]]
    )

    if tx_addr["wallet_idx"].isna().any():
        raise ValueError("Unknown wallet in TxAddr edges.")

    tx_wallet_edge_index = torch.tensor(
        [
            tx_addr["tx_idx"].to_numpy(dtype=np.int64),
            tx_addr["wallet_idx"].to_numpy(dtype=np.int64)
        ],
        dtype=torch.long
    )

    # Wallet features: latest snapshot available by split start.
    # This avoids using later wallet snapshots for earlier transactions.
    x_wallet, wallet_observed = get_latest_wallet_features(
        wallets,
        wallet_ids,
        wallet_to_idx,
        start_time
    )

    # Build heterogeneous graph
    data = HeteroData()

    data["transaction"].x = x_tx
    data["transaction"].y = y_tx
    data["transaction"].time_step = time_tx

    data["wallet"].x = x_wallet
    data["wallet"].observed = wallet_observed

    data[
        "transaction", "transaction_flow", "transaction"
    ].edge_index = tx_edge_index

    data[
        "wallet", "inputs_to", "transaction"
    ].edge_index = wallet_tx_edge_index

    data[
        "transaction", "outputs_to", "wallet"
    ].edge_index = tx_wallet_edge_index

    # Supervised mask: only known labels 1 and 2.
    known_mask = (y_tx == 1) | (y_tx == 2)

    data["transaction"].known_mask = known_mask
    data["transaction"].train_mask = known_mask

    # Convert labels: illicit=1 -> 1, licit=2 -> 0.
    binary_y = torch.full_like(y_tx, -1)
    binary_y[y_tx == 1] = 1
    binary_y[y_tx == 2] = 0

    data["transaction"].binary_y = binary_y

    output_path = (
        PROCESSED / f"{split_name}_temporal_graph.pt"
    )

    torch.save(data, output_path)

    print("Transactions:", data["transaction"].num_nodes)
    print("Wallets:", data["wallet"].num_nodes)
    print("Transaction edges:", tx_edge_index.shape[1])
    print("Wallet -> Transaction edges:", wallet_tx_edge_index.shape[1])
    print("Transaction -> Wallet edges:", tx_wallet_edge_index.shape[1])
    print("Known labels:", int(known_mask.sum()))
    print("Unknown labels:", int((~known_mask).sum()))
    print("Saved:", output_path)


def main():
    (
        graph,
        tx_ids,
        wallet_ids,
        tx_to_idx,
        wallet_to_idx,
        transactions,
        wallets
    ) = load_data()

    for split_name, (start, end) in SPLITS.items():
        build_split(
            split_name,
            start,
            end,
            graph,
            tx_ids,
            wallet_ids,
            tx_to_idx,
            wallet_to_idx,
            transactions,
            wallets
        )

    print("\nAll temporal graph views created successfully!")


if __name__ == "__main__":
    main()

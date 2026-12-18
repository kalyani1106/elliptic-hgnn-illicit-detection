
from pathlib import Path
import argparse

import numpy as np
import torch
from torch_geometric.data import HeteroData


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "temporal_dataset"
OUTPUT = ROOT / "data" / "processed" / "temporal_graph_views"

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_array(name):
    return np.load(DATA / f"{name}.npy", mmap_mode="r")


def build_graph_view(step):
    if not 1 <= step <= 49:
        raise ValueError("Time step must be between 1 and 49.")

    print(f"\nBuilding cumulative graph through time step {step}...")

    # Load temporal data.
    tx_time = load_array("transaction_time")
    tx_labels = load_array("transaction_labels")
    tx_features = load_array("transaction_features")

    wallet_indices = load_array("wallet_observation_indices")
    wallet_times = load_array("wallet_observation_times")
    wallet_features = load_array("wallet_observation_features")
    wallet_ptr = load_array("wallet_observation_ptr")

    wallet_lookup = load_array(
        "wallet_latest_observation_by_step"
    )

    tx_edge_index = load_array("transaction_edge_index")
    tx_edge_time = load_array("transaction_edge_time")

    wallet_tx_edge_index = load_array(
        "wallet_transaction_edge_index"
    )
    wallet_tx_edge_time = load_array(
        "wallet_transaction_edge_time"
    )

    tx_wallet_edge_index = load_array(
        "transaction_wallet_edge_index"
    )
    tx_wallet_edge_time = load_array(
        "transaction_wallet_edge_time"
    )

    num_wallets = len(wallet_ptr) - 1
    num_transactions = len(tx_time)

    # Select all transactions available by this time step.
    tx_global_indices = np.flatnonzero(tx_time <= step)

    # Map global transaction IDs to local snapshot IDs.
    global_to_local = np.full(
        num_transactions,
        -1,
        dtype=np.int64
    )

    global_to_local[tx_global_indices] = np.arange(
        len(tx_global_indices),
        dtype=np.int64
    )

    print("Transactions:", len(tx_global_indices))
    print("Wallet nodes:", num_wallets)

    # Transaction features and labels.
    x_tx = torch.from_numpy(
        np.array(tx_features[tx_global_indices], dtype=np.float32, copy=True)
    )

    y_tx = torch.from_numpy(
        np.array(tx_labels[tx_global_indices], dtype=np.int64, copy=True)
    )

    time_tx = torch.from_numpy(
        np.array(tx_time[tx_global_indices], dtype=np.int64, copy=True)
    )

    # Select wallet observations available at this time step.
    selected_observations = np.asarray(
        wallet_lookup[step - 1],
        dtype=np.int64
    )

    wallet_observed = selected_observations >= 0

    x_wallet = np.zeros(
        (num_wallets, wallet_features.shape[1]),
        dtype=np.float32
    )

    valid_wallets = np.flatnonzero(wallet_observed)

    x_wallet[valid_wallets] = wallet_features[
        selected_observations[valid_wallets]
    ]

    # Transaction -> transaction edges.
    mask = tx_edge_time <= step

    tx_edges = tx_edge_index[:, mask]

    tx_edges_local = global_to_local[tx_edges]

    if np.any(tx_edges_local < 0):
        raise ValueError("Future transaction edge detected.")

    tx_edge_tensor = torch.from_numpy(
        np.array(tx_edges_local, dtype=np.int64, copy=True)
    )

    # Wallet -> transaction edges.
    mask = wallet_tx_edge_time <= step

    wallet_tx_edges = wallet_tx_edge_index[:, mask].copy()

    wallet_tx_edges[1] = global_to_local[wallet_tx_edges[1]]

    if np.any(wallet_tx_edges[1] < 0):
        raise ValueError("Future wallet-to-transaction edge detected.")

    wallet_tx_tensor = torch.from_numpy(
        np.array(wallet_tx_edges, dtype=np.int64, copy=True)
    )

    # Transaction -> wallet edges.
    mask = tx_wallet_edge_time <= step

    tx_wallet_edges = tx_wallet_edge_index[:, mask].copy()

    tx_wallet_edges[0] = global_to_local[tx_wallet_edges[0]]

    if np.any(tx_wallet_edges[0] < 0):
        raise ValueError("Future transaction-to-wallet edge detected.")

    tx_wallet_tensor = torch.from_numpy(
        np.array(tx_wallet_edges, dtype=np.int64, copy=True)
    )

    # Create masks using original chronological periods.
    train_mask = (
        (time_tx >= 1)
        & (time_tx <= 29)
        & ((y_tx == 1) | (y_tx == 2))
    )

    val_mask = (
        (time_tx >= 30)
        & (time_tx <= 39)
        & ((y_tx == 1) | (y_tx == 2))
    )

    test_mask = (
        (time_tx >= 40)
        & (time_tx <= 49)
        & ((y_tx == 1) | (y_tx == 2))
    )

    known_mask = (y_tx == 1) | (y_tx == 2)

    # Binary labels: illicit=1, licit=0, unknown=-1.
    binary_y = torch.full_like(y_tx, -1)
    binary_y[y_tx == 1] = 1
    binary_y[y_tx == 2] = 0

    # Build heterogeneous graph.
    graph = HeteroData()

    graph["transaction"].x = x_tx
    graph["transaction"].y = y_tx
    graph["transaction"].binary_y = binary_y
    graph["transaction"].time_step = time_tx
    graph["transaction"].known_mask = known_mask
    graph["transaction"].train_mask = train_mask
    graph["transaction"].val_mask = val_mask
    graph["transaction"].test_mask = test_mask

    graph["wallet"].x = torch.from_numpy(x_wallet)
    graph["wallet"].observed = torch.from_numpy(
        wallet_observed.copy()
    )

    graph[
        "transaction", "transaction_flow", "transaction"
    ].edge_index = tx_edge_tensor

    graph[
        "wallet", "inputs_to", "transaction"
    ].edge_index = wallet_tx_tensor

    graph[
        "transaction", "outputs_to", "wallet"
    ].edge_index = tx_wallet_tensor

    graph.time_step = step

    # Validate temporal constraints.
    assert torch.all(
        graph["transaction"].time_step <= step
    )

    assert int(graph["transaction"].train_mask.sum()) <= int(
        graph["transaction"].known_mask.sum()
    )

    output_path = OUTPUT / f"temporal_graph_step_{step:02d}.pt"

    torch.save(graph, output_path)

    print("\nGraph summary:")
    print(graph)
    print("Wallets with features:", int(wallet_observed.sum()))
    print("Train samples:", int(train_mask.sum()))
    print("Validation samples:", int(val_mask.sum()))
    print("Test samples:", int(test_mask.sum()))

    print("\nEdge counts:")
    for edge_type in graph.edge_types:
        print(edge_type, graph[edge_type].edge_index.shape[1])

    print("\nSaved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        type=int,
        default=29,
        help="Cumulative time step for the graph view"
    )

    args = parser.parse_args()
    build_graph_view(args.step)

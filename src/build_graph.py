
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import HeteroData

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

print("Loading node IDs...")

# Read transaction and wallet IDs
tx_df = pd.read_csv(
    PROCESSED / "transactions_processed.csv",
    usecols=["txId"],
    dtype={"txId": str}
)

wallet_df = pd.read_csv(
    PROCESSED / "wallets_processed.csv",
    usecols=["address"],
    dtype={"address": str}
)

# Create deterministic ID mappings
tx_ids = sorted(tx_df["txId"].unique())
wallet_ids = sorted(wallet_df["address"].unique())

tx_to_idx = {value: i for i, value in enumerate(tx_ids)}
wallet_to_idx = {value: i for i, value in enumerate(wallet_ids)}

print("Transaction nodes:", len(tx_to_idx))
print("Wallet nodes:", len(wallet_to_idx))


def load_edges(filename, source_col, target_col,
               source_mapping, target_mapping):

    print(f"\nLoading {filename}...")

    df = pd.read_csv(
        RAW / filename,
        dtype=str
    )

    source = df[source_col].map(source_mapping)
    target = df[target_col].map(target_mapping)

    if source.isna().any() or target.isna().any():
        raise ValueError(f"Invalid endpoint found in {filename}")

    edge_index = torch.tensor(
        np.vstack([
            source.to_numpy(dtype=np.int64),
            target.to_numpy(dtype=np.int64)
        ]),
        dtype=torch.long
    )

    print("Edges:", edge_index.shape[1])

    return edge_index


# Create Heterogeneous graph
data = HeteroData()

data["transaction"].num_nodes = len(tx_to_idx)
data["wallet"].num_nodes = len(wallet_to_idx)

# Relation 1: Transaction -> Transaction
data[
    "transaction", "transaction_flow", "transaction"
].edge_index = load_edges(
    "txs_edgelist.csv",
    "txId1", "txId2",
    tx_to_idx, tx_to_idx
)

# Relation 2: Wallet -> Wallet
wallet_edges = pd.read_csv(
    PROCESSED / "addraddr_weighted.csv",
    dtype={
        "input_address": str,
        "output_address": str
    }
)

source = wallet_edges["input_address"].map(wallet_to_idx)
target = wallet_edges["output_address"].map(wallet_to_idx)

if source.isna().any() or target.isna().any():
    raise ValueError("Invalid wallet endpoint in weighted edges.")

data[
    "wallet", "wallet_interaction", "wallet"
].edge_index = torch.tensor(
    np.vstack([
        source.to_numpy(dtype=np.int64),
        target.to_numpy(dtype=np.int64)
    ]),
    dtype=torch.long
)

data[
    "wallet", "wallet_interaction", "wallet"
].edge_weight = torch.tensor(
    wallet_edges["weight"].to_numpy(dtype=np.float32),
    dtype=torch.float32
)

del wallet_edges, source, target

# Relation 3: Wallet -> Transaction
data[
    "wallet", "inputs_to", "transaction"
].edge_index = load_edges(
    "AddrTx_edgelist.csv",
    "input_address", "txId",
    wallet_to_idx, tx_to_idx
)

# Relation 4: Transaction -> Wallet
data[
    "transaction", "outputs_to", "wallet"
].edge_index = load_edges(
    "TxAddr_edgelist.csv",
    "txId", "output_address",
    tx_to_idx, wallet_to_idx
)

print("\nHETEROGENEOUS GRAPH SUMMARY")
print("===========================")
print(data)

print("\nNode counts:")
for node_type in data.node_types:
    print(node_type, data[node_type].num_nodes)

print("\nEdge counts:")
for edge_type in data.edge_types:
    print(edge_type, data[edge_type].edge_index.shape[1])

# Save graph and ID mappings
graph_path = PROCESSED / "heterogeneous_graph_topology.pt"

torch.save(data, graph_path)

mapping_path = PROCESSED / "node_mappings.npz"

np.savez_compressed(
    mapping_path,
    transaction_ids=np.array(tx_ids, dtype=str),
    wallet_ids=np.array(wallet_ids, dtype=str)
)

print("\nSaved graph:", graph_path)
print("Saved mappings:", mapping_path)
print("\nGraph topology construction completed!")

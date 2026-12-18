from pathlib import Path
import gc
import numpy as np
import torch
from torch_geometric.data import HeteroData
from torch_geometric.utils import to_undirected


ROOT = Path(__file__).resolve().parent.parent
TEMPORAL_DIR = ROOT / "data" / "processed" / "temporal_dataset"
GRAPH_VIEW_DIR = ROOT / "data" / "processed" / "temporal_graph_views"

FEATURE_VARIANTS = {
    "local_only": 93,
    "local_plus_other": 110,
    "full": 182,
}

WALLET_FEATURE_DIM = 55


def _load_mmap(filename: str) -> np.ndarray:
    path = TEMPORAL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    return np.load(path, mmap_mode="r")


def load_temporal_hetero_snapshot(
    step: int,
    feature_variant: str = "full",
    include_reverse_edges: bool = True,
    undirected_tx_flow: bool = False,
    compact_wallets: bool = True,
    verify: bool = True,
) -> HeteroData:
    """
    Load one cumulative temporal HeteroData snapshot with training-normalized
    transaction and wallet features, optional wallet compaction, and explicit
    reverse message-passing relations.

    Wallet class labels and transaction labels are never placed in node features.
    """
    if not 1 <= step <= 49:
        raise ValueError(f"Time step must be between 1 and 49, got {step}.")

    if feature_variant not in FEATURE_VARIANTS:
        raise ValueError(
            f"Unsupported feature_variant '{feature_variant}'. "
            f"Expected one of {list(FEATURE_VARIANTS.keys())}."
        )

    expected_tx_dim = FEATURE_VARIANTS[feature_variant]
    graph_path = GRAPH_VIEW_DIR / f"temporal_graph_step_{step:02d}.pt"
    if not graph_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {graph_path}")

    raw_graph = torch.load(graph_path, map_location="cpu", weights_only=False)

    # ------------------------------------------------------------------
    # 1. Align and inject normalized transaction features
    # ------------------------------------------------------------------
    tx_time = _load_mmap("transaction_time.npy")
    tx_norm = _load_mmap(f"transaction_features_{feature_variant}_normalized.npy")

    global_tx_indices = np.flatnonzero(tx_time <= step)
    tx_store = raw_graph["transaction"]
    num_tx = int(tx_store.num_nodes)

    if len(global_tx_indices) != num_tx:
        raise ValueError(
            f"Transaction count mismatch at step {step}: "
            f"expected {len(global_tx_indices)}, found {num_tx}."
        )

    if not np.array_equal(tx_store.time_step.numpy(), tx_time[global_tx_indices]):
        raise ValueError(f"Transaction time_step alignment failed at step {step}.")

    x_tx = torch.from_numpy(
        np.asarray(tx_norm[global_tx_indices], dtype=np.float32).copy()
    )

    if x_tx.shape != (num_tx, expected_tx_dim):
        raise ValueError(
            f"Transaction feature shape mismatch: {x_tx.shape} vs "
            f"({num_tx}, {expected_tx_dim})."
        )

    # ------------------------------------------------------------------
    # 2. Align, inject normalized wallet features, and compact wallets
    # ------------------------------------------------------------------
    wallet_lookup = _load_mmap("wallet_latest_observation_by_step.npy")
    wallet_norm = _load_mmap("wallet_observation_features_normalized.npy")
    wallet_obs_indices = _load_mmap("wallet_observation_indices.npy")
    wallet_obs_times = _load_mmap("wallet_observation_times.npy")

    num_global_wallets = int(raw_graph["wallet"].num_nodes)
    selected_obs = np.asarray(wallet_lookup[step - 1], dtype=np.int64)
    if len(selected_obs) != num_global_wallets:
        raise ValueError(
            f"Wallet lookup length {len(selected_obs)} != snapshot wallets {num_global_wallets}."
        )

    observed_mask = selected_obs >= 0
    if not torch.equal(raw_graph["wallet"].observed, torch.from_numpy(observed_mask)):
        raise ValueError(f"Wallet observed mask mismatch against lookup at step {step}.")

    valid_global_wallets = np.flatnonzero(observed_mask)
    valid_obs_rows = selected_obs[valid_global_wallets]

    if verify:
        if not np.array_equal(wallet_obs_indices[valid_obs_rows], valid_global_wallets):
            raise ValueError("Wallet observation index alignment check failed.")
        if np.any(wallet_obs_times[valid_obs_rows] > step):
            raise ValueError(f"Future wallet observation detected at step {step}.")

    if compact_wallets:
        active_wallet_ids = valid_global_wallets
        num_wallets = len(active_wallet_ids)

        x_wallet = torch.from_numpy(
            np.asarray(wallet_norm[valid_obs_rows], dtype=np.float32).copy()
        )
        wallet_observed_tensor = torch.ones(num_wallets, dtype=torch.bool)

        global_to_compact = np.full(num_global_wallets, -1, dtype=np.int64)
        global_to_compact[active_wallet_ids] = np.arange(num_wallets, dtype=np.int64)
        global_to_compact_t = torch.from_numpy(global_to_compact)
    else:
        active_wallet_ids = np.arange(num_global_wallets, dtype=np.int64)
        num_wallets = num_global_wallets

        x_wallet_np = np.zeros((num_wallets, WALLET_FEATURE_DIM), dtype=np.float32)
        x_wallet_np[valid_global_wallets] = np.asarray(
            wallet_norm[valid_obs_rows], dtype=np.float32
        )
        x_wallet = torch.from_numpy(x_wallet_np)
        wallet_observed_tensor = torch.from_numpy(observed_mask.copy())
        global_to_compact_t = None

    if x_wallet.shape != (num_wallets, WALLET_FEATURE_DIM):
        raise ValueError(
            f"Wallet feature shape mismatch: {x_wallet.shape} vs "
            f"({num_wallets}, {WALLET_FEATURE_DIM})."
        )

    # ------------------------------------------------------------------
    # 3. Extract and remap edges + build reverse relations
    # ------------------------------------------------------------------
    tx_flow = raw_graph[("transaction", "transaction_flow", "transaction")].edge_index.clone().long()
    if undirected_tx_flow:
        tx_flow = to_undirected(tx_flow, num_nodes=num_tx)

    w_to_tx = raw_graph[("wallet", "inputs_to", "transaction")].edge_index.clone().long()
    tx_to_w = raw_graph[("transaction", "outputs_to", "wallet")].edge_index.clone().long()

    if compact_wallets:
        w_to_tx[0] = global_to_compact_t[w_to_tx[0]]
        tx_to_w[1] = global_to_compact_t[tx_to_w[1]]

        if torch.any(w_to_tx[0] < 0) or torch.any(tx_to_w[1] < 0):
            raise ValueError(
                f"Edge references an unobserved wallet at step {step}; cannot compact safely."
            )

    # ------------------------------------------------------------------
    # 4. Assemble clean HeteroData object
    # ------------------------------------------------------------------
    data = HeteroData()

    data["transaction"].x = x_tx
    data["transaction"].y = tx_store.y.clone()
    data["transaction"].binary_y = tx_store.binary_y.clone()
    data["transaction"].time_step = tx_store.time_step.clone()
    data["transaction"].known_mask = tx_store.known_mask.clone()
    data["transaction"].train_mask = tx_store.train_mask.clone()
    data["transaction"].val_mask = tx_store.val_mask.clone()
    data["transaction"].test_mask = tx_store.test_mask.clone()
    data["transaction"].global_index = torch.from_numpy(global_tx_indices.astype(np.int64))

    data["wallet"].x = x_wallet
    data["wallet"].observed = wallet_observed_tensor
    data["wallet"].global_index = torch.from_numpy(active_wallet_ids.astype(np.int64))

    data[("transaction", "transaction_flow", "transaction")].edge_index = tx_flow
    data[("wallet", "inputs_to", "transaction")].edge_index = w_to_tx
    data[("transaction", "outputs_to", "wallet")].edge_index = tx_to_w

    if include_reverse_edges:
        if not undirected_tx_flow:
            data[("transaction", "rev_transaction_flow", "transaction")].edge_index = (
                torch.stack([tx_flow[1], tx_flow[0]], dim=0)
            )
        data[("transaction", "rev_inputs_to", "wallet")].edge_index = (
            torch.stack([w_to_tx[1], w_to_tx[0]], dim=0)
        )
        data[("wallet", "rev_outputs_to", "transaction")].edge_index = (
            torch.stack([tx_to_w[1], tx_to_w[0]], dim=0)
        )

    data.time_step = step
    data.feature_variant = feature_variant
    data.compacted_wallets = compact_wallets

    # Release raw snapshot promptly to keep peak RAM low
    del raw_graph
    gc.collect()

    if verify:
        verify_hetero_snapshot(data)

    return data


def verify_hetero_snapshot(data: HeteroData) -> None:
    """Validate feature finiteness, edge bounds, masks, and label consistency."""
    tx = data["transaction"]
    wallet = data["wallet"]

    if not torch.isfinite(tx.x).all():
        raise ValueError("Non-finite values detected in transaction features.")
    if not torch.isfinite(wallet.x).all():
        raise ValueError("Non-finite values detected in wallet features.")

    # Mask disjointness & consistency
    if torch.any(tx.train_mask & tx.val_mask) or torch.any(tx.train_mask & tx.test_mask) or torch.any(tx.val_mask & tx.test_mask):
        raise ValueError("Train/val/test masks overlap.")

    if torch.any((tx.train_mask | tx.val_mask | tx.test_mask) & ~tx.known_mask):
        raise ValueError("Supervised mask includes unknown-label transactions.")

    known_labels = tx.binary_y[tx.known_mask]
    if not torch.all((known_labels == 0) | (known_labels == 1)):
        raise ValueError("Known binary_y must contain only 0 and 1.")

    if torch.any(tx.binary_y[~tx.known_mask] != -1):
        raise ValueError("Unknown transactions must have binary_y == -1.")

    num_nodes = {
        "transaction": int(tx.num_nodes),
        "wallet": int(wallet.num_nodes),
    }

    for edge_type in data.edge_types:
        src_type, _, dst_type = edge_type
        edge_index = data[edge_type].edge_index

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Malformed edge_index for {edge_type}: {edge_index.shape}")

        if edge_index.numel() > 0:
            src_min, src_max = int(edge_index[0].min()), int(edge_index[0].max())
            dst_min, dst_max = int(edge_index[1].min()), int(edge_index[1].max())
            if src_min < 0 or src_max >= num_nodes[src_type]:
                raise ValueError(
                    f"Out-of-bounds source index in {edge_type}: [{src_min}, {src_max}] "
                    f"for {num_nodes[src_type]} {src_type} nodes."
                )
            if dst_min < 0 or dst_max >= num_nodes[dst_type]:
                raise ValueError(
                    f"Out-of-bounds target index in {edge_type}: [{dst_min}, {dst_max}] "
                    f"for {num_nodes[dst_type]} {dst_type} nodes."
                )

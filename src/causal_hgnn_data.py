"""
Strictly causal per-step HeteroData graph constructor for Elliptic++ (Stage 5).

Protocol (Pre-Step Causal Arrival Prediction):
  For a target prediction step `t` in {1, ..., 49}:
    1. Historical transaction context consists ONLY of transactions with
       time_step < t.
    2. Target transactions (`time_step == t`) are added as isolated target nodes
       with intrinsic `local_only` (93) features and incoming wallet links ONLY.
    3. Wallet features are strictly 27-dimensional causal point-in-time behavioral
       statistics aggregated over t_prev < t (normalized with training-only scaler;
       unseen wallets receive exact 0.0 vectors and has_prior_history == 0.0).
    4. Retained edges:
       - ('transaction', 'transaction_flow', 'transaction'): strictly src_time < t and dst_time < t
       - ('transaction', 'rev_transaction_flow', 'transaction'): reversal of above (t < t)
       - ('wallet', 'inputs_to', 'transaction'): t_tx <= t (associates historical & target txs)
       - ('transaction', 'rev_inputs_to', 'wallet'): strictly t_tx < t (target txs NEVER update wallets)
       - ('transaction', 'outputs_to', 'wallet'): strictly t_tx < t (target txs NEVER update wallets)
       - ('wallet', 'rev_outputs_to', 'transaction'): t_tx <= t (associates historical & target txs)

Mathematical Invariant:
  Every target transaction at `time_step == t` has out-degree == 0 across ALL edge types.
  Therefore, target transactions cannot update wallet representations and cannot
  influence any other target transaction across 1, 2, or L message-passing layers.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import torch
from torch_geometric.data import HeteroData

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_causal_wallet_features import (
    CAUSAL_DIR,
    CAUSAL_WALLET_DIM,
    NUM_TIME_STEPS,
    PROCESSED_DIR,
    TEMPORAL_DIR,
    assemble_raw_causal_wallet_features,
    normalize_causal_wallet_features,
)

CAUSAL_TX_FEATURE_VARIANT = "local_only"
CAUSAL_TX_FEATURE_DIM = 93
DEFAULT_STEP_CACHE_DIR = CAUSAL_DIR / "step_graphs_cache"
CACHE_SCHEMA_VERSION = 1

_CACHE_SOURCE_FILES: Tuple[Path, ...] = (
    TEMPORAL_DIR / "transaction_time.npy",
    TEMPORAL_DIR / "transaction_labels.npy",
    TEMPORAL_DIR / f"transaction_features_{CAUSAL_TX_FEATURE_VARIANT}_normalized.npy",
    TEMPORAL_DIR / "transaction_edge_index.npy",
    TEMPORAL_DIR / "transaction_edge_time.npy",
    TEMPORAL_DIR / "wallet_transaction_edge_index.npy",
    TEMPORAL_DIR / "wallet_transaction_edge_time.npy",
    TEMPORAL_DIR / "transaction_wallet_edge_index.npy",
    TEMPORAL_DIR / "transaction_wallet_edge_time.npy",
    PROCESSED_DIR / "node_mappings.npz",
    CAUSAL_DIR / "causal_obs_wallet_idx.npy",
    CAUSAL_DIR / "causal_obs_after_step.npy",
    CAUSAL_DIR / "causal_obs_first_step.npy",
    CAUSAL_DIR / "causal_obs_static_raw.npy",
    CAUSAL_DIR / "causal_wallet_lookup_before_step.npy",
    CAUSAL_DIR / "causal_wallet_scaler.joblib",
    CAUSAL_DIR / "causal_wallet_metadata.json",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compute_cache_fingerprint(
    compact_wallets: bool = True,
    source_files: Tuple[Path, ...] = _CACHE_SOURCE_FILES,
) -> str:
    """
    Compute a cryptographic SHA-256 fingerprint over all source arrays, scalers,
    metadata, and causal graph config parameters so stale caches are never reused.
    """
    payload: Dict[str, object] = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "tx_feature_variant": CAUSAL_TX_FEATURE_VARIANT,
        "tx_feature_dim": CAUSAL_TX_FEATURE_DIM,
        "wallet_feature_dim": CAUSAL_WALLET_DIM,
        "compact_wallets": bool(compact_wallets),
        "causal_protocol": "pre_step_isolated_target",
        "sources": {},
    }
    sources_dict: Dict[str, dict] = {}
    for p in source_files:
        if not p.exists():
            raise FileNotFoundError(f"Required causal source artifact missing: {p}")
        st = p.stat()
        try:
            src_key = str(p.relative_to(CAUSAL_DIR.parent.parent))
        except ValueError:
            src_key = p.name
        sources_dict[src_key] = {
            "size": int(st.st_size),
            "sha256": _file_sha256(p),
        }
    payload["sources"] = sources_dict
    canonical = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class CausalGraphBuilder:
    """
    Memory-mapped loader and builder for strictly causal per-step HeteroData
    snapshots (t in 1..49). Keeps lightweight mmap handles without loading
    multiple full graphs simultaneously.
    """

    def __init__(self) -> None:
        self.tx_time = np.load(TEMPORAL_DIR / "transaction_time.npy", mmap_mode="r")
        self.tx_labels = np.load(TEMPORAL_DIR / "transaction_labels.npy", mmap_mode="r")
        self.tx_norm = np.load(
            TEMPORAL_DIR / f"transaction_features_{CAUSAL_TX_FEATURE_VARIANT}_normalized.npy",
            mmap_mode="r",
        )
        if self.tx_norm.shape[1] != CAUSAL_TX_FEATURE_DIM:
            raise ValueError(
                f"Expected {CAUSAL_TX_FEATURE_DIM} local_only tx features, got {self.tx_norm.shape[1]}."
            )

        mappings = np.load(PROCESSED_DIR / "node_mappings.npz", allow_pickle=True)
        self.tx_ids = mappings["transaction_ids"].astype(str)
        self.wallet_ids = mappings["wallet_ids"].astype(str)

        self.num_global_tx = len(self.tx_time)
        self.num_global_wallets = len(self.wallet_ids)

        # Edge tables & transaction-derived timestamps
        self.tx_edge_index = np.load(TEMPORAL_DIR / "transaction_edge_index.npy", mmap_mode="r")
        self.tx_edge_time = np.load(TEMPORAL_DIR / "transaction_edge_time.npy", mmap_mode="r")

        self.wt_edge_index = np.load(TEMPORAL_DIR / "wallet_transaction_edge_index.npy", mmap_mode="r")
        self.wt_edge_time = np.load(TEMPORAL_DIR / "wallet_transaction_edge_time.npy", mmap_mode="r")

        self.tw_edge_index = np.load(TEMPORAL_DIR / "transaction_wallet_edge_index.npy", mmap_mode="r")
        self.tw_edge_time = np.load(TEMPORAL_DIR / "transaction_wallet_edge_time.npy", mmap_mode="r")

        # Stage 3/4 strictly causal wallet tables & training-only scaler
        self.causal_tables: Dict[str, np.ndarray] = {
            "obs_wallet_idx": np.load(CAUSAL_DIR / "causal_obs_wallet_idx.npy", mmap_mode="r"),
            "obs_after_step": np.load(CAUSAL_DIR / "causal_obs_after_step.npy", mmap_mode="r"),
            "obs_first_step": np.load(CAUSAL_DIR / "causal_obs_first_step.npy", mmap_mode="r"),
            "obs_static_raw": np.load(CAUSAL_DIR / "causal_obs_static_raw.npy", mmap_mode="r"),
            "lookup_before_step": np.load(
                CAUSAL_DIR / "causal_wallet_lookup_before_step.npy", mmap_mode="r"
            ),
        }
        self.wallet_scaler = joblib.load(CAUSAL_DIR / "causal_wallet_scaler.joblib")

    def build_step_graph(
        self,
        step: int,
        compact_wallets: bool = True,
        verify: bool = True,
    ) -> HeteroData:
        """
        Construct the pre-step causal HeteroData graph for prediction time `step`.
        """
        if not 1 <= step <= NUM_TIME_STEPS:
            raise ValueError(f"Prediction step must be in [1, {NUM_TIME_STEPS}], got {step}.")

        # ------------------------------------------------------------------
        # 1. Transactions: historical (time < step) + target (time == step)
        # ------------------------------------------------------------------
        tx_time_np = np.asarray(self.tx_time)
        global_tx_indices = np.flatnonzero(tx_time_np <= step)
        num_tx = len(global_tx_indices)

        global_to_local_tx = np.full(self.num_global_tx, -1, dtype=np.int64)
        global_to_local_tx[global_tx_indices] = np.arange(num_tx, dtype=np.int64)

        local_time = tx_time_np[global_tx_indices].astype(np.int64)
        local_labels = np.asarray(self.tx_labels[global_tx_indices], dtype=np.int64)

        binary_y = np.full(num_tx, -1, dtype=np.int64)
        binary_y[local_labels == 1] = 1
        binary_y[local_labels == 2] = 0

        known_mask = (local_labels == 1) | (local_labels == 2)
        is_history_tx = local_time < step
        is_target_step = local_time == step
        target_known_mask = is_target_step & known_mask

        train_mask = (local_time >= 1) & (local_time <= 29) & known_mask
        val_mask = (local_time >= 30) & (local_time <= 39) & known_mask
        test_mask = (local_time >= 40) & (local_time <= 49) & known_mask

        x_tx = torch.from_numpy(
            np.asarray(self.tx_norm[global_tx_indices], dtype=np.float32).copy()
        )
        if x_tx.shape != (num_tx, CAUSAL_TX_FEATURE_DIM):
            raise AssertionError(
                f"Expected tx feature shape {(num_tx, CAUSAL_TX_FEATURE_DIM)}, got {tuple(x_tx.shape)}"
            )

        # ------------------------------------------------------------------
        # 2. Strictly Causal Edges
        # ------------------------------------------------------------------
        # 2a. Transaction -> Transaction: strictly historical (< step) ONLY
        tx_e_mask = np.asarray(self.tx_edge_time) < step
        tx_flow_global = np.asarray(self.tx_edge_index[:, tx_e_mask], dtype=np.int64)
        tx_flow_local = global_to_local_tx[tx_flow_global]
        if tx_flow_local.shape[1] > 0 and np.any(tx_flow_local < 0):
            raise ValueError(f"Unmapped transaction edge at step {step}.")

        # 2b. Wallet -> Transaction (inputs_to): <= step (associates target txs with wallets)
        wt_le_mask = np.asarray(self.wt_edge_time) <= step
        wt_le_global = np.asarray(self.wt_edge_index[:, wt_le_mask], dtype=np.int64)
        wt_le_tx_local = global_to_local_tx[wt_le_global[1]]
        if wt_le_tx_local.size > 0 and np.any(wt_le_tx_local < 0):
            raise ValueError(f"Future inputs_to tx endpoint at step {step}.")

        # 2c. Transaction -> Wallet (outputs_to): strictly historical (< step) ONLY
        tw_lt_mask = np.asarray(self.tw_edge_time) < step
        tw_lt_global = np.asarray(self.tw_edge_index[:, tw_lt_mask], dtype=np.int64)
        tw_lt_tx_local = global_to_local_tx[tw_lt_global[0]]
        if tw_lt_tx_local.size > 0 and np.any(tw_lt_tx_local < 0):
            raise ValueError(f"Unmapped historical outputs_to tx endpoint at step {step}.")

        # 2d. Reverse Wallet -> Transaction from outputs_to (rev_outputs_to): <= step
        tw_le_mask = np.asarray(self.tw_edge_time) <= step
        tw_le_global = np.asarray(self.tw_edge_index[:, tw_le_mask], dtype=np.int64)
        tw_le_tx_local = global_to_local_tx[tw_le_global[0]]
        if tw_le_tx_local.size > 0 and np.any(tw_le_tx_local < 0):
            raise ValueError(f"Future rev_outputs_to tx endpoint at step {step}.")

        # 2e. Reverse Transaction -> Wallet from inputs_to (rev_inputs_to): strictly historical (< step) ONLY
        wt_lt_mask = np.asarray(self.wt_edge_time) < step
        wt_lt_global = np.asarray(self.wt_edge_index[:, wt_lt_mask], dtype=np.int64)
        wt_lt_tx_local = global_to_local_tx[wt_lt_global[1]]
        if wt_lt_tx_local.size > 0 and np.any(wt_lt_tx_local < 0):
            raise ValueError(f"Unmapped historical rev_inputs_to tx endpoint at step {step}.")

        # ------------------------------------------------------------------
        # 3. Active Wallet Compaction & 27-dim Causal Wallet Features (t_prev < step)
        # ------------------------------------------------------------------
        if compact_wallets:
            wallet_parts = [wt_le_global[0], tw_le_global[1]]
            active_wallet_ids = np.unique(np.concatenate(wallet_parts)).astype(np.int64)
            num_wallets = len(active_wallet_ids)

            global_to_compact_w = np.full(self.num_global_wallets, -1, dtype=np.int64)
            global_to_compact_w[active_wallet_ids] = np.arange(num_wallets, dtype=np.int64)

            wt_le_w = global_to_compact_w[wt_le_global[0]]
            tw_lt_w = global_to_compact_w[tw_lt_global[1]]
            tw_le_w = global_to_compact_w[tw_le_global[1]]
            wt_lt_w = global_to_compact_w[wt_lt_global[0]]

            if (
                (wt_le_w.size > 0 and np.any(wt_le_w < 0))
                or (tw_le_w.size > 0 and np.any(tw_le_w < 0))
            ):
                raise ValueError(f"Wallet compaction mapping failed at step {step}.")
        else:
            active_wallet_ids = np.arange(self.num_global_wallets, dtype=np.int64)
            num_wallets = self.num_global_wallets
            wt_le_w = wt_le_global[0]
            tw_lt_w = tw_lt_global[1]
            tw_le_w = tw_le_global[1]
            wt_lt_w = wt_lt_global[0]

        raw_wallet_x = assemble_raw_causal_wallet_features(
            step=step,
            tables=self.causal_tables,
            wallet_indices=active_wallet_ids,
        )
        observed_before_step = raw_wallet_x[:, 0] > 0.5
        norm_wallet_x = normalize_causal_wallet_features(raw_wallet_x, self.wallet_scaler)

        if norm_wallet_x.shape != (num_wallets, CAUSAL_WALLET_DIM):
            raise AssertionError(
                f"Expected wallet feature shape {(num_wallets, CAUSAL_WALLET_DIM)}, "
                f"got {norm_wallet_x.shape}"
            )

        # ------------------------------------------------------------------
        # 4. Assemble PyG HeteroData
        # ------------------------------------------------------------------
        data = HeteroData()

        data["transaction"].x = x_tx
        data["transaction"].y = torch.from_numpy(local_labels)
        data["transaction"].binary_y = torch.from_numpy(binary_y)
        data["transaction"].time_step = torch.from_numpy(local_time)
        data["transaction"].known_mask = torch.from_numpy(known_mask)
        data["transaction"].is_history_tx = torch.from_numpy(is_history_tx)
        data["transaction"].is_target_step = torch.from_numpy(is_target_step)
        data["transaction"].target_known_mask = torch.from_numpy(target_known_mask)
        data["transaction"].train_mask = torch.from_numpy(train_mask)
        data["transaction"].val_mask = torch.from_numpy(val_mask)
        data["transaction"].test_mask = torch.from_numpy(test_mask)
        data["transaction"].global_index = torch.from_numpy(global_tx_indices.astype(np.int64))

        data["wallet"].x = torch.from_numpy(norm_wallet_x)
        data["wallet"].observed_before_step = torch.from_numpy(observed_before_step)
        data["wallet"].global_index = torch.from_numpy(active_wallet_ids.astype(np.int64))

        # Historical-only tx <-> tx edges
        data[("transaction", "transaction_flow", "transaction")].edge_index = torch.from_numpy(
            np.ascontiguousarray(tx_flow_local, dtype=np.int64)
        )
        data[("transaction", "rev_transaction_flow", "transaction")].edge_index = torch.from_numpy(
            np.ascontiguousarray(np.stack([tx_flow_local[1], tx_flow_local[0]], axis=0), dtype=np.int64)
            if tx_flow_local.shape[1] > 0
            else np.empty((2, 0), dtype=np.int64)
        )

        # Wallet -> Transaction (<= step, enables wallet messages into historical & target txs)
        data[("wallet", "inputs_to", "transaction")].edge_index = torch.from_numpy(
            np.ascontiguousarray(np.stack([wt_le_w, wt_le_tx_local], axis=0), dtype=np.int64)
            if len(wt_le_w) > 0
            else np.empty((2, 0), dtype=np.int64)
        )
        data[("wallet", "rev_outputs_to", "transaction")].edge_index = torch.from_numpy(
            np.ascontiguousarray(np.stack([tw_le_w, tw_le_tx_local], axis=0), dtype=np.int64)
            if len(tw_le_w) > 0
            else np.empty((2, 0), dtype=np.int64)
        )

        # Transaction -> Wallet (strictly < step ONLY: target txs NEVER update wallets)
        data[("transaction", "outputs_to", "wallet")].edge_index = torch.from_numpy(
            np.ascontiguousarray(np.stack([tw_lt_tx_local, tw_lt_w], axis=0), dtype=np.int64)
            if len(tw_lt_w) > 0
            else np.empty((2, 0), dtype=np.int64)
        )
        data[("transaction", "rev_inputs_to", "wallet")].edge_index = torch.from_numpy(
            np.ascontiguousarray(np.stack([wt_lt_tx_local, wt_lt_w], axis=0), dtype=np.int64)
            if len(wt_lt_w) > 0
            else np.empty((2, 0), dtype=np.int64)
        )

        data.time_step = int(step)
        data.feature_variant = CAUSAL_TX_FEATURE_VARIANT
        data.compacted_wallets = bool(compact_wallets)
        data.causal_protocol = "pre_step_isolated_target"

        if verify:
            verify_causal_step_graph(data)

        return data

    def build_and_cache_steps(
        self,
        steps: Iterable[int] = range(1, 40),
        cache_dir: Path = DEFAULT_STEP_CACHE_DIR,
        compact_wallets: bool = True,
        force_rebuild: bool = False,
    ) -> str:
        """
        Prebuild and store verified per-step causal .pt snapshots on disk (one at a time)
        with a cryptographic source+config fingerprint for automatic stale-cache invalidation.
        """
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = compute_cache_fingerprint(compact_wallets=compact_wallets)

        rebuilt = 0
        reused = 0
        for step in steps:
            step_path = cache_dir / f"causal_step_{int(step):02d}.pt"
            valid_existing = False
            if step_path.exists() and not force_rebuild:
                try:
                    blob = torch.load(step_path, map_location="cpu", weights_only=False)
                    if (
                        isinstance(blob, dict)
                        and blob.get("fingerprint") == fingerprint
                        and blob.get("step") == int(step)
                    ):
                        valid_existing = True
                    del blob
                except Exception:
                    valid_existing = False

            if valid_existing:
                reused += 1
                continue

            data = self.build_step_graph(
                step=int(step),
                compact_wallets=compact_wallets,
                verify=True,
            )
            torch.save(
                {"fingerprint": fingerprint, "step": int(step), "data": data},
                step_path,
            )
            rebuilt += 1
            del data
        gc.collect()

        manifest_path = cache_dir / "cache_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(
                {
                    "fingerprint": fingerprint,
                    "steps_cached": [int(s) for s in steps],
                    "compact_wallets": bool(compact_wallets),
                    "tx_feature_variant": CAUSAL_TX_FEATURE_VARIANT,
                    "tx_feature_dim": CAUSAL_TX_FEATURE_DIM,
                    "wallet_feature_dim": CAUSAL_WALLET_DIM,
                    "rebuilt_on_last_prepare": rebuilt,
                    "reused_on_last_prepare": reused,
                },
                f,
                indent=4,
            )
        return fingerprint

    def load_cached_step_graph(
        self,
        step: int,
        cache_dir: Path = DEFAULT_STEP_CACHE_DIR,
        expected_fingerprint: Optional[str] = None,
        compact_wallets: bool = True,
        verify: bool = False,
    ) -> HeteroData:
        """
        Load one cached per-step causal HeteroData from disk, verifying its
        fingerprint and auto-rebuilding on mismatch/staleness.
        """
        cache_dir = Path(cache_dir)
        if expected_fingerprint is None:
            expected_fingerprint = compute_cache_fingerprint(compact_wallets=compact_wallets)

        step_path = cache_dir / f"causal_step_{int(step):02d}.pt"
        if step_path.exists():
            blob = torch.load(step_path, map_location="cpu", weights_only=False)
            if (
                isinstance(blob, dict)
                and blob.get("fingerprint") == expected_fingerprint
                and blob.get("step") == int(step)
                and "data" in blob
            ):
                data = blob["data"]
                del blob
                if verify:
                    verify_causal_step_graph(data)
                return data
            del blob

        # Stale or missing cache entry: rebuild strictly and persist valid snapshot
        cache_dir.mkdir(parents=True, exist_ok=True)
        data = self.build_step_graph(
            step=int(step),
            compact_wallets=compact_wallets,
            verify=True,
        )
        torch.save(
            {"fingerprint": expected_fingerprint, "step": int(step), "data": data},
            step_path,
        )
        return data


def verify_causal_step_graph(data: HeteroData) -> None:
    """Strict runtime invariants for pre-step causal HeteroData."""
    step = int(data.time_step)
    tx = data["transaction"]
    wallet = data["wallet"]

    if not torch.isfinite(tx.x).all():
        raise ValueError(f"Non-finite transaction features at step {step}.")
    if not torch.isfinite(wallet.x).all():
        raise ValueError(f"Non-finite wallet features at step {step}.")
    if tx.x.shape[1] != CAUSAL_TX_FEATURE_DIM:
        raise ValueError(f"Expected {CAUSAL_TX_FEATURE_DIM} tx features, got {tx.x.shape[1]}.")
    if wallet.x.shape[1] != CAUSAL_WALLET_DIM:
        raise ValueError(f"Expected {CAUSAL_WALLET_DIM} wallet features, got {wallet.x.shape[1]}.")

    # Unseen wallets (not observed_before_step) must be exact 0.0 vectors
    unseen = ~wallet.observed_before_step
    if torch.any(wallet.x[unseen] != 0.0):
        raise ValueError(f"Non-zero feature detected for unseen wallet at step {step}.")
    if torch.any(wallet.x[wallet.observed_before_step, 0] != 1.0):
        raise ValueError(f"has_prior_history != 1.0 for observed wallet at step {step}.")

    # Temporal containment
    if torch.any(tx.time_step > step):
        raise ValueError(f"Future transactions (time_step > {step}) found in graph.")
    if not torch.equal(tx.is_target_step, tx.time_step == step):
        raise ValueError("Inconsistent is_target_step mask.")
    if not torch.equal(tx.is_history_tx, tx.time_step < step):
        raise ValueError("Inconsistent is_history_tx mask.")

    # Split disjointness & label separation
    if (
        torch.any(tx.train_mask & tx.val_mask)
        or torch.any(tx.train_mask & tx.test_mask)
        or torch.any(tx.val_mask & tx.test_mask)
    ):
        raise ValueError("Train/val/test masks overlap.")
    if torch.any(tx.target_known_mask & ~tx.known_mask):
        raise ValueError("Unknown labels included in target_known_mask.")
    if torch.any(tx.binary_y[~tx.known_mask] != -1):
        raise ValueError("Unknown transactions must have binary_y == -1.")

    num_nodes = {
        "transaction": int(tx.num_nodes),
        "wallet": int(wallet.num_nodes),
    }
    target_mask = tx.is_target_step

    for et in data.edge_types:
        src_type, _, dst_type = et
        ei = data[et].edge_index
        if ei.ndim != 2 or ei.shape[0] != 2:
            raise ValueError(f"Malformed edge_index for {et}: {ei.shape}")

        if ei.shape[1] > 0:
            if int(ei[0].min()) < 0 or int(ei[0].max()) >= num_nodes[src_type]:
                raise ValueError(f"Source index out of bounds for {et} at step {step}.")
            if int(ei[1].min()) < 0 or int(ei[1].max()) >= num_nodes[dst_type]:
                raise ValueError(f"Target index out of bounds for {et} at step {step}.")

            # Target isolation check: target transactions MUST have out-degree == 0 everywhere
            if src_type == "transaction":
                if torch.any(target_mask[ei[0]]):
                    raise ValueError(
                        f"CAUSAL VIOLATION at step {step}: target transaction appears as "
                        f"source node in edge type {et}!"
                    )

            # No contemporaneous or future transaction_flow
            if et[1] in ("transaction_flow", "rev_transaction_flow"):
                if torch.any(tx.time_step[ei[0]] >= step) or torch.any(tx.time_step[ei[1]] >= step):
                    raise ValueError(
                        f"CAUSAL VIOLATION at step {step}: non-historical edge in {et}."
                    )

            # No target-to-wallet edges
            if dst_type == "wallet" and src_type == "transaction":
                if torch.any(tx.time_step[ei[0]] >= step):
                    raise ValueError(
                        f"CAUSAL VIOLATION at step {step}: target/future tx -> wallet edge in {et}."
                    )


def load_causal_step_graph(
    step: int,
    compact_wallets: bool = True,
    verify: bool = True,
    builder: Optional[CausalGraphBuilder] = None,
) -> HeteroData:
    """Convenience function for single-step causal graph loading."""
    own_builder = builder is None
    if own_builder:
        builder = CausalGraphBuilder()
    data = builder.build_step_graph(step=step, compact_wallets=compact_wallets, verify=verify)
    if own_builder:
        del builder
        gc.collect()
    return data

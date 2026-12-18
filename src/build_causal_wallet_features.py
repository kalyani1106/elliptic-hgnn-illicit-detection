"""
Construct strictly causal point-in-time wallet behavioral features from Elliptic++
raw edge lists (AddrTx_edgelist.csv, TxAddr_edgelist.csv) and historical transaction
ledger attributes (txs_features.csv) with strict temporal cutoff t_prev < t_pred.

Methodological guarantees and explicit assumptions:
1. Never reads wallets_features.csv, wallets_classes.csv, or txs_classes.csv.
   (Audit showed Elliptic++ wallets_features.csv encodes full-horizon 1-49 summaries.)
2. Excludes Aggregate_feature_1-72 and out_txs_degree. Uses only intrinsic ledger
   fields from transactions strictly prior to prediction step t (t_prev < t).
3. BTC & fee statistics are transaction-level amounts associated with wallets via
   AddrTx (sender) and TxAddr (receiver) incidence, NOT per-wallet BTC attribution:
   when multiple wallets participate in one transaction, that transaction's full
   amount is associated with each participating wallet. Consequently, summed wallet
   aggregates are NOT network-conserving balances.
4. Stores cumulative post-step wallet states compactly (~255 MB total) and builds a
   strict-past lookup table (49, num_wallets) pointing to each wallet's latest active
   step s < t (-1 if unseen before step t).
5. Fits StandardScaler ONLY on observed (has_prior_history == 1) wallet states from
   training prediction steps t in {2, ..., 29}. Keeps has_prior_history unscaled (0/1)
   and preserves exact 0.0 vectors across all 27 dimensions for unseen wallets.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TEMPORAL_DIR = PROCESSED_DIR / "temporal_dataset"
CAUSAL_DIR = PROCESSED_DIR / "causal_dataset"

NUM_TIME_STEPS = 49
TRAIN_END_STEP = 29

# Exact 27 causal wallet feature definitions (order is fixed & asserted).
CAUSAL_WALLET_COLUMNS: List[str] = [
    "has_prior_history",             # 0: unscaled binary indicator (1 if seen at t_prev < t, else 0)
    "causal_num_txs_total",          # 1: unique past transactions |T_<t(w)|
    "causal_num_txs_as_sender",      # 2: past sender txs |E_in_<t(w)|
    "causal_num_txs_as_receiver",    # 3: past receiver txs |E_out_<t(w)|
    "causal_num_active_steps",       # 4: distinct past steps s < t where w appeared
    "causal_steps_since_first_seen", # 5: t - first_step(w) (relative age; 0 if unseen)
    "causal_steps_since_last_seen",  # 6: t - last_step(w) (relative recency; 0 if unseen)
    "causal_active_span_steps",      # 7: last_step(w) - first_step(w) (0 if unseen)
    "causal_btc_transacted_total",   # 8: sum(total_BTC) over T_<t(w)
    "causal_btc_transacted_min",     # 9: min(total_BTC) over T_<t(w)
    "causal_btc_transacted_max",     # 10: max(total_BTC) over T_<t(w)
    "causal_btc_transacted_mean",    # 11: mean(total_BTC) over T_<t(w)
    "causal_btc_sent_total",         # 12: sum(in_BTC_total) over E_in_<t(w)
    "causal_btc_sent_min",           # 13: min(in_BTC_total) over E_in_<t(w)
    "causal_btc_sent_max",           # 14: max(in_BTC_total) over E_in_<t(w)
    "causal_btc_sent_mean",          # 15: mean(in_BTC_total) over E_in_<t(w)
    "causal_btc_received_total",     # 16: sum(out_BTC_total) over E_out_<t(w)
    "causal_btc_received_min",       # 17: min(out_BTC_total) over E_out_<t(w)
    "causal_btc_received_max",       # 18: max(out_BTC_total) over E_out_<t(w)
    "causal_btc_received_mean",      # 19: mean(out_BTC_total) over E_out_<t(w)
    "causal_fees_total",             # 20: sum(fees) over T_<t(w)
    "causal_fees_mean",              # 21: mean(fees) over T_<t(w)
    "causal_fees_max",               # 22: max(fees) over T_<t(w)
    "causal_fee_share_mean",         # 23: mean(fees / max(in_BTC_total, 1e-8)) over T_<t(w)
    "causal_sender_ratio",           # 24: |E_in_<t(w)| / max(|T_<t(w)|, 1)
    "causal_mean_tx_size",           # 25: mean(size) over T_<t(w)
    "causal_mean_tx_io_addrs",       # 26: mean(num_input_addresses + num_output_addresses) over T_<t(w)
]

CAUSAL_WALLET_DIM = len(CAUSAL_WALLET_COLUMNS)
assert CAUSAL_WALLET_DIM == 27, f"Expected 27 causal wallet features, got {CAUSAL_WALLET_DIM}."

# Indices in the 24-column static cumulative array (excluding cols 0, 5, 6 which depend on step t)
# Order of static columns corresponds to all cols in CAUSAL_WALLET_COLUMNS except:
#   idx 0 ('has_prior_history'), idx 5 ('causal_steps_since_first_seen'), idx 6 ('causal_steps_since_last_seen').
STATIC_FEATURE_INDICES_IN_27 = [i for i in range(CAUSAL_WALLET_DIM) if i not in (0, 5, 6)]
assert len(STATIC_FEATURE_INDICES_IN_27) == 24

# Among columns 1..26 (the 26 numeric features passed to StandardScaler), apply log1p to all
# non-negative magnitude/count/duration columns, leaving bounded ratio col 24 ('causal_sender_ratio') linear.
# Indices below are relative to the 26-column numeric slice X[:, 1:27] (so col_in_27 - 1).
LINEAR_ONLY_IN_27 = {CAUSAL_WALLET_COLUMNS.index("causal_sender_ratio")}
LOG1P_INDICES_IN_26 = [
    col_27 - 1
    for col_27 in range(1, CAUSAL_WALLET_DIM)
    if col_27 not in LINEAR_ONLY_IN_27
]

TX_ATTR_COLUMNS = [
    "txId",
    "Time step",
    "total_BTC",
    "fees",
    "size",
    "num_input_addresses",
    "num_output_addresses",
    "in_BTC_total",
    "out_BTC_total",
]


def load_node_mappings() -> Tuple[np.ndarray, np.ndarray, Dict[str, int], Dict[str, int]]:
    mappings = np.load(PROCESSED_DIR / "node_mappings.npz", allow_pickle=True)
    tx_ids = mappings["transaction_ids"].astype(str)
    wallet_ids = mappings["wallet_ids"].astype(str)
    tx_to_idx = {tid: i for i, tid in enumerate(tx_ids)}
    wallet_to_idx = {wid: i for i, wid in enumerate(wallet_ids)}
    return tx_ids, wallet_ids, tx_to_idx, wallet_to_idx


def compute_causal_wallet_state_tables(
    tx_df: pd.DataFrame,
    addr_tx_df: pd.DataFrame,
    tx_addr_df: pd.DataFrame,
    tx_to_idx: Dict[str, int],
    wallet_to_idx: Dict[str, int],
    num_wallets: int,
    num_steps: int = NUM_TIME_STEPS,
) -> Dict[str, np.ndarray]:
    """
    Build cumulative post-step wallet state tables and the strict-past lookup array
    using only (AddrTx, TxAddr, tx_df[TX_ATTR_COLUMNS]).

    Returns dictionary containing:
      - obs_wallet_idx: (N_obs,) int32
      - obs_after_step: (N_obs,) int8
      - obs_first_step: (N_obs,) int8
      - obs_static_raw: (N_obs, 24) float32
      - lookup_before_step: (num_steps, num_wallets) int32
    """
    # Map transaction attributes ordered by global tx index
    tx_idx_series = tx_df["txId"].astype(str).map(tx_to_idx)
    if tx_idx_series.isna().any():
        raise ValueError("Unknown txId found in tx_df.")

    num_tx = len(tx_to_idx)
    if len(tx_df) != num_tx:
        raise ValueError(f"Expected {num_tx} transactions, found {len(tx_df)}.")

    tx_ordered = tx_df.copy()
    tx_ordered["_tx_idx"] = tx_idx_series.to_numpy(dtype=np.int64)
    tx_ordered = tx_ordered.sort_values("_tx_idx").reset_index(drop=True)
    if not np.array_equal(tx_ordered["_tx_idx"].to_numpy(), np.arange(num_tx)):
        raise ValueError("Transaction index alignment mismatch.")

    tx_time = tx_ordered["Time step"].to_numpy(dtype=np.int8)
    total_btc = tx_ordered["total_BTC"].to_numpy(dtype=np.float64)
    in_btc = tx_ordered["in_BTC_total"].to_numpy(dtype=np.float64)
    out_btc = tx_ordered["out_BTC_total"].to_numpy(dtype=np.float64)
    fees = tx_ordered["fees"].to_numpy(dtype=np.float64)
    size = tx_ordered["size"].to_numpy(dtype=np.float64)
    io_addrs = (
        tx_ordered["num_input_addresses"].to_numpy(dtype=np.float64)
        + tx_ordered["num_output_addresses"].to_numpy(dtype=np.float64)
    )

    # Map edge endpoints
    in_w = addr_tx_df["input_address"].astype(str).map(wallet_to_idx)
    in_t = addr_tx_df["txId"].astype(str).map(tx_to_idx)
    if in_w.isna().any() or in_t.isna().any():
        raise ValueError("Unmapped endpoint in AddrTx_edgelist.")

    out_w = tx_addr_df["output_address"].astype(str).map(wallet_to_idx)
    out_t = tx_addr_df["txId"].astype(str).map(tx_to_idx)
    if out_w.isna().any() or out_t.isna().any():
        raise ValueError("Unmapped endpoint in TxAddr_edgelist.")

    in_w_arr = in_w.to_numpy(dtype=np.int32)
    in_t_arr = in_t.to_numpy(dtype=np.int32)
    out_w_arr = out_w.to_numpy(dtype=np.int32)
    out_t_arr = out_t.to_numpy(dtype=np.int32)

    # Verify zero NaNs on any transaction incident to AddrTx or TxAddr edges
    participating_txs = np.unique(np.concatenate([in_t_arr, out_t_arr]))
    for arr_name, arr in [
        ("total_BTC", total_btc),
        ("in_BTC_total", in_btc),
        ("out_BTC_total", out_btc),
        ("fees", fees),
        ("size", size),
        ("io_addrs", io_addrs),
    ]:
        if not np.all(np.isfinite(arr[participating_txs])):
            raise ValueError(f"Non-finite values in '{arr_name}' for wallet-connected txs.")

    # Build deduplicated (wallet_idx, tx_idx) events with exact is_sender / is_receiver flags
    all_w = np.concatenate([in_w_arr, out_w_arr])
    all_t = np.concatenate([in_t_arr, out_t_arr])
    all_sender = np.concatenate([
        np.ones(len(in_w_arr), dtype=np.int8),
        np.zeros(len(out_w_arr), dtype=np.int8),
    ])
    all_receiver = np.concatenate([
        np.zeros(len(in_w_arr), dtype=np.int8),
        np.ones(len(out_w_arr), dtype=np.int8),
    ])

    events_df = pd.DataFrame({
        "wallet_idx": all_w,
        "tx_idx": all_t,
        "is_sender": all_sender,
        "is_receiver": all_receiver,
    })
    events_df = (
        events_df.groupby(["wallet_idx", "tx_idx"], sort=False, as_index=False)
        .agg({"is_sender": "max", "is_receiver": "max"})
    )

    ev_w = events_df["wallet_idx"].to_numpy(dtype=np.int32)
    ev_t = events_df["tx_idx"].to_numpy(dtype=np.int32)
    ev_step = tx_time[ev_t].astype(np.int8)
    ev_is_in = events_df["is_sender"].to_numpy(dtype=np.int64)
    ev_is_out = events_df["is_receiver"].to_numpy(dtype=np.int64)

    ev_btc = total_btc[ev_t]
    ev_in_btc = in_btc[ev_t]
    ev_out_btc = out_btc[ev_t]
    ev_fees = fees[ev_t]
    ev_fee_share = ev_fees / np.maximum(ev_in_btc, 1e-8)
    ev_size = size[ev_t]
    ev_io = io_addrs[ev_t]

    # Mask sent/received BTC to +inf/-inf for clean per-step min/max over active role only
    ev_sent_sum = np.where(ev_is_in == 1, ev_in_btc, 0.0)
    ev_sent_min = np.where(ev_is_in == 1, ev_in_btc, np.inf)
    ev_sent_max = np.where(ev_is_in == 1, ev_in_btc, -np.inf)

    ev_recv_sum = np.where(ev_is_out == 1, ev_out_btc, 0.0)
    ev_recv_min = np.where(ev_is_out == 1, ev_out_btc, np.inf)
    ev_recv_max = np.where(ev_is_out == 1, ev_out_btc, -np.inf)

    step_df = pd.DataFrame({
        "wallet_idx": ev_w,
        "step": ev_step,
        "tx_cnt": np.ones(len(ev_w), dtype=np.int64),
        "in_cnt": ev_is_in,
        "out_cnt": ev_is_out,
        "btc_sum": ev_btc,
        "btc_min": ev_btc,
        "btc_max": ev_btc,
        "sent_sum": ev_sent_sum,
        "sent_min": ev_sent_min,
        "sent_max": ev_sent_max,
        "recv_sum": ev_recv_sum,
        "recv_min": ev_recv_min,
        "recv_max": ev_recv_max,
        "fees_sum": ev_fees,
        "fees_max": ev_fees,
        "fee_share_sum": ev_fee_share,
        "size_sum": ev_size,
        "io_sum": ev_io,
    })

    # Aggregate within each (wallet_idx, step), sorted chronologically per wallet
    step_agg = (
        step_df.groupby(["wallet_idx", "step"], sort=True, as_index=False)
        .agg({
            "tx_cnt": "sum",
            "in_cnt": "sum",
            "out_cnt": "sum",
            "btc_sum": "sum",
            "btc_min": "min",
            "btc_max": "max",
            "sent_sum": "sum",
            "sent_min": "min",
            "sent_max": "max",
            "recv_sum": "sum",
            "recv_min": "min",
            "recv_max": "max",
            "fees_sum": "sum",
            "fees_max": "max",
            "fee_share_sum": "sum",
            "size_sum": "sum",
            "io_sum": "sum",
        })
    )

    obs_wallet_idx = step_agg["wallet_idx"].to_numpy(dtype=np.int32)
    obs_after_step = step_agg["step"].to_numpy(dtype=np.int8)
    n_obs = len(obs_wallet_idx)

    # Cumulative scan along sorted (wallet_idx, step)
    g = step_agg.groupby("wallet_idx", sort=False)

    cum_txs = g["tx_cnt"].cumsum().to_numpy(dtype=np.float64)
    cum_in = g["in_cnt"].cumsum().to_numpy(dtype=np.float64)
    cum_out = g["out_cnt"].cumsum().to_numpy(dtype=np.float64)
    cum_active_steps = (g.cumcount() + 1).to_numpy(dtype=np.float64)
    obs_first_step = g["step"].transform("first").to_numpy(dtype=np.int8)
    active_span = (obs_after_step - obs_first_step).astype(np.float64)

    cum_btc_tot = g["btc_sum"].cumsum().to_numpy(dtype=np.float64)
    cum_btc_min = g["btc_min"].cummin().to_numpy(dtype=np.float64)
    cum_btc_max = g["btc_max"].cummax().to_numpy(dtype=np.float64)
    cum_btc_mean = cum_btc_tot / np.maximum(cum_txs, 1.0)

    cum_sent_tot = g["sent_sum"].cumsum().to_numpy(dtype=np.float64)
    cum_sent_min_raw = g["sent_min"].cummin().to_numpy(dtype=np.float64)
    cum_sent_max_raw = g["sent_max"].cummax().to_numpy(dtype=np.float64)
    has_sent = cum_in > 0.0
    cum_sent_min = np.where(has_sent, cum_sent_min_raw, 0.0)
    cum_sent_max = np.where(has_sent, cum_sent_max_raw, 0.0)
    cum_sent_mean = np.where(has_sent, cum_sent_tot / np.maximum(cum_in, 1.0), 0.0)

    cum_recv_tot = g["recv_sum"].cumsum().to_numpy(dtype=np.float64)
    cum_recv_min_raw = g["recv_min"].cummin().to_numpy(dtype=np.float64)
    cum_recv_max_raw = g["recv_max"].cummax().to_numpy(dtype=np.float64)
    has_recv = cum_out > 0.0
    cum_recv_min = np.where(has_recv, cum_recv_min_raw, 0.0)
    cum_recv_max = np.where(has_recv, cum_recv_max_raw, 0.0)
    cum_recv_mean = np.where(has_recv, cum_recv_tot / np.maximum(cum_out, 1.0), 0.0)

    cum_fees_tot = g["fees_sum"].cumsum().to_numpy(dtype=np.float64)
    cum_fees_mean = cum_fees_tot / np.maximum(cum_txs, 1.0)
    cum_fees_max = g["fees_max"].cummax().to_numpy(dtype=np.float64)
    cum_fee_share_mean = g["fee_share_sum"].cumsum().to_numpy(dtype=np.float64) / np.maximum(cum_txs, 1.0)

    cum_sender_ratio = cum_in / np.maximum(cum_txs, 1.0)
    cum_mean_size = g["size_sum"].cumsum().to_numpy(dtype=np.float64) / np.maximum(cum_txs, 1.0)
    cum_mean_io = g["io_sum"].cumsum().to_numpy(dtype=np.float64) / np.maximum(cum_txs, 1.0)

    # Assemble static 24-column array matching STATIC_FEATURE_INDICES_IN_27 order:
    # [1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
    obs_static_raw = np.column_stack([
        cum_txs,
        cum_in,
        cum_out,
        cum_active_steps,
        active_span,
        cum_btc_tot,
        cum_btc_min,
        cum_btc_max,
        cum_btc_mean,
        cum_sent_tot,
        cum_sent_min,
        cum_sent_max,
        cum_sent_mean,
        cum_recv_tot,
        cum_recv_min,
        cum_recv_max,
        cum_recv_mean,
        cum_fees_tot,
        cum_fees_mean,
        cum_fees_max,
        cum_fee_share_mean,
        cum_sender_ratio,
        cum_mean_size,
        cum_mean_io,
    ]).astype(np.float32)

    if obs_static_raw.shape != (n_obs, 24):
        raise AssertionError(f"Expected (N_obs, 24), got {obs_static_raw.shape}.")
    if not np.all(np.isfinite(obs_static_raw)):
        raise ValueError("Non-finite values generated in obs_static_raw.")

    # Build strict-past lookup table: for prediction step t in 1..num_steps,
    # lookup_before_step[t - 1, w] is the latest obs row with obs_after_step < t (<= t - 1).
    lookup_before_step = np.full((num_steps, num_wallets), -1, dtype=np.int32)
    obs_positions = np.arange(n_obs, dtype=np.int32)

    running_latest = np.full(num_wallets, -1, dtype=np.int32)
    # Since step t=1 has t_prev < 1 (empty), lookup_before_step[0] remains all -1.
    # For each prediction step t >= 2, incorporate obs rows with obs_after_step == t - 1.
    step_buckets = [np.flatnonzero(obs_after_step == s) for s in range(1, num_steps + 1)]
    for t in range(2, num_steps + 1):
        prev_bucket = step_buckets[t - 2]  # events from step (t - 1)
        if len(prev_bucket) > 0:
            # Wallet idx appears at most once per step; sequential assignment is exact
            running_latest[obs_wallet_idx[prev_bucket]] = obs_positions[prev_bucket]
        lookup_before_step[t - 1] = running_latest

    return {
        "obs_wallet_idx": obs_wallet_idx,
        "obs_after_step": obs_after_step,
        "obs_first_step": obs_first_step,
        "obs_static_raw": obs_static_raw,
        "lookup_before_step": lookup_before_step,
    }


def assemble_raw_causal_wallet_features(
    step: int,
    tables: Dict[str, np.ndarray],
    wallet_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Assemble the exact 27-dimensional unscaled causal wallet feature matrix for
    prediction step `step` (strictly using historical events from t_prev < step).
    Unseen wallets (lookup == -1) receive exact 0.0 across all 27 features.
    """
    if not 1 <= step <= tables["lookup_before_step"].shape[0]:
        raise ValueError(f"Step out of bounds: {step}")

    lookup_row = tables["lookup_before_step"][step - 1]
    if wallet_indices is not None:
        obs_rows = lookup_row[wallet_indices]
    else:
        obs_rows = lookup_row

    n_w = len(obs_rows)
    out = np.zeros((n_w, CAUSAL_WALLET_DIM), dtype=np.float32)

    valid_mask = obs_rows >= 0
    if not np.any(valid_mask):
        return out

    valid_obs = obs_rows[valid_mask]
    obs_after = tables["obs_after_step"][valid_obs]
    if np.any(obs_after >= step):
        raise ValueError(f"Causal violation: obs_after_step >= {step} referenced!")

    steps_since_first = (step - tables["obs_first_step"][valid_obs]).astype(np.float32)
    steps_since_last = (step - obs_after).astype(np.float32)

    out[valid_mask, 0] = 1.0  # has_prior_history
    out[valid_mask, 5] = steps_since_first
    out[valid_mask, 6] = steps_since_last
    out[np.ix_(valid_mask, STATIC_FEATURE_INDICES_IN_27)] = tables["obs_static_raw"][valid_obs]
    return out


def transform_numeric_for_scaler(x_numeric_26: np.ndarray) -> np.ndarray:
    """Apply deterministic log1p stabilization to magnitude/count/duration columns (1..26)."""
    x = np.array(x_numeric_26, dtype=np.float64, copy=True)
    x[:, LOG1P_INDICES_IN_26] = np.log1p(np.maximum(x[:, LOG1P_INDICES_IN_26], 0.0))
    return x


def fit_training_causal_scaler(
    tables: Dict[str, np.ndarray],
    train_end_step: int = TRAIN_END_STEP,
) -> StandardScaler:
    """
    Fit StandardScaler strictly on observed (has_prior_history == 1) wallet states
    from training prediction steps t in {2, ..., train_end_step}.
    Never accesses validation (30-39) or test (40-49) steps.
    """
    scaler = StandardScaler()
    total_obs_states = 0
    for step in range(2, train_end_step + 1):
        raw_t = assemble_raw_causal_wallet_features(step, tables)
        observed_mask = raw_t[:, 0] > 0.5
        if np.any(observed_mask):
            x_num = transform_numeric_for_scaler(raw_t[observed_mask, 1:])
            scaler.partial_fit(x_num)
            total_obs_states += int(observed_mask.sum())

    if int(scaler.n_samples_seen_) != total_obs_states:
        raise RuntimeError(
            f"Scaler sample count mismatch: {scaler.n_samples_seen_} vs {total_obs_states}"
        )
    return scaler


def normalize_causal_wallet_features(
    raw_features_27: np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    """
    Normalize 27-dim causal wallet features using the fitted training scaler:
      - Observed wallets (has_prior_history == 1): keep col 0 = 1.0 unscaled,
        log1p-stabilize numeric cols, apply scaler.transform to cols 1..26.
      - Unseen wallets (has_prior_history == 0): preserve exact 0.0 across all 27 cols.
    """
    if raw_features_27.shape[1] != CAUSAL_WALLET_DIM:
        raise ValueError(f"Expected 27 features, got {raw_features_27.shape[1]}.")

    out = np.zeros_like(raw_features_27, dtype=np.float32)
    observed = raw_features_27[:, 0] > 0.5
    if not np.any(observed):
        return out

    x_num = transform_numeric_for_scaler(raw_features_27[observed, 1:])
    x_scaled = scaler.transform(x_num).astype(np.float32)

    out[observed, 0] = 1.0
    out[observed, 1:] = x_scaled
    return out


def main() -> None:
    t0 = time.time()
    proc = psutil.Process(os.getpid())
    CAUSAL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BUILDING STRICTLY CAUSAL POINT-IN-TIME WALLET FEATURES (STAGE 3)")
    print("=" * 70)
    print(f"Causal feature dimension asserted: {CAUSAL_WALLET_DIM}")

    _, wallet_ids, tx_to_idx, wallet_to_idx = load_node_mappings()
    num_wallets = len(wallet_ids)

    print("Loading raw txs_features.csv (non-leakage intrinsic columns only)...")
    tx_df = pd.read_csv(RAW_DIR / "txs_features.csv", usecols=TX_ATTR_COLUMNS)
    tx_df["txId"] = tx_df["txId"].astype(str)

    print("Loading raw AddrTx_edgelist.csv & TxAddr_edgelist.csv...")
    addr_tx_df = pd.read_csv(RAW_DIR / "AddrTx_edgelist.csv", dtype=str)
    tx_addr_df = pd.read_csv(RAW_DIR / "TxAddr_edgelist.csv", dtype=str)

    print("Computing cumulative post-step wallet states & strict-past lookup...")
    tables = compute_causal_wallet_state_tables(
        tx_df=tx_df,
        addr_tx_df=addr_tx_df,
        tx_addr_df=tx_addr_df,
        tx_to_idx=tx_to_idx,
        wallet_to_idx=wallet_to_idx,
        num_wallets=num_wallets,
        num_steps=NUM_TIME_STEPS,
    )

    print(f"Observed (wallet, step) event states: {len(tables['obs_wallet_idx']):,}")
    print(f"Fitting StandardScaler strictly on observed wallet states from steps 2..{TRAIN_END_STEP}...")
    scaler = fit_training_causal_scaler(tables, train_end_step=TRAIN_END_STEP)
    print(f"Scaler fitted on {int(scaler.n_samples_seen_):,} observed wallet states (t <= {TRAIN_END_STEP}).")

    # Save artifacts in data/processed/causal_dataset/
    artifact_paths: Dict[str, Path] = {}
    for key, arr in tables.items():
        fname = f"causal_{key}.npy" if key != "lookup_before_step" else "causal_wallet_lookup_before_step.npy"
        if key.startswith("obs_"):
            fname = f"causal_{key}.npy"
        path = CAUSAL_DIR / fname
        np.save(path, arr)
        artifact_paths[key] = path

    cols_path = CAUSAL_DIR / "causal_wallet_columns.txt"
    with open(cols_path, "w") as f:
        f.write("\n".join(CAUSAL_WALLET_COLUMNS))
    artifact_paths["columns"] = cols_path

    scaler_path = CAUSAL_DIR / "causal_wallet_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    artifact_paths["scaler"] = scaler_path

    # Quick summary stats at key boundary steps
    boundary_summary = {}
    for s in [1, 2, 29, 30, 39, 40, 49]:
        prior_obs = int((tables["lookup_before_step"][s - 1] >= 0).sum())
        boundary_summary[str(s)] = {
            "wallets_with_prior_history": prior_obs,
            "wallets_without_prior_history": num_wallets - prior_obs,
        }

    metadata = {
        "causal_feature_dim": CAUSAL_WALLET_DIM,
        "static_cum_feature_dim": 24,
        "feature_columns": CAUSAL_WALLET_COLUMNS,
        "unscaled_binary_columns": ["has_prior_history"],
        "linear_scaled_columns": ["causal_sender_ratio"],
        "log1p_then_scaled_columns": [
            CAUSAL_WALLET_COLUMNS[idx + 1] for idx in LOG1P_INDICES_IN_26
        ],
        "num_wallets": num_wallets,
        "num_observed_wallet_step_states": int(len(tables["obs_wallet_idx"])),
        "train_scaler_max_prediction_step": TRAIN_END_STEP,
        "train_scaler_samples_seen": int(scaler.n_samples_seen_),
        "source_columns_used": TX_ATTR_COLUMNS,
        "excluded_sources": [
            "wallets_features.csv (all 55 original features excluded due to 1-49 horizon leakage)",
            "wallets_classes.csv",
            "txs_classes.csv",
            "Aggregate_feature_1..72",
            "out_txs_degree",
        ],
        "attribution_assumption": (
            "BTC and fee statistics reflect transaction-level amounts associated with participating "
            "wallets via AddrTx/TxAddr incidence, not per-wallet BTC splits; wallet aggregates are "
            "not network-conserving balances."
        ),
        "boundary_counts": boundary_summary,
    }
    meta_path = CAUSAL_DIR / "causal_wallet_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)
    artifact_paths["metadata"] = meta_path

    # Report sizes
    print("\nGenerated files in data/processed/causal_dataset/:")
    total_bytes = 0
    for name, p in artifact_paths.items():
        sz = p.stat().st_size
        total_bytes += sz
        if p.suffix == ".npy":
            arr_info = np.load(p, mmap_mode="r")
            print(f"  {p.name:40s} | shape={str(arr_info.shape):18s} | dtype={str(arr_info.dtype):8s} | size={sz / (1024**2):6.2f} MB")
        else:
            print(f"  {p.name:40s} | size={sz / 1024:7.2f} KB")

    mem = proc.memory_info()
    peak_mb = getattr(mem, "peak_wset", mem.rss) / (1024 ** 2)
    print(f"\nTotal disk storage: {total_bytes / (1024**2):.2f} MB | Runtime: {time.time() - t0:.2f} s | Peak RAM: {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()

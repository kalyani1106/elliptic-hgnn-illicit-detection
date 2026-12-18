from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv


EdgeType = Tuple[str, str, str]


class HeteroSAGE(nn.Module):
    """
    Base relation-aware Heterogeneous GraphSAGE model for illicit transaction
    classification over transaction and wallet node types.

    Architecture:
      1. Separate linear projections + LayerNorm + ReLU + Dropout for each node type.
      2. L layers of HeteroConv using relation-specific SAGEConv operators,
         followed by LayerNorm, residual skip connection, ReLU, and Dropout.
         The final layer only updates 'transaction' nodes since only transaction
         embeddings are passed to the classification head.
      3. Optional initial-projection skip concatenation on transaction embeddings.
      4. 2-layer MLP binary classification head outputting raw logits.

    Modular design allows extending or replacing the HeteroConv aggregation
    module with adaptive relation weighting in subsequent stages.
    """

    def __init__(
        self,
        tx_in_channels: int,
        wallet_in_channels: int,
        edge_types: List[EdgeType],
        hidden_channels: int = 32,
        num_layers: int = 2,
        dropout: float = 0.3,
        hetero_aggr: str = "sum",
        sage_aggr: str = "mean",
        use_residual: bool = True,
        use_skip_input: bool = True,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")

        self.tx_in_channels = tx_in_channels
        self.wallet_in_channels = wallet_in_channels
        self.edge_types = list(edge_types)
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.hetero_aggr = hetero_aggr
        self.sage_aggr = sage_aggr
        self.use_residual = use_residual
        self.use_skip_input = use_skip_input

        # Type-specific input projections into a shared hidden space
        self.input_proj = nn.ModuleDict({
            "transaction": nn.Sequential(
                nn.Linear(tx_in_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ),
            "wallet": nn.Sequential(
                nn.Linear(wallet_in_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ),
        })

        # Relation-aware message-passing layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.layer_target_types: List[List[str]] = []

        for layer_idx in range(num_layers):
            is_last = layer_idx == (num_layers - 1)
            layer_edge_types = (
                [et for et in self.edge_types if et[2] == "transaction"]
                if is_last
                else self.edge_types
            )
            if not layer_edge_types:
                raise ValueError(
                    "Final layer has no edge types targeting 'transaction'."
                )

            rel_convs = {
                edge_type: SAGEConv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                    aggr=sage_aggr,
                )
                for edge_type in layer_edge_types
            }
            self.convs.append(HeteroConv(rel_convs, aggr=hetero_aggr))

            target_types = ["transaction"] if is_last else ["transaction", "wallet"]
            self.layer_target_types.append(target_types)
            self.norms.append(
                nn.ModuleDict({
                    nt: nn.LayerNorm(hidden_channels)
                    for nt in target_types
                })
            )

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        clf_in_dim = hidden_channels * 2 if use_skip_input else hidden_channels
        clf_mid_dim = max(hidden_channels // 2, 16)

        self.classifier = nn.Sequential(
            nn.Linear(clf_in_dim, clf_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(clf_mid_dim, 1),
        )

    def encode(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute node embeddings after heterogeneous message passing."""
        h_0 = {
            node_type: self.input_proj[node_type](x)
            for node_type, x in x_dict.items()
        }

        h = dict(h_0)

        for conv, norm_dict, target_types in zip(
            self.convs, self.norms, self.layer_target_types
        ):
            layer_edges = {
                et: edge_index_dict[et]
                for et in conv.convs.keys()
                if et in edge_index_dict
            }
            out = conv(h, layer_edges)
            next_h: Dict[str, torch.Tensor] = {}

            for node_type in target_types:
                # Carry forward if a target node type has no incoming edges
                # under a relation-ablation configuration.
                msg = out.get(node_type, h[node_type])
                msg = norm_dict[node_type](msg)
                if self.use_residual:
                    msg = msg + h[node_type]
                msg = self.act(msg)
                msg = self.dropout(msg)
                next_h[node_type] = msg

            h = next_h

        return h_0["transaction"], h

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        return_embeddings: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Return transaction logits of shape [num_transactions]."""
        tx_h0, h_dict = self.encode(x_dict, edge_index_dict)
        tx_h = h_dict["transaction"]

        if self.use_skip_input:
            tx_repr = torch.cat([tx_h0, tx_h], dim=-1)
        else:
            tx_repr = tx_h

        logits = self.classifier(tx_repr).squeeze(-1)

        if return_embeddings:
            return logits, tx_repr
        return logits


def _edge_type_key(edge_type: EdgeType) -> str:
    return f"{edge_type[0]}__{edge_type[1]}__{edge_type[2]}"


class AdaptiveRelationConv(nn.Module):
    """
    One heterogeneous message-passing layer with learnable per-target-node-type
    relation attention weights (trainable logits + softmax).

    For each target node type d, incoming relation messages are computed with
    relation-specific SAGEConv operators and weighted by softmax(logits[d])
    BEFORE summing across relations.
    """

    def __init__(
        self,
        edge_types: List[EdgeType],
        hidden_channels: int,
        sage_aggr: str = "mean",
    ):
        super().__init__()
        self.edge_types = list(edge_types)
        self.hidden_channels = hidden_channels

        self.target_edges: Dict[str, List[EdgeType]] = {}
        for et in self.edge_types:
            dst_type = et[2]
            self.target_edges.setdefault(dst_type, []).append(et)

        self.rel_convs = nn.ModuleDict({
            _edge_type_key(et): SAGEConv(
                (hidden_channels, hidden_channels),
                hidden_channels,
                aggr=sage_aggr,
            )
            for et in self.edge_types
        })

        # Separate trainable relation logits per target node type
        self.rel_logits = nn.ParameterDict({
            dst_type: nn.Parameter(torch.zeros(len(ets)))
            for dst_type, ets in self.target_edges.items()
        })

    def get_weights_dict(self) -> Dict[str, Dict[str, float]]:
        """Return detached softmax relation weights keyed by target node type."""
        weights_out: Dict[str, Dict[str, float]] = {}
        with torch.no_grad():
            for dst_type, ets in self.target_edges.items():
                probs = torch.softmax(self.rel_logits[dst_type], dim=0).cpu().tolist()
                weights_out[dst_type] = {
                    f"{et[0]}->{et[1]}->{et[2]}": float(w)
                    for et, w in zip(ets, probs)
                }
        return weights_out

    def forward(
        self,
        h_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        out_dict: Dict[str, torch.Tensor] = {}

        for dst_type, ets in self.target_edges.items():
            active = [
                (idx, et)
                for idx, et in enumerate(ets)
                if et in edge_index_dict
            ]
            if not active:
                continue

            active_indices = torch.tensor(
                [idx for idx, _ in active],
                dtype=torch.long,
                device=self.rel_logits[dst_type].device,
            )
            weights = torch.softmax(self.rel_logits[dst_type][active_indices], dim=0)

            agg = None
            for w_pos, (_, et) in enumerate(active):
                src_type = et[0]
                conv = self.rel_convs[_edge_type_key(et)]
                msg = conv((h_dict[src_type], h_dict[dst_type]), edge_index_dict[et])
                weighted_msg = weights[w_pos] * msg
                agg = weighted_msg if agg is None else (agg + weighted_msg)

            out_dict[dst_type] = agg

        return out_dict


class AdaptiveRelationHGNN(nn.Module):
    """
    Relation-aware Heterogeneous GNN with layer-specific, target-node-type-specific
    adaptive relation weighting.

    Shares identical input projections, LayerNorm, residual connections, skip-input
    concatenation, and 2-layer MLP head with HeteroSAGE for controlled comparisons,
    replacing unweighted HeteroConv('sum') with AdaptiveRelationConv.
    """

    def __init__(
        self,
        tx_in_channels: int,
        wallet_in_channels: int,
        edge_types: List[EdgeType],
        hidden_channels: int = 32,
        num_layers: int = 2,
        dropout: float = 0.3,
        sage_aggr: str = "mean",
        use_residual: bool = True,
        use_skip_input: bool = True,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")

        self.tx_in_channels = tx_in_channels
        self.wallet_in_channels = wallet_in_channels
        self.edge_types = list(edge_types)
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.sage_aggr = sage_aggr
        self.use_residual = use_residual
        self.use_skip_input = use_skip_input

        self.input_proj = nn.ModuleDict({
            "transaction": nn.Sequential(
                nn.Linear(tx_in_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ),
            "wallet": nn.Sequential(
                nn.Linear(wallet_in_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ),
        })

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.layer_target_types: List[List[str]] = []

        for layer_idx in range(num_layers):
            is_last = layer_idx == (num_layers - 1)
            layer_edge_types = (
                [et for et in self.edge_types if et[2] == "transaction"]
                if is_last
                else self.edge_types
            )
            if not layer_edge_types:
                raise ValueError(
                    "Final layer has no edge types targeting 'transaction'."
                )

            self.convs.append(
                AdaptiveRelationConv(
                    edge_types=layer_edge_types,
                    hidden_channels=hidden_channels,
                    sage_aggr=sage_aggr,
                )
            )

            target_types = ["transaction"] if is_last else ["transaction", "wallet"]
            self.layer_target_types.append(target_types)
            self.norms.append(
                nn.ModuleDict({
                    nt: nn.LayerNorm(hidden_channels)
                    for nt in target_types
                })
            )

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        clf_in_dim = hidden_channels * 2 if use_skip_input else hidden_channels
        clf_mid_dim = max(hidden_channels // 2, 16)

        self.classifier = nn.Sequential(
            nn.Linear(clf_in_dim, clf_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(clf_mid_dim, 1),
        )

    def get_relation_weights(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Return layer-by-layer learned softmax relation weights per target node type."""
        return {
            f"layer_{idx}": conv.get_weights_dict()
            for idx, conv in enumerate(self.convs)
        }

    def encode(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h_0 = {
            node_type: self.input_proj[node_type](x)
            for node_type, x in x_dict.items()
        }

        h = dict(h_0)

        for conv, norm_dict, target_types in zip(
            self.convs, self.norms, self.layer_target_types
        ):
            out = conv(h, edge_index_dict)
            next_h: Dict[str, torch.Tensor] = {}

            for node_type in target_types:
                msg = out.get(node_type, h[node_type])
                msg = norm_dict[node_type](msg)
                if self.use_residual:
                    msg = msg + h[node_type]
                msg = self.act(msg)
                msg = self.dropout(msg)
                next_h[node_type] = msg

            h = next_h

        return h_0["transaction"], h

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        return_embeddings: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        tx_h0, h_dict = self.encode(x_dict, edge_index_dict)
        tx_h = h_dict["transaction"]

        if self.use_skip_input:
            tx_repr = torch.cat([tx_h0, tx_h], dim=-1)
        else:
            tx_repr = tx_h

        logits = self.classifier(tx_repr).squeeze(-1)

        if return_embeddings:
            return logits, tx_repr
        return logits


def build_hgnn_model(
    tx_in_channels: int,
    wallet_in_channels: int,
    edge_types: List[EdgeType],
    model_type: str = "heterosage",
    **kwargs,
) -> nn.Module:
    """Factory function for modular HGNN architecture variants."""
    key = model_type.lower()
    if key == "heterosage":
        return HeteroSAGE(
            tx_in_channels=tx_in_channels,
            wallet_in_channels=wallet_in_channels,
            edge_types=edge_types,
            **kwargs,
        )
    if key == "adaptive_hgnn":
        kwargs.pop("hetero_aggr", None)
        return AdaptiveRelationHGNN(
            tx_in_channels=tx_in_channels,
            wallet_in_channels=wallet_in_channels,
            edge_types=edge_types,
            **kwargs,
        )
    raise ValueError(f"Unknown HGNN model_type: '{model_type}'.")


if __name__ == "__main__":
    import argparse
    import os
    import time
    import psutil
    from hgnn_data import load_temporal_hetero_snapshot, FEATURE_VARIANTS

    parser = argparse.ArgumentParser(description="Verify HGNN model on step-29 graph.")
    parser.add_argument(
        "--model-type",
        type=str,
        default="adaptive_hgnn",
        choices=["heterosage", "adaptive_hgnn"],
    )
    args = parser.parse_args()

    proc = psutil.Process(os.getpid())

    def _mem_stats() -> Tuple[float, float]:
        info = proc.memory_info()
        rss = info.rss / (1024 ** 2)
        peak = getattr(info, "peak_wset", info.rss) / (1024 ** 2)
        return rss, peak

    print("=" * 65)
    print(f"STEP-29 HGNN VERIFICATION ({args.model_type})")
    print("=" * 65)

    t0 = time.time()
    data = load_temporal_hetero_snapshot(
        step=29,
        feature_variant="full",
        include_reverse_edges=True,
        compact_wallets=True,
        verify=True,
    )
    rss, peak = _mem_stats()
    print(f"Loaded & verified step-29 in {time.time() - t0:.2f} s | RSS={rss:.1f} MB | Peak={peak:.1f} MB")

    tx = data["transaction"]
    wallet = data["wallet"]
    print(f"transaction.x: {tuple(tx.x.shape)} ({tx.x.dtype}), finite={bool(torch.isfinite(tx.x).all())}")
    print(f"wallet.x:      {tuple(wallet.x.shape)} ({wallet.x.dtype}), finite={bool(torch.isfinite(wallet.x).all())}")

    torch.manual_seed(42)
    model = build_hgnn_model(
        tx_in_channels=FEATURE_VARIANTS["full"],
        wallet_in_channels=wallet.x.shape[1],
        edge_types=data.edge_types,
        model_type=args.model_type,
        hidden_channels=32,
        num_layers=2,
        dropout=0.3,
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    y_train = tx.binary_y[tx.train_mask].float()
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos]))

    model.train()
    model.zero_grad()
    t1 = time.time()
    logits = model(data.x_dict, data.edge_index_dict)
    assert logits.shape == (tx.num_nodes,)
    assert torch.isfinite(logits).all()

    loss = criterion(logits[tx.train_mask], y_train)
    assert torch.isfinite(loss)
    loss.backward()

    missing_or_bad = [
        name
        for name, p in model.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all()
    ]
    assert not missing_or_bad, f"Missing or non-finite gradients: {missing_or_bad}"

    rss, peak = _mem_stats()
    print(f"Forward+Backward time: {time.time() - t1:.2f} s | Loss={loss.item():.4f}")
    print(f"Logits shape: {tuple(logits.shape)}, finite: True")
    print("All parameter gradients non-None and finite: True")

    if hasattr(model, "get_relation_weights"):
        rel_weights = model.get_relation_weights()
        print("Initial relation weights & rel_logits gradients:")
        for layer_name, target_dict in rel_weights.items():
            for dst_type, rel_map in target_dict.items():
                weight_sum = sum(rel_map.values())
                assert abs(weight_sum - 1.0) < 1e-5, f"Weights do not sum to 1: {weight_sum}"
                grad = model.convs[int(layer_name.split('_')[1])].rel_logits[dst_type].grad
                print(f"  {layer_name} [{dst_type}] (sum={weight_sum:.4f}): {rel_map}")
                print(f"    rel_logits.grad={grad.tolist()}")

    print(f"Post-step RSS={rss:.1f} MB | Peak Working Set={peak:.1f} MB")
    print("VERIFICATION PASSED!")

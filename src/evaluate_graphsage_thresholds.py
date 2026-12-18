import gc
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE = "data/processed/temporal_dataset/"
GRAPH_DIR = "data/processed/temporal_graph_views/"
MODEL_DIR = "models/"
RESULT_DIR = "results/"

VARIANTS = {
    "local_only": 93,
    "local_plus_other": 110,
    "full": 182
}


class GraphSAGE(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.conv1 = SAGEConv(input_channels, 64)
        self.conv2 = SAGEConv(64, 32)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = torch.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        return self.classifier(x).squeeze(-1)


def load_data(step, variant):

    graph = torch.load(
        GRAPH_DIR + f"temporal_graph_step_{step:02d}.pt",
        map_location="cpu",
        weights_only=False
    )

    tx_time = np.load(BASE + "transaction_time.npy")
    indices = np.flatnonzero(tx_time <= step)

    features = np.load(
        BASE + f"transaction_features_{variant}_normalized.npy",
        mmap_mode="r"
    )

    x = torch.from_numpy(
        np.asarray(features[indices], dtype=np.float32).copy()
    )

    tx = graph["transaction"]

    assert x.shape[0] == tx.num_nodes
    assert np.array_equal(
        tx.time_step.numpy(), tx_time[indices]
    )

    edge_index = graph[
        "transaction", "transaction_flow", "transaction"
    ].edge_index

    edge_index = to_undirected(
        edge_index, num_nodes=tx.num_nodes
    )

    return x, edge_index, tx.binary_y.clone(), tx.val_mask.clone(), tx.test_mask.clone()


def calculate_metrics(y, probabilities, threshold):

    pred = (probabilities >= threshold).astype(int)

    return {
        "PR-AUC": float(average_precision_score(y, probabilities)),
        "ROC-AUC": float(roc_auc_score(y, probabilities)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Confusion Matrix": confusion_matrix(y, pred).tolist()
    }


all_results = []

for variant, dimensions in VARIANTS.items():

    print("\n" + "=" * 60)
    print("Evaluating:", variant)

    model = GraphSAGE(dimensions)

    checkpoint = MODEL_DIR + f"graphsage_{variant}_best.pt"

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    # Validation predictions.
    x, edges, labels, val_mask, _ = load_data(39, variant)

    with torch.no_grad():
        logits = model(x, edges)
        val_prob = torch.sigmoid(logits[val_mask]).numpy()

    val_true = labels[val_mask].numpy().astype(int)

    thresholds = np.arange(0.10, 1.00, 0.01)

    threshold_scores = [
        f1_score(
            val_true,
            (val_prob >= t).astype(int),
            zero_division=0
        )
        for t in thresholds
    ]

    best_idx = int(np.argmax(threshold_scores))
    threshold = float(thresholds[best_idx])

    val_results = calculate_metrics(
        val_true, val_prob, threshold
    )

    print("Best validation threshold:", threshold)
    print("Validation F1:", val_results["F1"])

    del x, edges, labels, val_mask
    del logits, val_prob, val_true
    gc.collect()

    # Test predictions.
    x, edges, labels, _, test_mask = load_data(49, variant)

    with torch.no_grad():
        logits = model(x, edges)
        test_prob = torch.sigmoid(logits[test_mask]).numpy()

    test_true = labels[test_mask].numpy().astype(int)

    test_results = calculate_metrics(
        test_true, test_prob, threshold
    )

    print("\nTest results:")
    for key, value in test_results.items():
        print(key, ":", value)

    all_results.append({
        "variant": variant,
        "features": dimensions,
        "threshold": threshold,
        "validation": val_results,
        "test": test_results
    })

    with open(
        RESULT_DIR + "graphsage_threshold_results.json", "w"
    ) as f:
        json.dump(all_results, f, indent=4)

    del model, x, edges, labels, test_mask
    del logits, test_prob, test_true
    gc.collect()


rows = []

for result in all_results:
    test = result["test"]

    rows.append({
        "Feature Variant": result["variant"],
        "Features": result["features"],
        "Threshold": result["threshold"],
        "Test PR-AUC": test["PR-AUC"],
        "Test ROC-AUC": test["ROC-AUC"],
        "Test Precision": test["Precision"],
        "Test Recall": test["Recall"],
        "Test F1": test["F1"]
    })

df = pd.DataFrame(rows)

df.to_csv(
    RESULT_DIR + "graphsage_threshold_comparison.csv",
    index=False
)

print("\nFINAL THRESHOLD COMPARISON")
print(df.to_string(index=False))

print("\nSaved results/graphsage_threshold_results.json")
print("Saved results/graphsage_threshold_comparison.csv")

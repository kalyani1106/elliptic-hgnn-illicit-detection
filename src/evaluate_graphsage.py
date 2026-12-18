import json
import numpy as np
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
GRAPH_PATH = "data/processed/temporal_graph_views/temporal_graph_step_49.pt"

class GraphSAGE(nn.Module):
    def __init__(self, input_channels, hidden_channels=64):
        super().__init__()
        self.conv1 = SAGEConv(input_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 32)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = torch.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        return self.classifier(x).squeeze(-1)

print("Loading saved GraphSAGE model...")
model = GraphSAGE(182, 64)
model.load_state_dict(
    torch.load("models/graphsage_best.pt", map_location="cpu", weights_only=True)
)
model.eval()

print("Loading test graph...")
graph = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)

tx_time = np.load(BASE + "transaction_time.npy")
normalized = np.load(
    BASE + "transaction_features_full_normalized.npy",
    mmap_mode="r"
)

global_indices = np.flatnonzero(tx_time <= 49)

x = torch.from_numpy(
    np.asarray(normalized[global_indices], dtype=np.float32).copy()
)

tx = graph["transaction"]

assert len(global_indices) == tx.num_nodes
assert np.array_equal(tx.time_step.numpy(), tx_time[global_indices])

edge_index = graph[
    "transaction", "transaction_flow", "transaction"
].edge_index

edge_index = to_undirected(edge_index, num_nodes=tx.num_nodes)

test_mask = tx.test_mask
y_true = tx.binary_y[test_mask].numpy().astype(int)

print("Test transactions:", len(y_true))
print("Illicit:", int((y_true == 1).sum()))
print("Licit:", int((y_true == 0).sum()))

print("\nGenerating predictions...")
with torch.no_grad():
    logits = model(x, edge_index)
    probabilities = torch.sigmoid(logits[test_mask]).numpy()

threshold = 0.90
predictions = (probabilities >= threshold).astype(int)

results = {
    "model": "GraphSAGE",
    "threshold": threshold,
    "PR-AUC": float(average_precision_score(y_true, probabilities)),
    "ROC-AUC": float(roc_auc_score(y_true, probabilities)),
    "Precision": float(precision_score(y_true, predictions, zero_division=0)),
    "Recall": float(recall_score(y_true, predictions, zero_division=0)),
    "F1": float(f1_score(y_true, predictions, zero_division=0)),
    "Confusion Matrix": confusion_matrix(y_true, predictions).tolist()
}

print("\n" + "=" * 45)
print("GRAPHSAGE TEST RESULTS")
print("=" * 45)

for key, value in results.items():
    print(key, ":", value)

with open("results/graphsage_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nSaved: results/graphsage_results.json")

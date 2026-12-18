import os
import copy
import random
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

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
EPOCHS = 100
PATIENCE = 15
HIDDEN_CHANNELS = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
DROPOUT = 0.3

BASE = "data/processed/temporal_dataset/"
GRAPH_DIR = "data/processed/temporal_graph_views/"
MODEL_DIR = "models/"
RESULT_DIR = "results/"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
print("Device:", device)


# --------------------------------------------------
# Model
# --------------------------------------------------

class GraphSAGE(nn.Module):

    def __init__(self, input_channels, hidden_channels=64):
        super().__init__()

        self.conv1 = SAGEConv(input_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 32)

        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        return self.classifier(x).squeeze(-1)


# --------------------------------------------------
# Load one temporal graph and normalized features
# --------------------------------------------------

tx_time = np.load(BASE + "transaction_time.npy")

normalized = np.load(
    BASE + "transaction_features_full_normalized.npy",
    mmap_mode="r"
)


def load_graph(step):

    path = GRAPH_DIR + f"temporal_graph_step_{step:02d}.pt"

    print(f"\nLoading graph at step {step}...")

    graph = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    # Reconstruct original transaction indices.
    global_indices = np.flatnonzero(tx_time <= step)

    # Replace raw graph features with normalized features.
    features = np.asarray(
        normalized[global_indices],
        dtype=np.float32
    ).copy()

    tx = graph["transaction"]

    assert len(global_indices) == tx.num_nodes
    assert np.array_equal(
        tx.time_step.numpy(),
        tx_time[global_indices]
    )

    x = torch.from_numpy(features)

    # Use transaction-flow edges only.
    edge_index = tx.edge_index if hasattr(tx, "edge_index") else None

    # HeteroData stores this relation separately.
    edge_index = graph[
        "transaction", "transaction_flow", "transaction"
    ].edge_index

    # Symmetric neighborhood aggregation.
    edge_index = to_undirected(
        edge_index,
        num_nodes=tx.num_nodes
    )

    y = tx.binary_y.clone()

    train_mask = tx.train_mask.clone()
    val_mask = tx.val_mask.clone()
    test_mask = tx.test_mask.clone()

    print("Nodes:", x.shape[0])
    print("Features:", x.shape[1])
    print("Undirected edges:", edge_index.shape[1])
    print("Train samples:", int(train_mask.sum()))
    print("Validation samples:", int(val_mask.sum()))
    print("Test samples:", int(test_mask.sum()))

    return {
        "x": x,
        "edge_index": edge_index,
        "y": y,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask
    }


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "PR-AUC": average_precision_score(y_true, probabilities),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Confusion Matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


def get_best_threshold(y_true, probabilities):

    thresholds = np.arange(0.10, 0.91, 0.01)

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold


# --------------------------------------------------
# Load training graph
# --------------------------------------------------

train_graph = load_graph(29)

x_train = train_graph["x"]
edge_train = train_graph["edge_index"]
y_train = train_graph["y"]
train_mask = train_graph["train_mask"]

# Labels: illicit = 1, licit = 0.
train_labels = y_train[train_mask].float()

positive = (train_labels == 1).sum().item()
negative = (train_labels == 0).sum().item()

pos_weight = torch.tensor(
    [negative / positive],
    dtype=torch.float32
)

print("\nTraining class distribution:")
print("Illicit:", positive)
print("Licit:", negative)
print("Positive class weight:", pos_weight.item())


# --------------------------------------------------
# Initialize model
# --------------------------------------------------

model = GraphSAGE(
    input_channels=x_train.shape[1],
    hidden_channels=HIDDEN_CHANNELS
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

best_val_pr_auc = -1
best_epoch = 0
patience_counter = 0

best_model_state = None


# --------------------------------------------------
# Load validation graph
# --------------------------------------------------

val_graph = load_graph(39)

x_val = val_graph["x"]
edge_val = val_graph["edge_index"]
y_val = val_graph["y"]
val_mask = val_graph["val_mask"]

val_true = y_val[val_mask].numpy().astype(int)


# --------------------------------------------------
# Training
# --------------------------------------------------

print("\nStarting GraphSAGE training...\n")

for epoch in range(1, EPOCHS + 1):

    model.train()
    optimizer.zero_grad()

    logits = model(x_train, edge_train)

    loss = criterion(
        logits[train_mask],
        train_labels
    )

    loss.backward()
    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_logits = model(x_val, edge_val)

        val_probabilities = torch.sigmoid(
            val_logits[val_mask]
        ).numpy()

    val_pr_auc = average_precision_score(
        val_true,
        val_probabilities
    )

    val_roc_auc = roc_auc_score(
        val_true,
        val_probabilities
    )

    print(
        f"Epoch {epoch:03d} | "
        f"Loss: {loss.item():.4f} | "
        f"Val PR-AUC: {val_pr_auc:.4f} | "
        f"Val ROC-AUC: {val_roc_auc:.4f}"
    )

    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc
        best_epoch = epoch
        patience_counter = 0

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_model_state,
            MODEL_DIR + "graphsage_best.pt"
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# --------------------------------------------------
# Restore best model
# --------------------------------------------------

print("\nBest epoch:", best_epoch)
print("Best validation PR-AUC:", best_val_pr_auc)

model.load_state_dict(best_model_state)
model.eval()

# Select threshold using validation predictions.
with torch.no_grad():

    val_logits = model(x_val, edge_val)

    val_probabilities = torch.sigmoid(
        val_logits[val_mask]
    ).numpy()

best_threshold = get_best_threshold(
    val_true,
    val_probabilities
)

print("\nBest validation threshold:", best_threshold)

val_metrics = calculate_metrics(
    val_true,
    val_probabilities,
    best_threshold
)

print("\nVALIDATION RESULTS")
for key, value in val_metrics.items():
    print(key, ":", value)


# --------------------------------------------------
# Test evaluation
# --------------------------------------------------

del val_graph, x_val, edge_val, y_val, val_mask
del train_graph, x_train, edge_train, y_train, train_mask
del normalized

import gc
gc.collect()

test_graph = load_graph(49)

x_test = test_graph["x"]
edge_test = test_graph["edge_index"]
y_test = test_graph["y"]
test_mask = test_graph["test_mask"]

test_true = y_test[test_mask].numpy().astype(int)

with torch.no_grad():

    test_logits = model(x_test, edge_test)

    test_probabilities = torch.sigmoid(
        test_logits[test_mask]
    ).numpy()

test_metrics = calculate_metrics(
    test_true,
    test_probabilities,
    best_threshold
)

print("\n" + "=" * 55)
print("FINAL GRAPHSAGE TEST RESULTS")
print("=" * 55)

print("Best epoch:", best_epoch)
print("Validation threshold:", best_threshold)

for key, value in test_metrics.items():
    print(key, ":", value)

print("\nTest class distribution:")
print("Illicit:", int((test_true == 1).sum()))
print("Licit:", int((test_true == 0).sum()))

# Save results.
import json

results = {
    "model": "GraphSAGE",
    "feature_variant": "full_182",
    "best_epoch": best_epoch,
    "best_validation_pr_auc": float(best_val_pr_auc),
    "threshold": float(best_threshold),
    "validation": val_metrics,
    "test": test_metrics
}

with open(
    RESULT_DIR + "graphsage_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nSaved model: models/graphsage_best.pt")
print("Saved results: results/graphsage_results.json")
print("\nGraphSAGE experiment completed.")

import os
import gc
import json
import random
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

SEED = 42
EPOCHS = 100
PATIENCE = 15
HIDDEN = 64
LR = 0.001
WEIGHT_DECAY = 1e-5
DROPOUT = 0.3

BASE = "data/processed/temporal_dataset/"
GRAPH_DIR = "data/processed/temporal_graph_views/"
MODEL_DIR = "models/"
RESULT_DIR = "results/"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

VARIANTS = {
    "local_only": 93,
    "local_plus_other": 110,
    "full": 182
}


class GraphSAGE(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.conv1 = SAGEConv(input_channels, HIDDEN)
        self.conv2 = SAGEConv(HIDDEN, 32)
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = torch.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        return self.classifier(x).squeeze(-1)


def load_graph(step, feature_file):

    graph = torch.load(
        GRAPH_DIR + f"temporal_graph_step_{step:02d}.pt",
        map_location="cpu",
        weights_only=False
    )

    tx_time = np.load(BASE + "transaction_time.npy")
    global_indices = np.flatnonzero(tx_time <= step)

    normalized = np.load(
        BASE + feature_file,
        mmap_mode="r"
    )

    x = torch.from_numpy(
        np.asarray(
            normalized[global_indices],
            dtype=np.float32
        ).copy()
    )

    tx = graph["transaction"]

    assert x.shape[0] == tx.num_nodes
    assert np.array_equal(
        tx.time_step.numpy(),
        tx_time[global_indices]
    )

    edge_index = graph[
        "transaction", "transaction_flow", "transaction"
    ].edge_index

    edge_index = to_undirected(
        edge_index,
        num_nodes=tx.num_nodes
    )

    return {
        "x": x,
        "edge_index": edge_index,
        "y": tx.binary_y.clone(),
        "train_mask": tx.train_mask.clone(),
        "val_mask": tx.val_mask.clone(),
        "test_mask": tx.test_mask.clone()
    }


def metrics(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "PR-AUC": float(
            average_precision_score(y_true, probabilities)
        ),
        "ROC-AUC": float(
            roc_auc_score(y_true, probabilities)
        ),
        "Precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "F1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "Confusion Matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


def best_threshold(y_true, probabilities):

    thresholds = np.arange(0.10, 0.901, 0.01)

    scores = [
        f1_score(
            y_true,
            (probabilities >= t).astype(int),
            zero_division=0
        )
        for t in thresholds
    ]

    index = int(np.argmax(scores))
    return float(thresholds[index])


def run_experiment(variant, dimensions):

    print("\n" + "=" * 65)
    print(f"GRAPH SAGE ABLATION: {variant} ({dimensions} features)")
    print("=" * 65)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    feature_file = f"transaction_features_{variant}_normalized.npy"

    # Load training and validation snapshots.
    train = load_graph(29, feature_file)
    val = load_graph(39, feature_file)

    assert train["x"].shape[1] == dimensions
    assert val["x"].shape[1] == dimensions

    train_mask = train["train_mask"]
    val_mask = val["val_mask"]

    train_labels = train["y"][train_mask].float()
    val_true = val["y"][val_mask].numpy().astype(int)

    positive = int((train_labels == 1).sum())
    negative = int((train_labels == 0).sum())

    pos_weight = torch.tensor(
        [negative / positive],
        dtype=torch.float32
    )

    model = GraphSAGE(dimensions)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    best_pr_auc = -1
    best_epoch = 0
    patience_count = 0
    best_state = None

    checkpoint = MODEL_DIR + f"graphsage_{variant}_best.pt"

    # Training.
    for epoch in range(1, EPOCHS + 1):

        model.train()
        optimizer.zero_grad()

        logits = model(
            train["x"],
            train["edge_index"]
        )

        loss = criterion(
            logits[train_mask],
            train_labels
        )

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(
                val["x"],
                val["edge_index"]
            )

            val_prob = torch.sigmoid(
                val_logits[val_mask]
            ).numpy()

        val_pr = average_precision_score(
            val_true,
            val_prob
        )

        if val_pr > best_pr_auc:

            best_pr_auc = float(val_pr)
            best_epoch = epoch
            patience_count = 0

            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_state, checkpoint)

        else:
            patience_count += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss {loss.item():.4f} | "
                f"Val PR-AUC {val_pr:.4f}"
            )

        if patience_count >= PATIENCE:
            print("Early stopping.")
            break

    # Reload the best model.
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(
            val["x"],
            val["edge_index"]
        )

        val_prob = torch.sigmoid(
            val_logits[val_mask]
        ).numpy()

    threshold = best_threshold(val_true, val_prob)

    val_results = metrics(
        val_true,
        val_prob,
        threshold
    )

    print("\nBest epoch:", best_epoch)
    print("Best validation PR-AUC:", best_pr_auc)
    print("Validation threshold:", threshold)
    print("Validation F1:", val_results["F1"])

    # Release training and validation graph data.
    del train, val, train_mask, val_mask
    del train_labels, val_true, val_prob, val_logits
    gc.collect()

    # Load test graph only after releasing previous graphs.
    test = load_graph(49, feature_file)

    test_mask = test["test_mask"]
    test_true = test["y"][test_mask].numpy().astype(int)

    with torch.no_grad():
        test_logits = model(
            test["x"],
            test["edge_index"]
        )

        test_prob = torch.sigmoid(
            test_logits[test_mask]
        ).numpy()

    test_results = metrics(
        test_true,
        test_prob,
        threshold
    )

    print("\nTEST RESULTS")
    for key, value in test_results.items():
        print(f"{key}: {value}")

    result = {
        "variant": variant,
        "features": dimensions,
        "best_epoch": best_epoch,
        "validation_PR_AUC": best_pr_auc,
        "threshold": threshold,
        "validation": val_results,
        "test": test_results
    }

    del test, model, test_logits, test_prob, test_true
    gc.collect()

    return result


# Run all feature variants.
all_results = []

for variant, dimensions in VARIANTS.items():

    result = run_experiment(variant, dimensions)
    all_results.append(result)

    with open(
        RESULT_DIR + "graphsage_ablation_progress.json",
        "w"
    ) as file:
        json.dump(all_results, file, indent=4)


# Final comparison.
rows = []

for result in all_results:

    test = result["test"]

    rows.append({
        "Feature Variant": result["variant"],
        "Features": result["features"],
        "Best Epoch": result["best_epoch"],
        "Validation PR-AUC": result["validation_PR_AUC"],
        "Threshold": result["threshold"],
        "Test PR-AUC": test["PR-AUC"],
        "Test ROC-AUC": test["ROC-AUC"],
        "Test Precision": test["Precision"],
        "Test Recall": test["Recall"],
        "Test F1": test["F1"]
    })

df = pd.DataFrame(rows)

df.to_csv(
    RESULT_DIR + "graphsage_ablation_comparison.csv",
    index=False
)

print("\n" + "=" * 75)
print("FINAL GRAPHSAGE FEATURE ABLATION COMPARISON")
print("=" * 75)
print(df.to_string(index=False))

print("\nSaved:")
print("results/graphsage_ablation_comparison.csv")
print("results/graphsage_ablation_progress.json")

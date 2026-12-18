
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

FILES = [
    "train_temporal_graph.pt",
    "validation_temporal_graph.pt",
    "test_temporal_graph.pt"
]

for filename in FILES:
    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    data = torch.load(
        PROCESSED / filename,
        map_location="cpu",
        weights_only=False
    )

    print(data)

    y = data["transaction"].y
    binary_y = data["transaction"].binary_y
    known = data["transaction"].known_mask

    print("\nLabel distribution:")
    print("Illicit (1):", int((y == 1).sum()))
    print("Licit (2):", int((y == 2).sum()))
    print("Unknown (3):", int((y == 3).sum()))

    print("\nSupervised samples:", int(known.sum()))
    print("Binary labels:")
    print("Illicit (1):", int((binary_y == 1).sum()))
    print("Licit (0):", int((binary_y == 0).sum()))

    print("\nWallets with observations:",
          int(data["wallet"].observed.sum()))

    print("Wallets without observations:",
          int((~data["wallet"].observed).sum()))

    for edge_type in data.edge_types:
        print(
            f"{edge_type}: "
            f"{data[edge_type].edge_index.shape[1]} edges"
        )

print("\nGraph validation completed!")

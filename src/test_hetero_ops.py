import torch
from torch_geometric.nn import HeteroConv, SAGEConv

print("Testing heterogeneous graph operators...")

relations = {
    ("transaction", "transaction_flow", "transaction"):
        SAGEConv((-1, -1), 32),

    ("wallet", "inputs_to", "transaction"):
        SAGEConv((-1, -1), 32),

    ("transaction", "outputs_to", "wallet"):
        SAGEConv((-1, -1), 32),
}

conv = HeteroConv(relations, aggr="sum")

x_dict = {
    "transaction": torch.randn(10, 182),
    "wallet": torch.randn(8, 55),
}

edge_index_dict = {
    ("transaction", "transaction_flow", "transaction"):
        torch.tensor([[0, 1, 2], [1, 2, 3]]),

    ("wallet", "inputs_to", "transaction"):
        torch.tensor([[0, 1, 2], [2, 3, 4]]),

    ("transaction", "outputs_to", "wallet"):
        torch.tensor([[1, 2, 3], [0, 1, 2]]),
}

try:
    output = conv(x_dict, edge_index_dict)

    for node_type, features in output.items():
        print(node_type, features.shape)

    print("SUCCESS: Heterogeneous message passing works!")

except Exception as e:
    print("FAILED:", repr(e))
    raise

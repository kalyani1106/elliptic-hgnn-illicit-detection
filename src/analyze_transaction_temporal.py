
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "transactions_processed.csv"

df = pd.read_csv(
    FILE,
    usecols=["txId", "Time step", "class"]
)

print("TRANSACTION TEMPORAL DISTRIBUTION")
print("=================================")

print("\nTransactions per time step:")
print(df.groupby("Time step").size().to_string())

print("\nClass distribution per time step:")
distribution = pd.crosstab(
    df["Time step"],
    df["class"]
)

print(distribution.to_string())

print("\nIllicit transaction percentage per time step:")

for timestep, group in df.groupby("Time step"):
    known = group[group["class"].isin([1, 2])]

    if len(known) == 0:
        continue

    illicit_percentage = (
        (known["class"] == 1).sum() / len(known)
    ) * 100

    print(
        f"Step {timestep:2d}: "
        f"{len(group):6d} transactions | "
        f"{illicit_percentage:.2f}% illicit among known labels"
    )

print("\nTransaction temporal analysis completed!")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "wallets_processed.csv"

print("Loading processed wallet dataset...")

df = pd.read_csv(
    FILE,
    usecols=["address", "Time step", "class"],
    dtype={"address": str}
)

print("\nBASIC INFORMATION")
print("------------------")
print("Total wallet-time records:", len(df))
print("Unique wallet addresses:", df["address"].nunique())
print("Unique time steps:", df["Time step"].nunique())

# Wallet observations across time
observations = df.groupby("address").size()

print("\nWALLET TEMPORAL DISTRIBUTION")
print("----------------------------")
print("Wallets with only one observation:",
      int((observations == 1).sum()))

print("Wallets with multiple observations:",
      int((observations > 1).sum()))

print("Maximum observations for one wallet:",
      int(observations.max()))

print("\nObservation count statistics:")
print(observations.describe())

# Distribution by time step
print("\nRECORDS PER TIME STEP")
print("---------------------")
print(df.groupby("Time step").size().to_string())

# Unique wallets per time step
print("\nUNIQUE WALLETS PER TIME STEP")
print("----------------------------")
print(
    df.groupby("Time step")["address"]
    .nunique()
    .to_string()
)

# Class distribution by time step
print("\nCLASS DISTRIBUTION BY TIME STEP")
print("--------------------------------")
print(
    pd.crosstab(
        df["Time step"],
        df["class"]
    ).to_string()
)

print("\nTemporal analysis completed!")

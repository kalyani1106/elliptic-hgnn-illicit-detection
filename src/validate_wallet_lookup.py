
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "temporal_dataset"

wallet_indices = np.load(
    DATA / "wallet_observation_indices.npy",
    mmap_mode="r"
)

observation_times = np.load(
    DATA / "wallet_observation_times.npy",
    mmap_mode="r"
)

wallet_ptr = np.load(
    DATA / "wallet_observation_ptr.npy",
    mmap_mode="r"
)

lookup = np.load(
    DATA / "wallet_latest_observation_by_step.npy",
    mmap_mode="r"
)

num_wallets = len(wallet_ptr) - 1

print("Checking lookup dimensions...")
assert lookup.shape == (49, num_wallets)
assert np.all(np.diff(lookup, axis=0) >= 0)
print("Dimensions and temporal monotonicity: PASSED")

print("\nChecking selected observations...")

rng = np.random.default_rng(42)
sample_wallets = rng.choice(
    num_wallets,
    size=1000,
    replace=False
)

checks = 0

for wallet in sample_wallets:
    start = wallet_ptr[wallet]
    end = wallet_ptr[wallet + 1]

    times = observation_times[start:end]

    for step in range(1, 50):
        selected = lookup[step - 1, wallet]

        eligible = np.flatnonzero(times <= step)

        if len(eligible) == 0:
            assert selected == -1
        else:
            expected = start + eligible[-1]
            assert selected == expected, (
                f"Incorrect lookup for wallet {wallet}, "
                f"time step {step}"
            )

        checks += 1

print("Sampled wallet-time checks:", checks)
print("Latest-observation verification: PASSED")

print("\nAll wallet lookup checks passed!")

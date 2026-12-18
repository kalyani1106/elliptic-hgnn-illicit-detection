
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "temporal_dataset"

NUM_TIME_STEPS = 49


def main():
    print("=" * 60)
    print("BUILDING WALLET TEMPORAL LOOKUP")
    print("=" * 60)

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

    num_wallets = len(wallet_ptr) - 1
    num_observations = len(wallet_indices)

    print("Wallets:", num_wallets)
    print("Observations:", num_observations)

    output_path = DATA / "wallet_latest_observation_by_step.npy"

    lookup = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.int32,
        shape=(NUM_TIME_STEPS, num_wallets)
    )

    observation_positions = np.arange(
        num_observations,
        dtype=np.int32
    )

    for step in range(1, NUM_TIME_STEPS + 1):
        print(f"\nProcessing time step {step}...")

        latest = np.full(
            num_wallets,
            -1,
            dtype=np.int32
        )

        eligible = observation_times <= step

        np.maximum.at(
            latest,
            wallet_indices[eligible],
            observation_positions[eligible]
        )

        lookup[step - 1] = latest

        available = int((latest >= 0).sum())

        print("Wallets with available observations:", available)
        print(
            "Wallets without observations:",
            num_wallets - available
        )

    lookup.flush()

    print("\nLookup saved:", output_path)
    print("Lookup shape:", lookup.shape)

    # Verify that selected observations never come from the future.
    print("\nRunning temporal validation...")

    for step in [1, 10, 20, 30, 40, 49]:
        selected = lookup[step - 1]
        valid = selected >= 0

        selected_times = observation_times[selected[valid]]

        if np.any(selected_times > step):
            raise ValueError(
                f"Future wallet observation found at step {step}"
            )

        print(
            f"Step {step}: "
            f"{int(valid.sum())} wallets available; "
            "no future observations"
        )

    print("\nWallet temporal lookup created successfully!")


if __name__ == "__main__":
    main()

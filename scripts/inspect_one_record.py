from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne

matplotlib.use("Agg")

PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")

# Hardcoded input file for the first inspection pass.
EDF_FILE = PROJECT_ROOT / "data/raw/chbmit/chb01/chb01_01.edf"
OUTPUT_FIGURE = PROJECT_ROOT / "results/figures/inspect_first_record.png"


def main() -> None:
    # Exit cleanly if the expected EDF file is not available yet.
    if not EDF_FILE.exists():
        print(f"Error: EDF file not found at {EDF_FILE}")
        print("Download CHB-MIT chb01 first, then run this script again.")
        return

    # Load the EDF recording into memory so it is easy to inspect.
    raw = mne.io.read_raw_edf(EDF_FILE, preload=True, verbose="ERROR")

    n_channels = len(raw.ch_names)
    sampling_frequency = raw.info["sfreq"]
    total_duration_seconds = raw.n_times / sampling_frequency

    print(f"Number of channels: {n_channels}")
    print(f"Channel names: {raw.ch_names}")
    print(f"Sampling frequency: {sampling_frequency} Hz")
    print(f"Total duration: {total_duration_seconds:.2f} seconds")

    # Extract the first 10 seconds from the first 3 channels.
    data, times = raw[:3, : int(10 * sampling_frequency)]

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for idx, ax in enumerate(axes):
        ax.plot(times, data[idx], linewidth=0.8)
        ax.set_ylabel(raw.ch_names[idx])
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("First 10 Seconds of the First 3 EEG Channels")
    fig.tight_layout()

    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIGURE, dpi=150)
    plt.close(fig)

    print(f"Saved figure to: {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()

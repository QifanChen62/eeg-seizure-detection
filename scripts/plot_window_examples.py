from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import mne


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
EDF_FILE = PROJECT_ROOT / "data/raw/chbmit/chb01/chb01_03.edf"
LABELS_CSV = PROJECT_ROOT / "data/metadata/chb01_03_window_labels.csv"

NONSEIZURE_FIGURE = (
    PROJECT_ROOT / "results/figures/chb01_03_nonseizure_example.png"
)
SEIZURE_FIGURE = PROJECT_ROOT / "results/figures/chb01_03_seizure_example.png"


def plot_window(raw: mne.io.BaseRaw, row: pd.Series, output_path: Path, title: str) -> None:
    """Plot the first 3 channels for a selected 4-second window."""
    start_sample = int(row["start_sec"] * raw.info["sfreq"])
    end_sample = int(row["end_sec"] * raw.info["sfreq"])

    data, times = raw[:3, start_sample:end_sample]

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for idx, ax in enumerate(axes):
        ax.plot(times, data[idx], linewidth=0.8)
        ax.set_ylabel(raw.ch_names[idx])
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not EDF_FILE.exists():
        print(f"Error: EDF file not found at {EDF_FILE}")
        return

    if not LABELS_CSV.exists():
        print(f"Error: window label CSV not found at {LABELS_CSV}")
        return

    raw = mne.io.read_raw_edf(EDF_FILE, preload=True, verbose="ERROR")
    labels_df = pd.read_csv(LABELS_CSV)

    nonseizure_row = labels_df[labels_df["label"] == 0].iloc[0]
    seizure_row = labels_df[labels_df["label"] == 1].iloc[0]

    plot_window(
        raw,
        nonseizure_row,
        NONSEIZURE_FIGURE,
        "CHB01_03 Non-Seizure Window Example",
    )
    plot_window(
        raw,
        seizure_row,
        SEIZURE_FIGURE,
        "CHB01_03 Seizure Window Example",
    )

    print(
        f"Non-seizure example: window_index={int(nonseizure_row['window_index'])}, "
        f"start_sec={int(nonseizure_row['start_sec'])}, "
        f"end_sec={int(nonseizure_row['end_sec'])}"
    )
    print(
        f"Seizure example: window_index={int(seizure_row['window_index'])}, "
        f"start_sec={int(seizure_row['start_sec'])}, "
        f"end_sec={int(seizure_row['end_sec'])}"
    )


if __name__ == "__main__":
    main()

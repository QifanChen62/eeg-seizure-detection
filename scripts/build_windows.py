from pathlib import Path

import pandas as pd
import mne


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
EDF_FILE = PROJECT_ROOT / "data/raw/chbmit/chb01/chb01_03.edf"
OUTPUT_CSV = PROJECT_ROOT / "data/metadata/chb01_03_window_labels.csv"

SEIZURE_START = 2996
SEIZURE_END = 3036
WINDOW_SIZE = 4  # seconds


def overlaps_seizure(window_start: float, window_end: float) -> int:
    """Return 1 if the window overlaps the seizure interval, else 0."""
    return int(window_start < SEIZURE_END and window_end > SEIZURE_START)


def main() -> None:
    if not EDF_FILE.exists():
        print(f"Error: EDF file not found at {EDF_FILE}")
        return

    # Load the EDF header and data so we can compute the recording duration.
    raw = mne.io.read_raw_edf(EDF_FILE, preload=True, verbose="ERROR")
    total_duration = raw.n_times / raw.info["sfreq"]

    rows = []
    window_index = 0
    start_sec = 0.0

    # Build non-overlapping 4-second windows across the full recording.
    while start_sec + WINDOW_SIZE <= total_duration:
        end_sec = start_sec + WINDOW_SIZE
        label = overlaps_seizure(start_sec, end_sec)

        rows.append(
            {
                "window_index": window_index,
                "start_sec": int(start_sec),
                "end_sec": int(end_sec),
                "label": label,
            }
        )

        window_index += 1
        start_sec += WINDOW_SIZE

    df = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    seizure_windows = int(df["label"].sum())
    non_seizure_windows = len(df) - seizure_windows

    print(f"Total number of windows: {len(df)}")
    print(f"Number of seizure windows: {seizure_windows}")
    print(f"Number of non-seizure windows: {non_seizure_windows}")
    print("First 10 windows:")

    for row in df.head(10).itertuples(index=False):
        print(
            f"  Window {row.window_index}: "
            f"{row.start_sec}-{row.end_sec} sec, label={row.label}"
        )


if __name__ == "__main__":
    main()

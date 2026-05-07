from pathlib import Path
import sys

import mne
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation_parser import parse_summary


DATA_DIR = PROJECT_ROOT / "data/raw/chbmit/chb01"
OUTPUT_CSV = PROJECT_ROOT / "data/metadata/chb01_all_window_labels.csv"
WINDOW_SIZE = 4  # seconds

TARGET_FILES = [
    "chb01_03.edf",
    "chb01_04.edf",
    "chb01_15.edf",
    "chb01_16.edf",
    "chb01_18.edf",
    "chb01_21.edf",
    "chb01_26.edf",
]


def overlaps_any_seizure(window_start: float, window_end: float, seizures: list[dict]) -> int:
    """Return 1 if the window overlaps any seizure interval, else 0."""
    for seizure in seizures:
        if window_start < seizure["end"] and window_end > seizure["start"]:
            return 1
    return 0


def build_rows_for_file(file_name: str, seizures: list[dict]) -> tuple[list[dict], int, int]:
    """Create labeled 4-second windows for one EDF file."""
    edf_path = DATA_DIR / file_name
    if not edf_path.exists():
        raise FileNotFoundError(f"EDF file not found: {edf_path}")

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    total_duration = raw.n_times / raw.info["sfreq"]

    rows = []
    seizure_count = 0
    non_seizure_count = 0
    window_index = 0
    start_sec = 0.0

    # Build fixed non-overlapping windows across the entire recording.
    while start_sec + WINDOW_SIZE <= total_duration:
        end_sec = start_sec + WINDOW_SIZE
        label = overlaps_any_seizure(start_sec, end_sec, seizures)

        rows.append(
            {
                "file_name": file_name,
                "window_index": window_index,
                "start_sec": int(start_sec),
                "end_sec": int(end_sec),
                "label": label,
            }
        )

        if label == 1:
            seizure_count += 1
        else:
            non_seizure_count += 1

        window_index += 1
        start_sec += WINDOW_SIZE

    return rows, seizure_count, non_seizure_count


def main() -> None:
    summary = parse_summary()

    all_rows = []
    per_file_counts = []

    # Process only the seizure-containing files requested for this experiment.
    for file_name in TARGET_FILES:
        if file_name not in summary:
            raise KeyError(f"Missing summary entry for {file_name}")

        seizures = summary[file_name]["seizures"]
        rows, seizure_count, non_seizure_count = build_rows_for_file(file_name, seizures)

        all_rows.extend(rows)
        per_file_counts.append(
            {
                "file_name": file_name,
                "seizure_windows": seizure_count,
                "non_seizure_windows": non_seizure_count,
            }
        )

    df = pd.DataFrame(all_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    total_windows = len(df)
    total_seizure_windows = int(df["label"].sum())
    total_non_seizure_windows = total_windows - total_seizure_windows

    print(f"Total number of windows: {total_windows}")
    print(f"Total seizure windows: {total_seizure_windows}")
    print(f"Total non-seizure windows: {total_non_seizure_windows}")
    print("Per-file counts:")

    for counts in per_file_counts:
        print(
            f"  {counts['file_name']}: "
            f"seizure_windows={counts['seizure_windows']}, "
            f"non_seizure_windows={counts['non_seizure_windows']}"
        )


if __name__ == "__main__":
    main()

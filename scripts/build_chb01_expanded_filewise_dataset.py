from pathlib import Path
import sys

import mne
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation_parser import parse_summary


DATA_DIR = PROJECT_ROOT / "data/raw/chbmit/chb01"
OUTPUT_CSV = PROJECT_ROOT / "data/metadata/chb01_expanded_window_labels.csv"
WINDOW_SIZE = 4  # seconds

SEIZURE_TRAIN_FILES = [
    "chb01_03.edf",
    "chb01_04.edf",
    "chb01_15.edf",
    "chb01_16.edf",
]

SEIZURE_TEST_FILES = [
    "chb01_18.edf",
    "chb01_21.edf",
    "chb01_26.edf",
]


def overlaps_any_seizure(window_start: float, window_end: float, seizures: list[dict]) -> int:
    """Return 1 if a window overlaps any seizure interval, else 0."""
    for seizure in seizures:
        if window_start < seizure["end"] and window_end > seizure["start"]:
            return 1
    return 0


def build_rows_for_file(file_name: str, seizures: list[dict]) -> tuple[list[dict], int, int]:
    """Create labeled 4-second windows for one EDF file."""
    edf_path = DATA_DIR / file_name
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    total_duration = raw.n_times / raw.info["sfreq"]

    rows = []
    seizure_count = 0
    non_seizure_count = 0
    window_index = 0
    start_sec = 0.0
    has_any_seizure_in_file = int(len(seizures) > 0)

    # Build fixed non-overlapping windows across the full recording.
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
                "has_any_seizure_in_file": has_any_seizure_in_file,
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

    all_edf_files = sorted(path.name for path in DATA_DIR.glob("*.edf"))
    seizure_files = sorted(
        file_name
        for file_name in all_edf_files
        if file_name in summary and summary[file_name]["num_seizures"] > 0
    )
    non_seizure_files = sorted(file_name for file_name in all_edf_files if file_name not in seizure_files)

    split_index = len(non_seizure_files) // 2
    non_seizure_train_files = non_seizure_files[:split_index]
    non_seizure_test_files = non_seizure_files[split_index:]

    train_files = SEIZURE_TRAIN_FILES + non_seizure_train_files
    test_files = SEIZURE_TEST_FILES + non_seizure_test_files

    all_rows = []

    # Process every EDF file found in the folder.
    for file_name in all_edf_files:
        seizures = summary.get(file_name, {}).get("seizures", [])
        rows, _, _ = build_rows_for_file(file_name, seizures)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    total_windows = len(df)
    total_seizure_windows = int(df["label"].sum())
    total_non_seizure_windows = total_windows - total_seizure_windows

    train_df = df[df["file_name"].isin(train_files)]
    test_df = df[df["file_name"].isin(test_files)]

    print(f"Total number of EDF files found: {len(all_edf_files)}")
    print(f"Number of seizure-containing EDF files: {len(seizure_files)}")
    print(f"Number of non-seizure-only EDF files: {len(non_seizure_files)}")
    print(f"Total windows: {total_windows}")
    print(f"Total seizure windows: {total_seizure_windows}")
    print(f"Total non-seizure windows: {total_non_seizure_windows}")
    print("Train file list:")
    for file_name in train_files:
        print(f"  {file_name}")
    print("Test file list:")
    for file_name in test_files:
        print(f"  {file_name}")
    print(f"Train seizure windows: {int(train_df['label'].sum())}")
    print(f"Train non-seizure windows: {len(train_df) - int(train_df['label'].sum())}")
    print(f"Test seizure windows: {int(test_df['label'].sum())}")
    print(f"Test non-seizure windows: {len(test_df) - int(test_df['label'].sum())}")


if __name__ == "__main__":
    main()

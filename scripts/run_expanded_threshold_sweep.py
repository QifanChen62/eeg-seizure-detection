from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
DATA_DIR = PROJECT_ROOT / "data/raw/chbmit/chb01"
METADATA_CSV = PROJECT_ROOT / "data/metadata/chb01_expanded_window_labels.csv"
OUTPUT_CSV = PROJECT_ROOT / "results/tables/expanded_threshold_sweep.csv"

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

THRESHOLDS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


def extract_features(raw: mne.io.BaseRaw, start_sec: int, end_sec: int) -> list[float]:
    """Extract simple summary features from the first 3 EEG channels."""
    sfreq = raw.info["sfreq"]
    start_sample = int(start_sec * sfreq)
    end_sample = int(end_sec * sfreq)

    data, _ = raw[:3, start_sample:end_sample]

    features = []
    for channel_data in data:
        features.extend(
            [
                float(np.mean(channel_data)),
                float(np.std(channel_data)),
                float(np.min(channel_data)),
                float(np.max(channel_data)),
            ]
        )

    return features


def load_raw_files(file_names: list[str]) -> dict[str, mne.io.BaseRaw]:
    """Load each EDF once so feature extraction can reuse it."""
    raw_files = {}
    for file_name in file_names:
        edf_path = DATA_DIR / file_name
        if not edf_path.exists():
            raise FileNotFoundError(f"EDF file not found: {edf_path}")
        raw_files[file_name] = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    return raw_files


def build_dataset(
    metadata_df: pd.DataFrame,
    file_names: list[str],
    raw_files: dict[str, mne.io.BaseRaw],
) -> tuple[np.ndarray, np.ndarray]:
    """Build features and labels for a group of files."""
    subset = metadata_df[metadata_df["file_name"].isin(file_names)].copy()

    feature_rows = []
    labels = []

    for row in subset.itertuples(index=False):
        raw = raw_files[row.file_name]
        feature_rows.append(extract_features(raw, int(row.start_sec), int(row.end_sec)))
        labels.append(int(row.label))

    return np.array(feature_rows), np.array(labels)


def main() -> None:
    if not METADATA_CSV.exists():
        print(f"Error: metadata CSV not found at {METADATA_CSV}")
        return

    metadata_df = pd.read_csv(METADATA_CSV)

    all_files = sorted(metadata_df["file_name"].unique())
    seizure_files = sorted(
        metadata_df.loc[metadata_df["has_any_seizure_in_file"] == 1, "file_name"].unique()
    )
    non_seizure_files = sorted(file_name for file_name in all_files if file_name not in seizure_files)

    split_index = len(non_seizure_files) // 2
    non_seizure_train_files = non_seizure_files[:split_index]
    non_seizure_test_files = non_seizure_files[split_index:]

    train_files = SEIZURE_TRAIN_FILES + non_seizure_train_files
    test_files = SEIZURE_TEST_FILES + non_seizure_test_files

    raw_files = load_raw_files(train_files + test_files)

    X_train, y_train = build_dataset(metadata_df, train_files, raw_files)
    X_test, y_test = build_dataset(metadata_df, test_files, raw_files)

    models = [
        (
            "StandardScaler + Balanced LogisticRegression",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ),
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ]

    results = []

    for model_name, model in models:
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

        print(model_name)
        for threshold in THRESHOLDS:
            y_pred = (y_prob >= threshold).astype(int)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            predicted_seizures = int(np.sum(y_pred == 1))

            results.append(
                {
                    "model": model_name,
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "predicted_seizure_windows": predicted_seizures,
                }
            )

            print(f"Threshold {threshold:.1f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-score: {f1:.4f}")
            print(f"  Predicted seizure windows in test set: {predicted_seizures}")
        print()

    results_df = pd.DataFrame(results)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()

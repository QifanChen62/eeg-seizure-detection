from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
DATA_DIR = PROJECT_ROOT / "data/raw/chbmit/chb01"
METADATA_CSV = PROJECT_ROOT / "data/metadata/chb01_all_window_labels.csv"
OUTPUT_CSV = PROJECT_ROOT / "results/tables/filewise_baseline_results.csv"

TRAIN_FILES = [
    "chb01_03.edf",
    "chb01_04.edf",
    "chb01_15.edf",
    "chb01_16.edf",
]

TEST_FILES = [
    "chb01_18.edf",
    "chb01_21.edf",
    "chb01_26.edf",
]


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

    # Build one feature vector for each 4-second window in the selected files.
    for row in subset.itertuples(index=False):
        raw = raw_files[row.file_name]
        feature_rows.append(extract_features(raw, int(row.start_sec), int(row.end_sec)))
        labels.append(int(row.label))

    return np.array(feature_rows), np.array(labels)


def evaluate_model(model, model_name: str, X_train, y_train, X_test, y_test) -> dict:
    """Train a model and return its evaluation metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "predicted_seizure_windows": int(np.sum(y_pred == 1)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def print_counts(prefix: str, labels: np.ndarray) -> None:
    """Print seizure and non-seizure counts for one split."""
    seizure_count = int(np.sum(labels == 1))
    non_seizure_count = int(np.sum(labels == 0))
    print(f"{prefix} seizure windows: {seizure_count}")
    print(f"{prefix} non-seizure windows: {non_seizure_count}")


def main() -> None:
    if not METADATA_CSV.exists():
        print(f"Error: metadata CSV not found at {METADATA_CSV}")
        return

    metadata_df = pd.read_csv(METADATA_CSV)
    raw_files = load_raw_files(TRAIN_FILES + TEST_FILES)

    X_train, y_train = build_dataset(metadata_df, TRAIN_FILES, raw_files)
    X_test, y_test = build_dataset(metadata_df, TEST_FILES, raw_files)

    models = [
        (
            "Baseline A: StandardScaler + Balanced LogisticRegression",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ),
        (
            "Baseline B: RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ]

    results = []

    for model_name, model in models:
        metrics = evaluate_model(model, model_name, X_train, y_train, X_test, y_test)
        results.append(
            {
                "model": metrics["model"],
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "train_seizure_windows": int(np.sum(y_train == 1)),
                "train_non_seizure_windows": int(np.sum(y_train == 0)),
                "test_seizure_windows": int(np.sum(y_test == 1)),
                "test_non_seizure_windows": int(np.sum(y_test == 0)),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "predicted_seizure_windows": metrics["predicted_seizure_windows"],
            }
        )

        print(model_name)
        print(f"Train sample count: {len(X_train)}")
        print(f"Test sample count: {len(X_test)}")
        print_counts("Train", y_train)
        print_counts("Test", y_test)
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-score: {metrics['f1']:.4f}")
        print(f"Predicted seizure windows in test set: {metrics['predicted_seizure_windows']}")
        print("Confusion matrix:")
        print(metrics["confusion_matrix"])
        print()

    results_df = pd.DataFrame(results)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()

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
METADATA_CSV = PROJECT_ROOT / "data/metadata/chb01_expanded_window_labels.csv"
OUTPUT_CSV = PROJECT_ROOT / "results/tables/expanded_filewise_baseline_results.csv"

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


def evaluate_model(model, X_train, y_train, X_test, y_test) -> tuple[dict, np.ndarray]:
    """Train a model and return overall metrics plus predictions."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "predicted_seizure_windows": int(np.sum(y_pred == 1)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    return metrics, y_pred


def per_file_confusion_counts(
    metadata_df: pd.DataFrame,
    test_files: list[str],
    y_pred: np.ndarray,
) -> list[dict]:
    """Compute TP, FP, TN, FN for each test EDF file."""
    test_df = metadata_df[metadata_df["file_name"].isin(test_files)].copy().reset_index(drop=True)
    test_df["pred"] = y_pred

    results = []
    for file_name in test_files:
        file_df = test_df[test_df["file_name"] == file_name]
        tp = int(((file_df["label"] == 1) & (file_df["pred"] == 1)).sum())
        fp = int(((file_df["label"] == 0) & (file_df["pred"] == 1)).sum())
        tn = int(((file_df["label"] == 0) & (file_df["pred"] == 0)).sum())
        fn = int(((file_df["label"] == 1) & (file_df["pred"] == 0)).sum())

        results.append(
            {
                "file_name": file_name,
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
            }
        )

    return results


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
        metrics, y_pred = evaluate_model(model, X_train, y_train, X_test, y_test)

        results.append(
            {
                "model": model_name,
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
        print(f"Train seizure windows: {int(np.sum(y_train == 1))}")
        print(f"Train non-seizure windows: {int(np.sum(y_train == 0))}")
        print(f"Test seizure windows: {int(np.sum(y_test == 1))}")
        print(f"Test non-seizure windows: {int(np.sum(y_test == 0))}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-score: {metrics['f1']:.4f}")
        print(f"Predicted seizure windows in test set: {metrics['predicted_seizure_windows']}")
        print("Confusion matrix:")
        print(metrics["confusion_matrix"])
        print("Per-file test metrics:")

        for file_metrics in per_file_confusion_counts(metadata_df, test_files, y_pred):
            print(
                f"  {file_metrics['file_name']}: "
                f"TP={file_metrics['TP']}, "
                f"FP={file_metrics['FP']}, "
                f"TN={file_metrics['TN']}, "
                f"FN={file_metrics['FN']}"
            )
        print()

    results_df = pd.DataFrame(results)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()

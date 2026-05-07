from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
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
OUTPUT_CSV = PROJECT_ROOT / "results/tables/expanded_enhanced_features_comparison.csv"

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

THRESHOLDS = [0.1, 0.2, 0.3, 0.5, 0.7]

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def bandpower(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    """Integrate power in a frequency band."""
    band_mask = (freqs >= low) & (freqs < high)
    if not np.any(band_mask):
        return 0.0
    return float(np.trapz(psd[band_mask], freqs[band_mask]))


def relative_band_powers(signal: np.ndarray, sfreq: float) -> dict[str, float]:
    """Compute relative band powers from 0.5-30 Hz using Welch PSD."""
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(len(signal), 256))
    total_power = bandpower(freqs, psd, 0.5, 30.0)

    if total_power == 0.0:
        return {band_name: 0.0 for band_name in BANDS}

    relative_powers = {}
    for band_name, (low, high) in BANDS.items():
        relative_powers[band_name] = bandpower(freqs, psd, low, high) / total_power

    return relative_powers


def extract_features(raw: mne.io.BaseRaw, start_sec: int, end_sec: int) -> list[float]:
    """Extract enhanced handcrafted features from the first 3 EEG channels."""
    sfreq = raw.info["sfreq"]
    start_sample = int(start_sec * sfreq)
    end_sample = int(end_sec * sfreq)

    data, _ = raw[:3, start_sample:end_sample]

    features = []
    for channel_data in data:
        min_value = float(np.min(channel_data))
        max_value = float(np.max(channel_data))
        relative_powers = relative_band_powers(channel_data, sfreq)

        features.extend(
            [
                float(np.mean(channel_data)),
                float(np.std(channel_data)),
                min_value,
                max_value,
                float(np.sqrt(np.mean(np.square(channel_data)))),
                float(np.sum(np.abs(np.diff(channel_data)))),
                max_value - min_value,
                relative_powers["delta"],
                relative_powers["theta"],
                relative_powers["alpha"],
                relative_powers["beta"],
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

    # Reuse the existing 4-second windows stored in the metadata CSV.
    for row in subset.itertuples(index=False):
        raw = raw_files[row.file_name]
        feature_rows.append(extract_features(raw, int(row.start_sec), int(row.end_sec)))
        labels.append(int(row.label))

    return np.array(feature_rows), np.array(labels)


def get_train_test_files(metadata_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Rebuild the same expanded file-wise split used in earlier scripts."""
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

    return train_files, test_files


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute classification metrics at a fixed probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "predicted_seizure_windows": int(np.sum(y_pred == 1)),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def main() -> None:
    if not METADATA_CSV.exists():
        print(f"Error: metadata CSV not found at {METADATA_CSV}")
        return

    metadata_df = pd.read_csv(METADATA_CSV)
    train_files, test_files = get_train_test_files(metadata_df)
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
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ]

    results = []

    for model_name, model in models:
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        ap = average_precision_score(y_test, y_prob)

        print(model_name)
        print(f"Average Precision (AP): {ap:.4f}")

        metrics_at_05 = threshold_metrics(y_test, y_prob, 0.5)
        print("Threshold 0.5")
        print(f"  Accuracy: {metrics_at_05['accuracy']:.4f}")
        print(f"  Precision: {metrics_at_05['precision']:.4f}")
        print(f"  Recall: {metrics_at_05['recall']:.4f}")
        print(f"  F1-score: {metrics_at_05['f1']:.4f}")
        print(
            f"  Predicted seizure windows in test set: "
            f"{metrics_at_05['predicted_seizure_windows']}"
        )
        print("  Confusion matrix:")
        print(metrics_at_05["confusion_matrix"])

        for threshold in THRESHOLDS:
            metrics = threshold_metrics(y_test, y_prob, threshold)
            results.append(
                {
                    "model": model_name,
                    "threshold": threshold,
                    "average_precision": ap,
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "predicted_seizure_windows": metrics["predicted_seizure_windows"],
                }
            )

            print(f"Threshold {threshold:.1f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1-score: {metrics['f1']:.4f}")
            print(
                f"  Predicted seizure windows in test set: "
                f"{metrics['predicted_seizure_windows']}"
            )
        print()

    results_df = pd.DataFrame(results)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()

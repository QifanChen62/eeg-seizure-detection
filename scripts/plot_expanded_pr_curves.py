from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
DATA_DIR = PROJECT_ROOT / "data/raw/chbmit/chb01"
METADATA_CSV = PROJECT_ROOT / "data/metadata/chb01_expanded_window_labels.csv"
OUTPUT_FIGURE = PROJECT_ROOT / "results/figures/expanded_pr_curves.png"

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
            "Balanced LogisticRegression",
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

    plt.figure(figsize=(8, 6))

    for model_name, model in models:
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)

        plt.plot(recall, precision, linewidth=2, label=f"{model_name} (AP={ap:.4f})")
        print(f"{model_name} Average Precision: {ap:.4f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Expanded File-Wise Precision-Recall Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_FIGURE, dpi=150)
    plt.close()

    print(f"Saved figure to: {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()

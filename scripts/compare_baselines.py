from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
EDF_FILE = PROJECT_ROOT / "data/raw/chbmit/chb01/chb01_03.edf"
LABELS_CSV = PROJECT_ROOT / "data/metadata/chb01_03_window_labels.csv"
OUTPUT_CSV = PROJECT_ROOT / "results/tables/baseline_comparison.csv"


def extract_features(raw: mne.io.BaseRaw, start_sec: int, end_sec: int) -> list[float]:
    """Extract simple per-channel summary features for the first 3 channels."""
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


def evaluate_model(model, model_name: str, X_train, X_test, y_train, y_test) -> tuple[dict, np.ndarray]:
    """Train a model and return metrics plus its confusion matrix."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "predicted_seizure_windows": int(np.sum(y_pred == 1)),
    }
    cm = confusion_matrix(y_test, y_pred)

    return metrics, cm


def main() -> None:
    if not EDF_FILE.exists():
        print(f"Error: EDF file not found at {EDF_FILE}")
        return

    if not LABELS_CSV.exists():
        print(f"Error: window label CSV not found at {LABELS_CSV}")
        return

    raw = mne.io.read_raw_edf(EDF_FILE, preload=True, verbose="ERROR")
    labels_df = pd.read_csv(LABELS_CSV)

    feature_rows = []
    labels = []

    # Build one feature vector for each labeled 4-second window.
    for row in labels_df.itertuples(index=False):
        feature_rows.append(extract_features(raw, int(row.start_sec), int(row.end_sec)))
        labels.append(int(row.label))

    X = np.array(feature_rows)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    baseline_a = LogisticRegression(max_iter=1000)
    baseline_b = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )

    results = []

    metrics_a, cm_a = evaluate_model(
        baseline_a, "Baseline A: LogisticRegression", X_train, X_test, y_train, y_test
    )
    results.append(metrics_a)

    metrics_b, cm_b = evaluate_model(
        baseline_b,
        "Baseline B: StandardScaler + Balanced LogisticRegression",
        X_train,
        X_test,
        y_train,
        y_test,
    )
    results.append(metrics_b)

    results_df = pd.DataFrame(results)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)

    print("Model Comparison")
    print(
        f"{'Model':50} {'Accuracy':>10} {'Precision':>10} "
        f"{'Recall':>10} {'F1':>10} {'Pred Seiz':>12}"
    )
    for row in results_df.itertuples(index=False):
        print(
            f"{row.model:50} "
            f"{row.accuracy:10.4f} "
            f"{row.precision:10.4f} "
            f"{row.recall:10.4f} "
            f"{row.f1:10.4f} "
            f"{int(row.predicted_seizure_windows):12d}"
        )

    print("\nConfusion Matrix - Baseline A")
    print(cm_a)
    print("\nConfusion Matrix - Baseline B")
    print(cm_b)


if __name__ == "__main__":
    main()

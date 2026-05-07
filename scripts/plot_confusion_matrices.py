from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
EDF_FILE = PROJECT_ROOT / "data/raw/chbmit/chb01/chb01_03.edf"
LABELS_CSV = PROJECT_ROOT / "data/metadata/chb01_03_window_labels.csv"

BASELINE_A_FIGURE = PROJECT_ROOT / "results/figures/confusion_matrix_baseline_a.png"
BASELINE_B_FIGURE = PROJECT_ROOT / "results/figures/confusion_matrix_baseline_b.png"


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


def save_confusion_matrix_figure(cm: np.ndarray, title: str, output_path: Path) -> None:
    """Save a confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(5, 4))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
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

    baseline_a.fit(X_train, y_train)
    baseline_b.fit(X_train, y_train)

    y_pred_a = baseline_a.predict(X_test)
    y_pred_b = baseline_b.predict(X_test)

    cm_a = confusion_matrix(y_test, y_pred_a)
    cm_b = confusion_matrix(y_test, y_pred_b)

    save_confusion_matrix_figure(
        cm_a,
        "Confusion Matrix - Baseline A",
        BASELINE_A_FIGURE,
    )
    save_confusion_matrix_figure(
        cm_b,
        "Confusion Matrix - Baseline B",
        BASELINE_B_FIGURE,
    )

    print(f"Saved: {BASELINE_A_FIGURE}")
    print(f"Saved: {BASELINE_B_FIGURE}")


if __name__ == "__main__":
    main()

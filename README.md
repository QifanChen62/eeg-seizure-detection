# EEG Seizure Detection on CHB-MIT

This project is a preliminary EEG seizure detection study using subject `chb01` from the CHB-MIT scalp EEG database. It builds a small, reproducible classical machine-learning pipeline for parsing seizure annotations, labeling fixed EEG windows, extracting handcrafted features, and comparing baseline classifiers under increasingly realistic file-wise evaluation.

## Motivation

Seizure detection is a clinically important but difficult time-series classification problem because seizure events are rare, EEG is noisy, and accuracy can be misleading under severe class imbalance. This project focuses on careful baseline construction and conservative evaluation rather than clinical deployment claims.

## Dataset Note

- Dataset: CHB-MIT scalp EEG database.
- Scope: subject `chb01` only.
- Raw data: EDF files and `.edf.seizures` annotation files are not included in the repository.
- Expected local raw-data location: `data/raw/chbmit/chb01/`.
- Tracked metadata and outputs: generated CSV metadata in `data/metadata/`, result tables in `results/tables/`, and figures in `results/figures/`.

## Project Structure

```text
eeg-seizure-detection/
├── data/
│   ├── raw/                 # local CHB-MIT EDF files, ignored by git
│   ├── processed/           # ignored by git
│   └── metadata/            # generated window-label CSVs
├── docs/                    # project overview, reproducibility notes, results summaries
├── notebooks/               # optional exploratory notebooks
├── results/
│   ├── figures/             # tracked plots and PR/confusion-matrix figures
│   ├── logs/                # ignored run/download logs
│   └── tables/              # tracked result CSVs
├── scripts/                 # data, visualization, and baseline scripts
├── src/                     # reusable parsing code
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Setup

Place CHB-MIT `chb01` files locally under:

```text
data/raw/chbmit/chb01/
```

The project expects `chb01-summary.txt`, the relevant `.edf` files, and available `.edf.seizures` files in that directory. Raw EDF data and seizure annotation files are intentionally ignored by git.

## How to Run Key Scripts

```bash
python src/annotation_parser.py
python scripts/build_windows.py
python scripts/build_chb01_multi_file_windows.py
python scripts/build_chb01_expanded_filewise_dataset.py
python scripts/run_expanded_filewise_baselines.py
python scripts/run_expanded_threshold_sweep.py
python scripts/plot_expanded_pr_curves.py
python scripts/run_expanded_enhanced_features_baselines.py
python scripts/run_expanded_boosting_baseline.py
```

For a full reproduction guide, see `docs/REPRODUCIBILITY.md`.

## Scripts Inventory

- `src/annotation_parser.py`: Parses `chb01-summary.txt` and reports seizure intervals by EDF file.
- `scripts/download_chb01.sh`: Downloads local CHB-MIT `chb01` files for reproducibility; downloaded raw files are ignored by git.
- `scripts/inspect_one_record.py`: Loads one EDF file and saves an initial EEG inspection plot.
- `scripts/build_windows.py`: Creates 4-second labels for the initial single-record `chb01_03.edf` experiment.
- `scripts/build_chb01_multi_file_windows.py`: Builds labels for seizure-containing files used in earlier file-wise evaluation.
- `scripts/build_chb01_expanded_filewise_dataset.py`: Builds the expanded file-wise metadata used for the final evaluation setup.
- `scripts/run_classical_baseline.py`: Runs the initial balanced logistic regression baseline on one recording.
- `scripts/run_random_forest_baseline.py`: Runs the initial random forest baseline on one recording.
- `scripts/compare_baselines.py`: Compares initial single-record logistic-regression baselines.
- `scripts/run_filewise_baselines.py`: Runs earlier file-wise baselines on seizure-containing files.
- `scripts/run_expanded_filewise_baselines.py`: Runs expanded file-wise logistic regression and random forest baselines.
- `scripts/run_expanded_threshold_sweep.py`: Sweeps decision thresholds for expanded file-wise baselines.
- `scripts/plot_confusion_matrices.py`: Saves confusion matrix figures for initial baselines.
- `scripts/plot_window_examples.py`: Saves example seizure and non-seizure EEG windows.
- `scripts/plot_expanded_pr_curves.py`: Saves expanded precision-recall curves and reports Average Precision.
- `scripts/run_expanded_enhanced_features_baselines.py`: Evaluates enhanced handcrafted features for logistic regression and random forest.
- `scripts/run_expanded_boosting_baseline.py`: Evaluates a histogram gradient boosting baseline with enhanced features.

## Key Results Summary

The strongest current result is from the expanded file-wise evaluation with a Random Forest using simple handcrafted features. It achieved Average Precision (AP) `0.5189`; the best F1 operating point in the threshold sweep was `0.5070` at threshold `0.2` with precision `0.5217` and recall `0.4932`.

Enhanced handcrafted features improved the logistic regression baseline, but they did not outperform the best Random Forest result. The boosting baseline also did not beat the best Random Forest baseline.

## Limitations

- Results are limited to CHB-MIT subject `chb01`.
- The evaluation is file-wise but not cross-subject.
- Only the first three EEG channels are used in the current feature extraction scripts.
- The models are classical baselines with handcrafted features, not clinically validated seizure detectors.
- Threshold choices are exploratory and should not be interpreted as deployment-ready calibration.

## Future Work

- Extend evaluation to additional CHB-MIT subjects with patient-wise splits.
- Use more EEG channels and compare channel-selection strategies.
- Add stronger signal features and temporal context.
- Evaluate lightweight temporal or deep-learning baselines.
- Study threshold calibration and false-alarm behavior more carefully.

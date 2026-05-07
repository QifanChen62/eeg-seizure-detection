# Reproducibility Guide

## Expected Data Layout

Raw CHB-MIT files are not tracked in git. To reproduce the pipeline, place subject `chb01` files in:

```text
data/raw/chbmit/chb01/
├── chb01-summary.txt
├── chb01_01.edf
├── chb01_03.edf
├── chb01_03.edf.seizures
├── ...
```

The final expanded evaluation expects the files referenced by `scripts/build_chb01_expanded_filewise_dataset.py`, including seizure-containing files such as `chb01_03.edf`, `chb01_04.edf`, `chb01_15.edf`, `chb01_16.edf`, `chb01_18.edf`, `chb01_21.edf`, and `chb01_26.edf`. The script also discovers additional non-seizure-only `.edf` files present in the local `chb01` folder and splits them between train and test sets.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce Metadata

Parse annotations:

```bash
python src/annotation_parser.py
```

Build the initial single-record metadata:

```bash
python scripts/build_windows.py
```

Build the earlier multi-file metadata:

```bash
python scripts/build_chb01_multi_file_windows.py
```

Build the expanded final metadata:

```bash
python scripts/build_chb01_expanded_filewise_dataset.py
```

Expected tracked metadata outputs:

- `data/metadata/chb01_03_window_labels.csv`
- `data/metadata/chb01_all_window_labels.csv`
- `data/metadata/chb01_expanded_window_labels.csv`

## Reproduce Baselines

Initial single-record baselines:

```bash
python scripts/run_classical_baseline.py
python scripts/run_random_forest_baseline.py
python scripts/compare_baselines.py
```

Earlier file-wise baselines:

```bash
python scripts/run_filewise_baselines.py
```

Expanded file-wise baselines:

```bash
python scripts/run_expanded_filewise_baselines.py
```

Tracked result tables include:

- `results/tables/baseline_comparison.csv`
- `results/tables/filewise_baseline_results.csv`
- `results/tables/expanded_filewise_baseline_results.csv`

## Reproduce Threshold Sweeps and PR Curves

Run the expanded threshold sweep:

```bash
python scripts/run_expanded_threshold_sweep.py
```

Generate expanded precision-recall curves:

```bash
python scripts/plot_expanded_pr_curves.py
```

Tracked outputs:

- `results/tables/expanded_threshold_sweep.csv`
- `results/figures/expanded_pr_curves.png`

## Reproduce Enhanced Feature and Boosting Comparisons

Enhanced handcrafted feature baselines:

```bash
python scripts/run_expanded_enhanced_features_baselines.py
```

Boosting baseline:

```bash
python scripts/run_expanded_boosting_baseline.py
```

Tracked outputs:

- `results/tables/expanded_enhanced_features_comparison.csv`
- `results/tables/expanded_boosting_threshold_sweep.csv`

## Reproduce Figures

```bash
python scripts/inspect_one_record.py
python scripts/plot_window_examples.py
python scripts/plot_confusion_matrices.py
python scripts/plot_expanded_pr_curves.py
```

Tracked figure outputs are stored in `results/figures/`.

## Final Results

The final best result reported in this repository is from `results/tables/expanded_threshold_sweep.csv` and `results/figures/expanded_pr_curves.png`: Random Forest with simple features, AP `0.5189`, and best F1 `0.5070` at threshold `0.2`.

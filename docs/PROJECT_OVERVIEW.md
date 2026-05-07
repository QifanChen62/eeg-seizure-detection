# Project Overview

## Problem

This project studies EEG seizure detection as an imbalanced binary classification problem: each fixed EEG window is labeled as seizure or non-seizure based on overlap with annotated seizure intervals. The goal is to build conservative baseline models and evaluate them more carefully than a random window split from a single recording.

## Dataset

The project uses the CHB-MIT scalp EEG database, limited to subject `chb01`. Raw EDF files are expected locally under `data/raw/chbmit/chb01/` and are not included in git. Generated window-label metadata is stored under `data/metadata/`.

## Pipeline

1. Parse seizure intervals from `chb01-summary.txt`.
2. Segment EDF recordings into non-overlapping 4-second windows.
3. Label each window by seizure-interval overlap.
4. Extract handcrafted features from the first three EEG channels.
5. Train classical baseline classifiers.
6. Evaluate with file-wise splits, threshold sweeps, precision-recall curves, and summary result tables.

## Evaluation Stages

- Initial single-record experiment on `chb01_03.edf`.
- Earlier file-wise split across seizure-containing EDF files.
- Expanded file-wise evaluation including additional non-seizure-only files.
- Threshold sweeps and precision-recall analysis for the expanded evaluation.
- Feature and model comparisons with simple features, enhanced handcrafted features, random forest, logistic regression, and boosting.

## Final Best Result

The strongest current model is Random Forest with simple handcrafted features in the expanded file-wise evaluation:

- Average Precision (AP): `0.5189`
- Best F1: `0.5070`
- Best threshold: `0.2`
- Precision at threshold `0.2`: `0.5217`
- Recall at threshold `0.2`: `0.4932`

## Limitations

- The study is limited to one subject, `chb01`.
- The evaluation is not cross-subject and should not be treated as clinical validation.
- Feature extraction currently uses only the first three EEG channels.
- Class imbalance makes accuracy a poor standalone metric.
- Threshold selection is exploratory.

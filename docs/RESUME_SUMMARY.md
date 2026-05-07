# Resume Summary

## 1-Bullet Version

- Built an EEG seizure-detection baseline pipeline on the CHB-MIT dataset using realistic file-wise evaluation, handcrafted EEG features, and precision-recall analysis; strongest baseline was Random Forest with simple features, reaching AP `0.5189` and best F1 `0.5070` at threshold `0.2`.

## 2-Bullet Version

- Developed an independent EEG seizure-detection project on CHB-MIT subject `chb01`, including EDF loading, seizure-annotation parsing, 4-second window labeling, handcrafted feature extraction, and file-wise train/test evaluation.
- Compared balanced logistic regression, random forest, and boosting baselines under severe class imbalance; strongest result was Random Forest with simple handcrafted features, achieving AP `0.5189` and best thresholded F1 `0.5070`.

## 3-Bullet Technical Version

- Designed and implemented an EEG seizure-detection workflow for CHB-MIT subject `chb01`, using MNE to load EDF recordings, parse seizure intervals, and construct 4-second labeled windows for file-wise evaluation.
- Engineered classical EEG feature sets from the first three channels, including simple time-domain summaries and enhanced handcrafted descriptors such as RMS, line length, peak-to-peak amplitude, and relative band power.
- Evaluated logistic regression, random forest, and boosting baselines with confusion matrices, threshold sweeps, precision-recall curves, and Average Precision; identified Random Forest with simple features as the strongest baseline with AP `0.5189` and F1 `0.5070` at threshold `0.2`.

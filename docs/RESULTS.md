# Results

## Main Final Result

The strongest current result is from the expanded file-wise evaluation using Random Forest with simple handcrafted features.

- Model: `RandomForestClassifier`
- Feature set: simple per-channel summary features from the first three EEG channels
- Evaluation: expanded file-wise split
- Average Precision (AP): `0.5189`
- Best F1: `0.5070`
- Best threshold: `0.2`
- Precision at threshold `0.2`: `0.5217`
- Recall at threshold `0.2`: `0.4932`

## Expanded File-Wise Evaluation

The expanded setup evaluates models on held-out EDF files rather than randomly splitting windows from the same recording. This is more realistic than the initial single-record split, although it is still limited to one subject.

In `results/tables/expanded_filewise_baseline_results.csv`, the default-threshold Random Forest is highly precise but has lower recall:

- Accuracy: `0.9964`
- Precision: `0.8000`
- Recall: `0.1644`
- F1: `0.2727`

The threshold sweep in `results/tables/expanded_threshold_sweep.csv` shows that lowering the Random Forest decision threshold improves the F1 tradeoff. The best listed F1 occurs at threshold `0.2`:

- Precision: `0.5217`
- Recall: `0.4932`
- F1: `0.5070`
- Predicted seizure windows: `69`

## Enhanced Features

Enhanced handcrafted features included additional signal descriptors such as RMS, line length, peak-to-peak amplitude, and relative EEG band powers. These features improved logistic regression compared with the simple-feature expanded logistic baseline, but did not beat the best simple-feature Random Forest result.

From `results/tables/expanded_enhanced_features_comparison.csv`:

- Enhanced-feature logistic regression AP: `0.2841`
- Enhanced-feature Random Forest AP: `0.4688`
- Best enhanced-feature Random Forest F1: `0.4969` at threshold `0.2`

## Boosting Baseline

The histogram gradient boosting baseline did not outperform the best Random Forest result.

From `results/tables/expanded_boosting_threshold_sweep.csv`:

- Boosting AP: `0.2867`
- Best listed boosting F1: `0.4034` at threshold `0.7`

## Conservative Interpretation

The final takeaway is that, in this pilot study, Random Forest with simple handcrafted features performed best among the tested baselines. The results support the value of file-wise evaluation and threshold analysis, but they do not establish cross-subject generalization or clinical readiness.

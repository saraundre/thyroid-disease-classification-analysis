# 4. Evaluating on imbalanced data

## Why accuracy misleads here

Of the 840 test records in the 2023 split, 746 are negative. A model that ignores its input and always answers "negative" scores 88.8% accuracy. Any accuracy figure on this data starts from that floor, and a model can sit well above it while still missing most of the rare class.

This happened in practice. On the hold-out split, network 1 reaches 95.4% accuracy and network 3 reaches 90.8%, yet they find 3 and 0 of the 26 hyperthyroid test patients. Their accuracy comes almost entirely from the two larger classes.

## The metrics used

| Metric | What it rewards | Majority baseline |
|---|---|---|
| Accuracy | Getting most records right, dominated by the largest class | 0.888 |
| Balanced accuracy | The average recall across the three classes, each class counting equally | 0.333 |
| Macro F1 | The average F1 across the three classes, balancing precision and recall for each | 0.314 |
| Hyperthyroid recall | The share of the 77 rarest patients that the model finds | 0.000 |

Macro F1 is the headline metric. Balanced accuracy and hyperthyroid recall show where a model's errors fall.

A note on averaging. scikit-learn's classification report prints both a *macro* average (each class equal) and a *weighted* average (each class weighted by its size). On this data the weighted average sits close to accuracy, because the negative class dominates both. The two must not be mixed in one table.

## Three protocols

**Hold-out (the 2023 design).** One 70/30 split with `random_state=109`, so the 840 test rows are exactly those of 2023. Classical models train on SMOTE-balanced data. The networks are trained twice: once on the original imbalanced data, as in 2023, and once on the balanced data. The balanced run is new in this version; in 2023 the oversamplers were only used for the classical models. It lets every model be compared on equal terms.

**Repeated stratified 5-fold cross-validation (the comparison this repository argues for).** The data is split into five stratified folds, each model is trained five times and tested on each fold once, and the whole procedure is repeated three times with different shuffles: 15 test scores per model. Preprocessing and SMOTE are refitted inside every training fold. A single split of 840 rows holds only 26 hyperthyroid patients, so one patient moves that class's recall by almost 4 points. Fifteen folds give a mean and a spread instead of one number that may be lucky.

**Final independent test.** UCI ships 972 further patients in separate `.test` files. They play no part in training, tuning or model comparison. At the end, every model is trained once on all 2,800 patients with the settings used throughout and scored once on the 972. Because nothing was chosen by looking at them, this is the cleanest estimate of how each model does on new patients. With only 25 hyperthyroid patients in the set, though, one patient moves that class's recall by 4 points, so the results come with 95% bootstrap intervals, and close models are compared on the same resampled patients.

The cross-validation covers the ten classical models and the baseline. Running the four networks fifteen times each on a laptop CPU takes hours, so it is optional (`--cv-neural`).

## Reading the results

The full tables are in the [technical report](REPORT.md) and in `results/`. Three patterns hold across cross-validation and the hold-out split, and the final test on the 972 held-back patients broadly confirms them:

1. **Tree models lead.** The random forest has the best macro F1, followed by the single decision tree. Both handle mixed continuous and binary features without scaling, and both can set sharp thresholds on a hormone level.
2. **The rare class separates the models.** In cross-validation, the eight models that clear the baseline span only 0.90 to 0.98 in accuracy, but 0.53 (SVM, k-NN) to 0.92 (hybrid naive Bayes) in hyperthyroid recall.
3. **Different metrics rank differently.** The hybrid naive Bayes model finds the most hyperthyroid patients in both protocols, and is level with logistic regression and LDA on balanced accuracy, but these models also label more negative patients as ill, so their precision, and with it macro F1 and accuracy, falls. Which model is "best" depends on whether a missed diagnosis or a false alarm costs more, and that is a clinical decision more than a statistical one.

The final test adds one change: on the held-back patients the LSTM trained on balanced data draws level with the random forest, and the hybrid naive Bayes, logistic regression and LDA find the same number of hyperthyroid patients to within one. With 25 hyperthyroid patients in that set, it confirms the broad picture but cannot rank close models.

# Technical Report: Thyroid Disease Classification

## 1. Summary

Fourteen models were compared for classifying 2,800 patient records as hypothyroid, hyperthyroid or negative: ten classical classifiers, among them a hybrid naive Bayes model designed for this study, and four neural networks. Every model is scored with metrics that count each class equally, because the rarest class is 2.75% of the data and a model that always answers "negative" is 89% accurate.

Across 15 cross-validation folds, a random forest is the strongest model, with a macro F1 of 0.899 ± 0.020 and an accuracy of 98.1% ± 0.4%. The hybrid naive Bayes model has the highest balanced accuracy (0.911) and hyperthyroid recall (0.922) of all models. No neural network beats the random forest on a shared hold-out split.

## 2. Background

The thyroid gland sets the body's metabolic rate through two hormones, thyroxine (T4) and triiodothyronine (T3), under the control of thyroid-stimulating hormone (TSH) from the pituitary. In hypothyroidism the gland makes too little hormone; in hyperthyroidism it makes too much. Both are diagnosed mainly from blood tests read together with the patient's history, since the symptoms are vague and the same result can mean different things in a patient on thyroid medication, a pregnant patient or one who is ill for other reasons. Each record here holds exactly that combination: five hormone tests and fifteen history fields.

The records come from the Garvan Institute in Sydney and were placed in the UCI repository by Ross Quinlan in 1987, formatted for his decision-tree program. The project began in 2023 as a notebook that compared models on one train/test split by accuracy; this version re-implements that study and extends its evaluation. Chapter 1 of the [guide](01-background.md) covers the medicine, the tests and the history in more detail.

## 3. Data

| | |
|---|---|
| Source | UCI Machine Learning Repository, Thyroid Disease (Quinlan, 1986; records from the Garvan Institute, Sydney), CC BY 4.0, [doi:10.24432/C5D010](https://doi.org/10.24432/C5D010) |
| Files | `allhypo.data`, `allhyper.data`: the same 2,800 patients in the same order, with different diagnosis columns |
| Classes | negative 2,503 (89.4%), hypothyroid 220 (7.9%), hyperthyroid 77 (2.75%) |
| Features | 20: age, TSH, T3, T4U and FTI (transformed), sex, and 14 history flags |

Chapter 2 of the [guide](02-data.md) gives the preparation steps. The two files are checked against their published SHA-256 on every load, and the record numbers are checked to match row by row before the files are joined.

## 4. Method

**Preprocessing.** Missing values are imputed with training medians (measurements) and training modes (flags). Skewed measurements are compressed with square-root or log transforms. TT4 is dropped because FTI is TT4 divided by T4U. One implausible age (455) is treated as missing. Every statistic is fitted on training rows only.

**Balancing.** SMOTE oversamples the training rows of each fold until the classes are equal. Test rows are never resampled.

**Models.** Hyperparameters are those selected by the 2023 grid searches ([guide, chapter 3](03-models.md)). The networks were rebuilt in PyTorch from the 2023 Keras designs.

**Protocols.**

| Protocol | Splits | Training data | Models |
|---|---|---|---|
| Cross-validation (primary) | Repeated stratified 5-fold, 3 repeats, 15 test folds | SMOTE-balanced, every model | 10 classical + baseline |
| Hold-out, 2023 design | One 70/30 split, `random_state=109`, 840 test rows | Classical models: SMOTE. Networks: original, unbalanced | all 14 + baseline |
| Hold-out, added in this version | The same split | Networks: SMOTE, so they can be compared with the classical models on equal terms | 4 networks |

**Metrics.** Macro F1 (primary), balanced accuracy, hyperthyroid recall, accuracy.

## 5. Results

### 5.1 Cross-validation

| Model | Macro F1 | Balanced accuracy | Hyperthyroid recall | Accuracy |
|---|---|---|---|---|
| Random forest | 0.899 ± 0.020 | 0.897 ± 0.028 | 0.726 ± 0.082 | 0.981 ± 0.004 |
| Decision tree | 0.865 ± 0.030 | 0.895 ± 0.031 | 0.732 ± 0.085 | 0.972 ± 0.007 |
| MLP | 0.831 ± 0.037 | 0.865 ± 0.043 | 0.712 ± 0.139 | 0.958 ± 0.011 |
| SVM (RBF) | 0.796 ± 0.040 | 0.787 ± 0.045 | 0.528 ± 0.106 | 0.955 ± 0.011 |
| Logistic regression | 0.760 ± 0.023 | 0.908 ± 0.026 | 0.840 ± 0.080 | 0.922 ± 0.013 |
| k-nearest neighbours | 0.745 ± 0.041 | 0.743 ± 0.054 | 0.526 ± 0.134 | 0.935 ± 0.012 |
| LDA | 0.738 ± 0.022 | 0.904 ± 0.035 | 0.830 ± 0.110 | 0.910 ± 0.009 |
| Hybrid naive Bayes | 0.731 ± 0.015 | 0.911 ± 0.029 | 0.922 ± 0.071 | 0.902 ± 0.008 |
| Majority class (baseline) | 0.315 ± 0.000 | 0.333 ± 0.000 | 0.000 ± 0.000 | 0.894 ± 0.001 |
| Bernoulli naive Bayes | 0.309 ± 0.022 | 0.490 ± 0.047 | 0.398 ± 0.099 | 0.431 ± 0.023 |
| Gaussian naive Bayes | 0.236 ± 0.042 | 0.638 ± 0.030 | 0.878 ± 0.055 | 0.210 ± 0.032 |

Per-fold scores are in `results/cv_folds.csv`.

### 5.2 Hold-out split (840 test patients, 26 hyperthyroid)

| Model | Trained on | Macro F1 | Balanced accuracy | Hyperthyroid recall | Accuracy |
|---|---|---|---|---|---|
| Random forest | SMOTE | 0.933 | 0.953 | 0.885 | 0.985 |
| Decision tree | SMOTE | 0.899 | 0.945 | 0.885 | 0.975 |
| NN 2: LSTM | SMOTE | 0.876 | 0.934 | 0.846 | 0.967 |
| NN 4: MLP + CNN | original | 0.867 | 0.898 | 0.808 | 0.963 |
| MLP | SMOTE | 0.855 | 0.901 | 0.808 | 0.960 |
| NN 2: LSTM | original | 0.853 | 0.848 | 0.577 | 0.969 |
| NN 4: MLP + CNN | SMOTE | 0.843 | 0.881 | 0.808 | 0.955 |
| SVM (RBF) | SMOTE | 0.840 | 0.866 | 0.731 | 0.956 |
| NN 1: dense | SMOTE | 0.798 | 0.910 | 0.808 | 0.937 |
| k-nearest neighbours | SMOTE | 0.752 | 0.760 | 0.615 | 0.926 |
| Logistic regression | SMOTE | 0.751 | 0.935 | 0.923 | 0.905 |
| LDA | SMOTE | 0.745 | 0.922 | 0.885 | 0.904 |
| Hybrid naive Bayes | SMOTE | 0.722 | 0.930 | 0.962 | 0.882 |
| NN 1: dense | original | 0.687 | 0.653 | 0.115 | 0.954 |
| NN 3: dense then CNN | SMOTE | 0.554 | 0.635 | 0.038 | 0.900 |
| NN 3: dense then CNN | original | 0.530 | 0.582 | 0.000 | 0.908 |
| Majority class (baseline) | original | 0.314 | 0.333 | 0.000 | 0.888 |
| Bernoulli naive Bayes | SMOTE | 0.308 | 0.483 | 0.346 | 0.421 |
| Gaussian naive Bayes | SMOTE | 0.235 | 0.639 | 0.923 | 0.163 |

### 5.3 Comparison with 2023

The 2023 analysis (the notebook in `notebooks/`) used the same split and reported accuracy. The best model then was a tuned random forest trained on K-means SMOTE data, at 98.33%; the networks reached 97.02%, 96.43%, 90.24% and 96.79%. On the same split the current code gives 98.45% for the random forest and 95.36%, 96.90%, 90.83% and 96.31% for the networks trained the same way. The conclusion that a tuned random forest beats every network holds.

The 2023 oversampling was done correctly: SMOTE and K-means SMOTE were applied after the split and to the training rows only, and the networks were never resampled, so no synthetic copy of a test patient reached training. Scaling was used only by the hybrid naive Bayes, inside its scikit-learn pipeline, so it was refitted with the model and did not leak either. Separately, the imputation statistics were computed on all rows before the split (section 7), and the network epoch counts were chosen on test accuracy (section 8).

One difference affects how the 2023 ranking should be read. In 2023 the SVM, logistic regression, k-NN and MLP, which all depend on the scale of their inputs, were trained on unstandardised features, so that comparison was partly between scaled and unscaled models. The current code standardises all four on the training rows, and the random forest still leads (section 5.1). The four networks take the transformed features without standardisation, in 2023 and here.

## 6. Findings

1. **The random forest is the best general model.** It leads on macro F1 and accuracy in both protocols.
2. **The hybrid naive Bayes model is the best detector of the rare class.** Gaussian and Bernoulli naive Bayes each fail on this data (macro F1 0.24 and 0.31), because each assumes one kind of feature and the records hold two. Applying each variant to the features it suits and blending the probabilities lifts macro F1 to 0.73. It also gives the highest hyperthyroid recall in both protocols, and in cross-validation the highest balanced accuracy and the most stable macro F1 (± 0.015). It produces more false positives than the random forest, which suits a screening setting.
3. **Accuracy is not a usable headline on this data.** Network 1, trained as in 2023, scored 95.4% accuracy while finding 3 of 26 hyperthyroid patients. Network 3 scored 90.8% and found none.
4. **Balancing helps the networks that were failing on the rare class.** Trained on SMOTE data, network 1's hyperthyroid recall rose from 0.12 to 0.81, and network 2's from 0.58 to 0.85. Network 3 did not recover. Its design reduces the 20 features to one maximum per unit before the convolution, which may leave the convolution little to work with.
5. **Sequence layers bring no advantage on a table.** The LSTM and CNN designs treat the feature order as meaningful, but the order of the columns is arbitrary. The best network is still 0.06 macro F1 behind the random forest on the same split.

## 7. Changes from 2023

| 2023 | Now |
|---|---|
| Accuracy as the headline | Macro F1 headline, balanced accuracy and rare-class recall beside it, a majority-class baseline in every table |
| One 70/30 split | Repeated stratified 5-fold cross-validation, with the 2023 split kept for comparison |
| Imputation statistics computed on all rows before splitting | Fitted on training rows only, inside every fold |
| Classical models trained on balanced data, networks on imbalanced data | Both reported for the networks; every model on balanced data in cross-validation |
| Only the hybrid naive Bayes scaled its inputs | SVM, logistic regression, k-NN and MLP also get a `StandardScaler`, fitted on training rows |
| SMOTE unseeded | All randomness seeded; results reproduce from run to run |
| Colab notebook reading from a personal Google Drive | A Python package and command-line script, with the data shipped and checked by SHA-256 |
| Keras | PyTorch |

## 8. Limitations

- **The networks were not cross-validated.** Fifteen runs of each on a laptop CPU take hours; their results come from the single hold-out split. `--cv-neural` runs them.
- **Network settings were chosen on test accuracy in 2023.** Each network uses the epoch count that scored best on the 2023 test split, which flatters their hold-out results slightly.
- **The tuned hyperparameters come from 2023 grid searches on SMOTE data from one split.** They are reused rather than re-tuned inside each fold.
- **The records date from the 1980s, from one institute.** How well these models transfer to current assays or other populations is untested here.
- **47 of the 2,800 records have the same feature values as another record.** A duplicate pair can land on both sides of a split, which slightly favours models that memorise, such as 1-nearest-neighbour.

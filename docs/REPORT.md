# Technical Report: Thyroid Disease Classification

## 1. Summary

Fourteen models were compared for classifying 2,800 patient records as hypothyroid, hyperthyroid or negative: ten classical classifiers, among them a hybrid naive Bayes model designed for this study, and four neural networks. Every model is scored with metrics that count each class equally, because the rarest class is 2.75% of the data and a model that always answers "negative" is 89% accurate.

Across 15 cross-validation folds, a random forest is the strongest model, with a macro F1 of 0.899 ± 0.020 and an accuracy of 98.1% ± 0.4%. It beats the next-best model, a decision tree, in 13 of the 15 folds. The hybrid naive Bayes model finds the most hyperthyroid patients: 92% on average, more than logistic regression in 12 folds and more than the random forest in 14. Its balanced accuracy (0.911) is level with logistic regression and LDA. The price is more false alarms: on the hold-out split it flags 95 of 746 negative patients, where the random forest flags 9. No neural network beats the random forest on the shared hold-out split.

A final test on 972 patients that played no part in any choice confirms the random forest (macro F1 0.885, accuracy 98.1%). On those patients one network, the LSTM trained on balanced data, is level with it (0.884). The hybrid naive Bayes, logistic regression and LDA find 21 or 22 of the 25 hyperthyroid patients there, level with each other.

The random forest depends most on TSH and on FTI, the estimate of free thyroxine, followed by whether the patient takes thyroxine.

## 2. Background

The thyroid gland sets the body's metabolic rate through two hormones, thyroxine (T4) and triiodothyronine (T3), under the control of thyroid-stimulating hormone (TSH) from the pituitary. In hypothyroidism the gland makes too little hormone; in hyperthyroidism it makes too much. Both are diagnosed mainly from blood tests read together with the patient's history, since the symptoms are vague and the same result can mean different things in a patient on thyroid medication, a pregnant patient or one who is ill for other reasons. Each record here holds exactly that combination: five hormone tests and fifteen history fields.

The records come from the Garvan Institute in Sydney and were placed in the UCI repository by Ross Quinlan in 1987, formatted for his decision-tree program [1, 2]. The project began in 2023 as a notebook that compared models on one train/test split by accuracy; this version re-implements that study and extends its evaluation. Chapter 1 of the [guide](01-background.md) covers the medicine, the tests and the history in more detail.

## 3. Data

| | |
|---|---|
| Source | UCI Machine Learning Repository, Thyroid Disease (Quinlan, 1986; records from the Garvan Institute, Sydney), CC BY 4.0, [doi:10.24432/C5D010](https://doi.org/10.24432/C5D010) [3] |
| Files | `allhypo.data`, `allhyper.data`: the same 2,800 patients in the same order, with different diagnosis columns |
| Classes | negative 2,503 (89.4%), hypothyroid 220 (7.9%), hyperthyroid 77 (2.75%) |
| Features | 20: age, TSH, T3, T4U and FTI (transformed), sex, and 14 history flags |

Chapter 2 of the [guide](02-data.md) gives the preparation steps. The two files are checked against their published SHA-256 on every load, and the record numbers are checked to match row by row before the files are joined.

## 4. Method

**Preprocessing.** Missing values are imputed with training medians (measurements) and training modes (flags). Skewed measurements are compressed with square-root or log transforms. TT4 is dropped because FTI is TT4 divided by T4U. One implausible age (455) is treated as missing. Every statistic is fitted on training rows only.

**Balancing.** SMOTE [4] oversamples the training rows of each fold until the classes are equal. Test rows are never resampled.

**Classical models.** Hyperparameters are those selected by the 2023 grid searches ([guide, chapter 3](03-models.md)). The SVM, logistic regression, k-nearest neighbours and MLP are standardised by a `StandardScaler` fitted on the training rows; trees, LDA and the naive Bayes models are not, as they do not depend on the scale of their inputs. (The hybrid naive Bayes standardises its own continuous half, below.)

**The hybrid naive Bayes.** Naive Bayes assumes each feature follows one kind of distribution within each class. Gaussian naive Bayes assumes a bell curve, which fits a hormone level but not a yes/no flag; Bernoulli naive Bayes assumes a yes/no coin, which fits a flag but discards the size of a measurement. The hybrid gives each kind of feature the model that fits it:

- the five continuous features (age, TSH, T3, T4U, FTI) are standardised and modelled by Gaussian naive Bayes;
- the fifteen flags are rounded to 0 or 1 (SMOTE leaves them fractional) and modelled by Bernoulli naive Bayes;
- the two sets of class probabilities are blended: p = (1 − α) · p_Gaussian + α · p_Bernoulli.

The blend weight α = 0.464 and the Gaussian smoothing (`var_smoothing` = 0.0658) were chosen in 2023 by a 5-fold grid search over 1,000 combinations (10 values of α from 0.001 to 1, 100 of `var_smoothing` from 10⁻⁹ to 1), scored on accuracy, on the SMOTE-balanced training rows of the 2023 split. Section 5.5 shows how the result depends on α.

**Neural networks.** The four 2023 Keras designs were rebuilt in PyTorch with the same layers, widths, dropout, optimiser (Adam, learning rate 0.001), batch size (32) and epoch counts. Three details differ: PyTorch's LSTM uses tanh inside the cell where the Keras layer was set to ReLU; the 20% of training rows held back for monitoring are drawn at random, where Keras took the last 20%; and each network is trained with one seed (0).

**Protocols.**

| Protocol | Splits | Training data | Models |
|---|---|---|---|
| Cross-validation (primary) | Repeated stratified 5-fold, 3 repeats, 15 test folds | SMOTE-balanced, every model | 10 classical + baseline |
| Hold-out, 2023 design | One 70/30 split, `random_state=109`, 840 test rows | Classical models: SMOTE. Networks: original, unbalanced | all 14 + baseline |
| Hold-out, added in this version | The same split | Networks: SMOTE, so they can be compared with the classical models on equal terms | 4 networks |
| Final independent test | Train on all 2,800, test once on the 972 patients of the UCI `.test` files | As the hold-out | all 14 + baseline |

**Metrics.** Macro F1 (primary), balanced accuracy, hyperthyroid recall, accuracy. Where two models are close, they are compared fold by fold: the same 15 folds are used for every model, so the difference in each fold is a paired comparison.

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

### 5.3 Per-class results on the hold-out split

Recall is given as patients found out of patients in the class; precision is the share of the model's positive calls that are right.

| Model | Hyperthyroid recall | Hyperthyroid precision | Hypothyroid recall | Hypothyroid precision | Negatives correctly cleared |
|---|---|---|---|---|---|
| Random forest | 23 / 26 | 0.79 | 67 / 68 | 0.96 | 737 / 746 |
| Decision tree | 23 / 26 | 0.66 | 66 / 68 | 0.94 | 730 / 746 |
| Logistic regression | 24 / 26 | 0.32 | 67 / 68 | 0.73 | 669 / 746 |
| LDA | 23 / 26 | 0.33 | 67 / 68 | 0.69 | 669 / 746 |
| Hybrid naive Bayes | 25 / 26 | 0.26 | 65 / 68 | 0.72 | 651 / 746 |

Confusion counts for the two models that matter most (rows: true class, columns: predicted class):

| Random forest | → hyperthyroid | → hypothyroid | → negative |
|---|---|---|---|
| hyperthyroid (26) | **23** | 0 | 3 |
| hypothyroid (68) | 0 | **67** | 1 |
| negative (746) | 6 | 3 | **737** |

| Hybrid naive Bayes | → hyperthyroid | → hypothyroid | → negative |
|---|---|---|---|
| hyperthyroid (26) | **25** | 0 | 1 |
| hypothyroid (68) | 0 | **65** | 3 |
| negative (746) | 70 | 25 | **651** |

The two models make opposite trade-offs. The random forest misses 3 hyperthyroid patients and raises 9 false alarms. The hybrid naive Bayes misses 1 and raises 95, so roughly one in four of its hyperthyroid calls is right. Neither model confuses the two diseases with each other. All classical models are in `results/analysis/holdout_per_class.csv` and `holdout_confusion.csv`.

### 5.4 Paired comparisons across folds

| Comparison | Metric | Mean difference | Folds won / tied / lost |
|---|---|---|---|
| Random forest vs decision tree | Macro F1 | +0.035 | 13 / 1 / 1 |
| Random forest vs MLP | Macro F1 | +0.068 | 14 / 0 / 1 |
| Hybrid NB vs logistic regression | Hyperthyroid recall | +0.083 | 12 / 2 / 1 |
| Hybrid NB vs LDA | Hyperthyroid recall | +0.093 | 10 / 3 / 2 |
| Hybrid NB vs random forest | Hyperthyroid recall | +0.196 | 14 / 1 / 0 |
| Hybrid NB vs logistic regression | Balanced accuracy | +0.004 | 8 / 0 / 7 |
| Hybrid NB vs LDA | Balanced accuracy | +0.008 | 7 / 0 / 8 |

The random forest's lead on macro F1 and the hybrid's lead on hyperthyroid recall are consistent across folds. The hybrid's lead in balanced accuracy is not: it wins about half the folds against logistic regression and LDA, so the three are level on that metric.

### 5.5 Inside the hybrid naive Bayes

Cross-validated on the same 15 folds, varying one part of the design at a time:

| Variant | Macro F1 | Balanced accuracy | Hyperthyroid recall | Accuracy |
|---|---|---|---|---|
| Gaussian NB on all 20 features (table 5.1) | 0.236 | 0.638 | 0.878 | 0.210 |
| Gaussian half alone: 5 continuous features, default smoothing | 0.683 | 0.897 | 0.878 | 0.867 |
| Gaussian half alone, tuned smoothing (α = 0) | 0.711 | 0.904 | 0.913 | 0.888 |
| **Hybrid, α = 0.464 (as used)** | **0.731** | **0.911** | **0.922** | **0.902** |
| α = 0.6 | 0.696 | 0.883 | 0.904 | 0.882 |
| α = 0.8 | 0.619 | 0.814 | 0.800 | 0.840 |
| Bernoulli half alone (α = 1) | 0.323 | 0.490 | 0.389 | 0.459 |

Three things follow. First, the largest gain comes from the design decision itself: modelling the measurements with a Gaussian and keeping the flags out of it lifts macro F1 from 0.24 to 0.68. Second, the tuned smoothing adds 0.03. Third, blending in the Bernoulli half adds another 0.02 of macro F1 and 0.014 of accuracy, and beats the Gaussian half alone in 13 of 15 folds on both; its recall and balanced accuracy barely change, so the flags mainly remove false alarms. The useful range of α is about 0.3 to 0.5. Above 0.6 the flags dominate and every metric falls. The full sweep is in `results/analysis/hybrid_alpha.csv`.

### 5.6 Which features the random forest uses

Permutation importance on the hold-out test rows: the drop in macro F1 when one feature's values are shuffled (20 shuffles each).

| Feature | Drop in macro F1 |
|---|---|
| TSH | 0.390 ± 0.030 |
| FTI | 0.202 ± 0.019 |
| on thyroxine | 0.093 ± 0.016 |
| T3 | 0.056 ± 0.021 |
| sex | 0.022 ± 0.012 |
| tumor | 0.018 ± 0.005 |
| T4U | 0.014 ± 0.011 |
| age | 0.009 ± 0.007 |

The other twelve flags each change macro F1 by less than 0.005. The model leans on the same tests a clinician reads first: TSH, which the pituitary raises when the thyroid underperforms and lowers when it overperforms, and FTI, the estimate of free thyroxine. "On thyroxine" ranks third, which fits the background: a patient taking thyroxine can have abnormal results without untreated disease. Correlated features share importance (T4U is part of FTI), so a low score means a feature adds little given the others, not that it carries no information.

### 5.7 Final independent test: 972 new patients

UCI ships 972 further patients in separate `.test` files, none of whom appear in the 2,800. Nothing in this study was trained, tuned or chosen on them. Every model was trained once on all 2,800 patients, with the settings used throughout, and scored once on the 972 (876 negative, 71 hypothyroid, 25 hyperthyroid). The ranges are 95% bootstrap intervals over the test patients.

| Model | Trained on | Macro F1 (95% interval) | Balanced accuracy | Hyperthyroid found | Negatives correctly cleared | Accuracy |
|---|---|---|---|---|---|---|
| Random forest | SMOTE | **0.885** (0.83 to 0.93) | 0.885 | 17 / 25 | 866 / 876 | 0.981 |
| NN 2: LSTM | SMOTE | **0.884** (0.83 to 0.93) | **0.939** | 21 / 25 | 856 / 876 | 0.975 |
| NN 4: MLP + CNN | SMOTE | 0.845 (0.78 to 0.90) | 0.838 | 15 / 25 | 861 / 876 | 0.969 |
| NN 4: MLP + CNN | original | 0.837 (0.77 to 0.89) | 0.833 | 14 / 25 | 860 / 876 | 0.969 |
| MLP | SMOTE | 0.836 (0.77 to 0.89) | 0.845 | 15 / 25 | 857 / 876 | 0.967 |
| Decision tree | SMOTE | 0.835 (0.77 to 0.89) | 0.846 | 15 / 25 | 859 / 876 | 0.969 |
| NN 2: LSTM | original | 0.832 (0.77 to 0.88) | 0.869 | 16 / 25 | 848 / 876 | 0.962 |
| k-nearest neighbours | SMOTE | 0.793 (0.73 to 0.85) | 0.812 | 16 / 25 | 845 / 876 | 0.947 |
| NN 1: dense | SMOTE | 0.792 (0.73 to 0.84) | 0.861 | 16 / 25 | 838 / 876 | 0.951 |
| Logistic regression | SMOTE | 0.767 (0.71 to 0.81) | 0.935 | **22 / 25** | 809 / 876 | 0.928 |
| LDA | SMOTE | 0.761 (0.71 to 0.81) | 0.933 | **22 / 25** | 806 / 876 | 0.925 |
| SVM (RBF) | SMOTE | 0.756 (0.68 to 0.82) | 0.728 | 7 / 25 | 865 / 876 | 0.964 |
| Hybrid naive Bayes | SMOTE | 0.728 (0.68 to 0.77) | 0.898 | 21 / 25 | 798 / 876 | 0.912 |
| NN 1: dense | original | 0.721 (0.64 to 0.79) | 0.687 | 5 / 25 | 865 / 876 | 0.959 |
| NN 3: dense then CNN | SMOTE | 0.534 (0.50 to 0.56) | 0.614 | 0 / 25 | 823 / 876 | 0.913 |
| NN 3: dense then CNN | original | 0.467 (0.44 to 0.49) | 0.571 | 0 / 25 | 773 / 876 | 0.856 |
| Bernoulli naive Bayes | SMOTE | 0.345 (0.30 to 0.39) | 0.575 | 14 / 25 | 378 / 876 | 0.457 |
| Majority class (baseline) | original | 0.316 | 0.333 | 0 / 25 | 876 / 876 | 0.901 |
| Gaussian naive Bayes | SMOTE | 0.234 (0.21 to 0.26) | 0.667 | 22 / 25 | 130 / 876 | 0.227 |

Paired comparisons, with both models scored on the same 2,000 resamples of the test patients:

| Comparison | Metric | Difference | 95% interval |
|---|---|---|---|
| Random forest vs NN 2: LSTM (SMOTE) | Macro F1 | +0.001 | −0.05 to +0.06 |
| Random forest vs NN 2: LSTM (SMOTE) | Hyperthyroid recall | −0.16 | −0.36 to +0.05 |
| Random forest vs decision tree | Macro F1 | +0.050 | −0.01 to +0.11 |
| Random forest vs MLP | Macro F1 | +0.050 | −0.003 to +0.11 |
| Random forest vs k-nearest neighbours | Macro F1 | +0.092 | +0.04 to +0.14 |
| Hybrid NB vs logistic regression | Hyperthyroid recall | −0.04 | −0.19 to +0.10 |
| Hybrid NB vs random forest | Hyperthyroid recall | +0.16 | −0.06 to +0.37 |

What holds on patients no setting was chosen on:

- **The random forest generalises.** Its macro F1 on new patients (0.885) is close to its cross-validated 0.899, and its accuracy (98.1%) is unchanged.
- **The LSTM trained on balanced data is level with the random forest.** On the 2023 hold-out split it was 0.06 macro F1 behind; here the two are 0.001 apart, and the LSTM finds four more hyperthyroid patients while raising ten more false alarms. The LSTM trained as in 2023, on unbalanced data, stays behind (0.832). So the 2023 conclusion that a tuned random forest beats every network holds for the networks as they were trained in 2023, but not for the balanced LSTM added in this version. That LSTM was trained with one seed, so this is one run, not an average.
- **The rare-class detectors stay together.** Logistic regression and LDA find 22 of 25 hyperthyroid patients, the hybrid naive Bayes and the balanced LSTM 21, the random forest 17. The hybrid's cross-validated lead over logistic regression and LDA does not show here; on this set the three are level, one patient apart. The hybrid raises 78 false alarms among 876 negatives, against 10 for the random forest.
- **Network 3 again finds no hyperthyroid patient,** with or without balancing.

With 25 hyperthyroid patients, one patient moves that class's recall by 4 points, and most of the intervals above overlap. This test confirms the broad picture from cross-validation; it is too small to rank models that are close.

### 5.8 Comparison with 2023

The 2023 analysis (the notebook in `notebooks/`) used the same split and reported accuracy. The best model then was a tuned random forest trained on K-means SMOTE data, at 98.33%. For each network, the best saved test accuracy was 97.02%, 96.43%, 90.24% and 96.79%, at 50, 200, 50 and 500 epochs, the counts used here. On the same split the current code gives 98.45% for the random forest (trained on SMOTE) and 95.36%, 96.90%, 90.83% and 96.31% for the networks trained the same way. The conclusion that a tuned random forest beats every network, as the networks were trained in 2023, holds on this split and on the 972 new patients (section 5.7).

The 2023 oversampling was done correctly: SMOTE and K-means SMOTE were applied after the split and to the training rows only, and the networks were never resampled, so no synthetic copy of a test patient reached training. Scaling was used only by the hybrid naive Bayes, inside its scikit-learn pipeline, so it was refitted with the model and did not leak either. Separately, the imputation statistics were computed on all rows before the split (section 7), and the network epoch counts were chosen on test accuracy (section 8).

One difference affects how the 2023 ranking should be read. In 2023 the SVM, logistic regression, k-NN and MLP, which all depend on the scale of their inputs, were trained on unstandardised features, so that comparison was partly between scaled and unscaled models. The current code standardises all four on the training rows, and the random forest still leads (section 5.1). Their hyperparameters, though, are still the ones tuned in 2023 on unstandardised features, so these four may be somewhat under-tuned here (section 8). The four networks take the transformed features without standardisation, in 2023 and here.

## 6. Findings

1. **The random forest is the best general model.** It leads on macro F1 and accuracy in cross-validation and on the hold-out split, beats the decision tree in 13 of 15 folds, and keeps its scores on 972 new patients (macro F1 0.885, accuracy 98.1%), where only the balanced LSTM matches it.
2. **The hybrid naive Bayes model is among the best detectors of the rare class.** It finds 92% of hyperthyroid patients in cross-validation and 25 of 26 on the hold-out split, more than logistic regression, LDA or the random forest in most folds; on the 972 new patients it finds 21 of 25, level with logistic regression and LDA (22). Its design is what makes it work: Gaussian and Bernoulli naive Bayes each fail on this data (macro F1 0.24 and 0.31) because each assumes one kind of feature and the records hold two, and giving each kind of feature its own model lifts macro F1 to 0.73, with the steadiest macro F1 of the trained models (± 0.015). The cost is false alarms, 95 of 746 negative patients on the hold-out split. That trade suits a first screening step, where a missed diagnosis costs more than a follow-up test, and does not suit a final diagnosis.
3. **The random forest relies on the central thyroid tests.** TSH and FTI are by far the most important features for the random forest, followed by whether the patient takes thyroxine.
4. **Accuracy is not a usable headline on this data.** Network 1, trained as in 2023, scored 95.4% accuracy while finding 3 of 26 hyperthyroid patients. Network 3 scored 90.8% and found none.
5. **Balancing helps the networks that were failing on the rare class.** Trained on SMOTE data, network 1's hyperthyroid recall rose from 0.12 to 0.81, and network 2's from 0.58 to 0.85. Network 3 did not recover. Its design reduces the 20 features to one maximum per unit before the convolution, which may leave the convolution little to work with.
6. **The networks' showing depends on how they are trained and tested.** Trained as in 2023, no network matches the random forest on any test set. Trained on balanced data, the LSTM is 0.06 macro F1 behind on the hold-out split but level on the 972 new patients. The convolutional designs gain nothing: they treat the order of the columns as meaningful, and in a table it is arbitrary.

## 7. Changes from 2023

| 2023 | Now |
|---|---|
| Accuracy as the headline | Macro F1 headline, balanced accuracy and rare-class recall beside it, a majority-class baseline in every table |
| One 70/30 split | Repeated stratified 5-fold cross-validation, with the 2023 split kept for comparison |
| Imputation statistics computed on all rows before splitting | Fitted on training rows only, inside every fold |
| Classical models trained on balanced data, networks on imbalanced data | Both reported for the networks; every model on balanced data in cross-validation |
| Only the hybrid naive Bayes scaled its inputs | SVM, logistic regression, k-NN and MLP also get a `StandardScaler`, fitted on training rows |
| SMOTE and K-means SMOTE compared | SMOTE only; K-means SMOTE is not used |
| SMOTE unseeded | All randomness seeded; results reproduce from run to run |
| The UCI `.test` files unused | A final independent test on their 972 patients, with bootstrap intervals |
| Results per model as overall scores | Per-class results, paired fold comparisons, an analysis of the hybrid's design and feature importance |
| Colab notebook reading from a personal Google Drive | A Python package and command-line scripts, with the data shipped and checked by SHA-256 |
| Keras | PyTorch |

## 8. Limitations

- **The networks were not cross-validated, and each was trained with one seed.** This matters most for the balanced LSTM, whose tie with the random forest on new patients is a single run. Fifteen runs of each on a laptop CPU take hours; their results come from the single hold-out split. `--cv-neural` runs them.
- **Network settings were chosen on test accuracy in 2023.** Each network uses the epoch count that scored best on the 2023 test split, which flatters their hold-out results slightly.
- **The tuned hyperparameters come from 2023 grid searches on SMOTE data from one split.** They are reused, not re-tuned inside each fold. For the SVM, logistic regression, k-NN and MLP they were tuned on unstandardised features and are now applied to standardised ones.
- **The records date from the 1980s, from one institute.** How well these models transfer to current assays or other populations is untested here.
- **The independent test is small for the rare class.** The 972 new patients include 25 hyperthyroid cases, so close models cannot be told apart on it (section 5.7). The test files come from the same source and period as the training files, so they test new patients, not a new hospital.
- **47 of the 2,800 records have the same feature values as another record.** A duplicate pair can land on both sides of a split, which slightly favours models that memorise, such as 1-nearest-neighbour.

## 9. Reproducing

```bash
pip install -r requirements.txt
python src/run_experiments.py     # results/holdout.csv, cv_folds.csv, cv_summary.csv
python src/run_analysis.py        # results/analysis/: per-class, paired, hybrid and importance tables
python src/run_uci_test.py        # results/uci_test/: the final test on the 972 new patients
```

| Step | Time on a laptop CPU |
|---|---|
| Classical models, hold-out | under 30 seconds |
| Networks, hold-out (each trained twice) | about 23 minutes, 10 of them for network 4 on SMOTE data |
| Cross-validation, classical models | a few minutes |
| `run_analysis.py` | about a minute |
| `run_uci_test.py` | about 40 minutes with the networks, about a minute with `--no-neural` |

Results in this report were produced with Python 3.11.9, scikit-learn 1.9.1, imbalanced-learn 0.14.2, NumPy 2.4.6, pandas 3.1.2 and PyTorch 2.16.0 (CPU). Every random step is seeded, so a rerun with these versions reproduces the tables exactly; other versions may differ in the last digit.

## 10. References

1. Quinlan, J. R., Compton, P. J., Horn, K. A. and Lazarus, L. (1986). Inductive knowledge acquisition: a case study. *Proceedings of the Second Australian Conference on Applications of Expert Systems*, Sydney.
2. Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1, 81-106.
3. Quinlan, R. (1986). Thyroid Disease. UCI Machine Learning Repository. [doi:10.24432/C5D010](https://doi.org/10.24432/C5D010).
4. Chawla, N. V., Bowyer, K. W., Hall, L. O. and Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321-357. [doi:10.1613/jair.953](https://doi.org/10.1613/jair.953).

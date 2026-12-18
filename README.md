# Thyroid Disease Classification

A comparison of fourteen machine learning models for diagnosing thyroid disease from routine patient records: ten classical classifiers, including a hybrid naive Bayes model designed for this study, and four neural networks. The models classify 2,800 patients from the [UCI Thyroid Disease dataset](https://archive.ics.uci.edu/dataset/102/thyroid+disease) as hypothyroid, hyperthyroid or negative. The evaluation is built for the dataset's main difficulty: the rarest class, hyperthyroid, is under 3% of the records.

**Results.** A random forest is the strongest model overall, with a macro F1 of 0.899 and 98.1% accuracy across 15 cross-validation folds. The hybrid naive Bayes finds the most hyperthyroid patients (92%, ahead of logistic regression, LDA and the random forest in most folds), at the cost of more false alarms. On 972 patients held back from every choice, the random forest keeps its scores (macro F1 0.885, 98.1% accuracy) and only one network, an LSTM trained on balanced data, matches it.

## Dataset

**[Thyroid Disease, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/102/thyroid+disease)**

| | Details |
|---|---|
| Source | Garvan Institute (Sydney) records, compiled by Ross Quinlan (1986), [doi:10.24432/C5D010](https://doi.org/10.24432/C5D010) |
| Files used | `allhypo.data` and `allhyper.data` (the same 2,800 patients, one labelled for hypothyroid conditions, the other for hyperthyroid), and their `.test` counterparts (972 further patients, kept back for a final independent test) |
| Classes | 2,503 negative, 220 hypothyroid, 77 hyperthyroid (test files: 876, 71, 25) |
| Features | 20: age, four hormone measurements (TSH, T3, T4U, FTI) and 15 yes/no fields such as sex, medication and past thyroid surgery |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [`data/NOTICE.md`](data/NOTICE.md) |

[Background](docs/01-background.md) explains the thyroid disorders, the blood tests in the records and the history of the dataset.

## Results

Repeated stratified 5-fold cross-validation (3 repeats, 15 test folds), mean ± standard deviation. Every model trains on the same SMOTE-balanced folds.

| Model | Macro F1 | Balanced accuracy | Hyperthyroid recall | Accuracy |
|---|---|---|---|---|
| **Random forest** | **0.899 ± 0.020** | 0.897 ± 0.028 | 0.726 ± 0.082 | **0.981 ± 0.004** |
| Decision tree | 0.865 ± 0.030 | 0.895 ± 0.031 | 0.732 ± 0.085 | 0.972 ± 0.007 |
| MLP | 0.831 ± 0.037 | 0.865 ± 0.043 | 0.712 ± 0.139 | 0.958 ± 0.011 |
| SVM (RBF) | 0.796 ± 0.040 | 0.787 ± 0.045 | 0.528 ± 0.106 | 0.955 ± 0.011 |
| Logistic regression | 0.760 ± 0.023 | 0.908 ± 0.026 | 0.840 ± 0.080 | 0.922 ± 0.013 |
| k-nearest neighbours | 0.745 ± 0.041 | 0.743 ± 0.054 | 0.526 ± 0.134 | 0.935 ± 0.012 |
| LDA | 0.738 ± 0.022 | 0.904 ± 0.035 | 0.830 ± 0.110 | 0.910 ± 0.009 |
| **Hybrid naive Bayes** | 0.731 ± 0.015 | **0.911 ± 0.029** | **0.922 ± 0.071** | 0.902 ± 0.008 |
| Bernoulli naive Bayes | 0.309 ± 0.022 | 0.490 ± 0.047 | 0.398 ± 0.099 | 0.431 ± 0.023 |
| Gaussian naive Bayes | 0.236 ± 0.042 | 0.638 ± 0.030 | 0.878 ± 0.055 | 0.210 ± 0.032 |
| *Always "negative" (baseline)* | 0.315 | 0.333 | 0.000 | 0.894 |

The four neural networks were evaluated on a fixed 70/30 split (840 test patients). The best, an LSTM trained on balanced data, reached a macro F1 of 0.876 against the random forest's 0.933 on the same split. All models were then scored once on the 972 patients of the UCI test files, which no model or setting had seen. The [technical report](docs/REPORT.md) has the full tables.

## Findings

1. **Tree models lead.** The random forest has the best macro F1 and accuracy, and the steadiest accuracy across folds (± 0.004). Trees handle a mix of hormone measurements and yes/no history flags without scaling, and can set sharp thresholds on a hormone level.
2. **The hybrid naive Bayes model turns two failures into a strong rare-class detector.** Gaussian naive Bayes treats yes/no flags as bell curves, and Bernoulli naive Bayes ignores the size of a measurement. On this data they reach macro F1 scores of 0.24 and 0.31. The hybrid applies each variant only to the features it suits and blends their probabilities. That lifts macro F1 to 0.73 and gives the best hyperthyroid recall of all fourteen models in cross-validation, with the steadiest macro F1 across folds (± 0.015). On the 972 held-back patients it finds 21 of 25, level with logistic regression and LDA. Most of the gain comes from giving the measurements their own Gaussian model; blending in the flags then removes false alarms. Its trade-off is more false alarms among negative patients, a trade that suits screening, where a missed diagnosis costs more than a follow-up test.
3. **Accuracy hides failure on the rare class.** Always answering "negative" is 89% accurate. On the fixed split, one neural network reached 95.4% accuracy while finding 3 of the 26 hyperthyroid patients, and another 90.8% while finding none. Macro F1, balanced accuracy and per-class recall are reported throughout for this reason.
4. **More complex is not better here.** Convolutional and recurrent layers assume that neighbouring inputs are related, as pixels or time steps are. The 20 columns of a patient record have no such order. Trained as in 2023, no network matches the random forest; trained on balanced data, the best one, an LSTM, draws level with it on the held-back patients but does not beat it.

## How it works

```mermaid
flowchart LR
    A["UCI records<br/>2,800 patients"] --> B["3 classes<br/>20 features"]
    B --> C{"stratified<br/>folds"}
    C -->|train| D["impute, transform<br/>(fitted on train only)"]
    D --> E["SMOTE<br/>balance"]
    E --> F["14 models<br/>+ baseline"]
    C -->|test| G["same transform"]
    F --> H["macro F1, balanced accuracy,<br/>per-class recall"]
    G --> H
```

Everything learned from data is learned from training rows only: the imputation values, the oversampling and the models. The [technical guide](docs/GUIDE.md) explains each step.

## Reproducing

```bash
pip install -r requirements.txt
python src/run_experiments.py --no-neural   # classical models, a few minutes
python src/run_experiments.py               # adds the neural networks, under an hour on a laptop CPU
python src/run_analysis.py                  # per-class results, paired fold comparisons, feature importance
python src/run_uci_test.py                  # final test on the 972 held-back patients
python -m unittest discover tests
```

Results are written to `results/`. The data ships in `data/` and is checked against its published SHA-256 on every load.

## Repository structure

```
src/
  thyroid/
    data.py             loading, three-class label, leakage-free preprocessing
    models.py           ten classical models, hybrid naive Bayes
    neural.py           four neural networks (PyTorch)
    experiment.py       hold-out and cross-validation protocols, metrics
  run_experiments.py    runs both protocols, writes results/
  run_analysis.py       extra analyses for the report, writes results/analysis/
  run_uci_test.py       final independent test, writes results/uci_test/
tests/                  data, preprocessing and model checks
results/                holdout.csv, cv_folds.csv, cv_summary.csv, analysis/, uci_test/
data/                   the four UCI files and their notice
docs/
  GUIDE.md              technical guide: contents and glossary
  01 to 04 *.md         guide chapters: background, data, models, evaluation
  REPORT.md             technical report
notebooks/
  thyroid_disease_classification_2023.ipynb   the original 2023 analysis
```

## Tech stack

| Area | Technology |
|---|---|
| Classical models | scikit-learn |
| Class balancing | imbalanced-learn (SMOTE) |
| Neural networks | PyTorch (originally Keras) |
| Data | pandas, NumPy |


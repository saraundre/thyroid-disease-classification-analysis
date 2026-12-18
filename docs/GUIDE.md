# Technical Guide

This guide explains the thyroid classification study, from the medical background to the evaluation, and how each part is implemented in [`src/thyroid/`](../src/thyroid). It assumes basic Python and some familiarity with the idea of training and testing a model; the machine learning terms are explained as they come up.

## Chapters

| # | Chapter | Covers |
|---|---|---|
| 1 | [Background](01-background.md) | The thyroid gland and its disorders, the blood tests in the records, where the data comes from, how the project began |
| 2 | [The data and how it is prepared](02-data.md) | The UCI records, the three classes, the 20 features, leakage-free preprocessing, SMOTE |
| 3 | [The models](03-models.md) | Ten classical classifiers, the hybrid naive Bayes, the four neural networks, the baseline |
| 4 | [Evaluating on imbalanced data](04-evaluation.md) | Why accuracy misleads here, macro F1 and balanced accuracy, the two protocols, reading the results |

The [technical report](REPORT.md) gives the results in full.

## The pipeline in one page

```mermaid
flowchart LR
    A["allhypo.data<br/>allhyper.data"] --> B["load<br/>3 classes"]
    B --> C{"split"}
    C -->|training rows| D["Preprocessor.fit<br/>impute, transform"]
    D --> E["SMOTE<br/>balance classes"]
    E --> F["14 models<br/>+ baseline"]
    C -->|test rows| G["Preprocessor.transform"]
    G --> H["scores"]
    F --> H
```

| Module | Contents |
|---|---|
| `data.py` | Loading and checking the files, the three-class label, `Preprocessor` |
| `models.py` | The ten scikit-learn models and `HybridNB` |
| `neural.py` | The four PyTorch networks and a small fit/predict wrapper |
| `experiment.py` | The hold-out and cross-validation protocols, the metrics |
| `../run_experiments.py` | Command line: runs both protocols and writes `results/` |
| `../run_analysis.py` | Command line: per-class results, paired fold comparisons, the hybrid's blend weight and feature importance, in `results/analysis/` |
| `../run_uci_test.py` | Command line: trains on the 2,800 patients and scores once on the 972 held-back patients, in `results/uci_test/` |

## Glossary

| Term | Meaning |
|---|---|
| Balanced accuracy | The average of the recall of each class, so every class counts equally however rare it is |
| Class imbalance | When some classes are far rarer than others; here 77 hyperthyroid records against 2,503 negative |
| Cross-validation | Splitting the data into k parts, training on k − 1 and testing on the remaining one, k times |
| F1 score | The harmonic mean of precision and recall for one class |
| FTI | Free thyroxine index: total T4 corrected for the protein that carries it in the blood |
| Hold-out split | One fixed division of the data into training and test rows |
| Hyperthyroidism | An overactive thyroid: too much thyroid hormone |
| Hypothyroidism | An underactive thyroid: too little thyroid hormone |
| Leakage | Any route by which information from the test rows reaches the training process |
| Macro average | The plain average of a per-class score over the classes, ignoring how many records each has |
| Precision | Of the records a model labels as a class, the share that truly are |
| Recall | Of the records truly in a class, the share the model finds |
| SMOTE | Synthetic Minority Over-sampling Technique: creates new minority records between existing ones |
| Stratified | A split that keeps the class proportions the same in every part |
| T3, T4 | The two thyroid hormones, triiodothyronine and thyroxine |
| TSH | Thyroid-stimulating hormone, released by the pituitary gland to drive the thyroid |

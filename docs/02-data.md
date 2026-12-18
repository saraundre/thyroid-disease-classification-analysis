# 2. The data and how it is prepared

## The records

The data comes from the Garvan Institute in Sydney and was published by Ross Quinlan through the UCI Machine Learning Repository. It is one of the standard benchmark datasets for medical classification; [chapter 1](01-background.md) gives its history and explains the tests and diagnoses. Four of its files are used here:

| File | Rows | Diagnosis column |
|---|---|---|
| `allhypo.data` | 2,800 | negative, or one of three hypothyroid subtypes |
| `allhyper.data` | 2,800 | negative, or one of three hyperthyroid subtypes |
| `allhypo.test` | 972 | as `allhypo.data`, for different patients |
| `allhyper.test` | 972 | as `allhyper.data`, for different patients (one further subtype, secondary toxic) |

The two `.data` files hold the same 2,800 patients in the same order, with identical features. Only the diagnosis column differs. The same holds for the two `.test` files and their 972 patients, none of whom appear in the `.data` files. All training, tuning and model comparison use the 2,800; the 972 are used once, as a final independent test (chapter 4). [`data.load`](../src/thyroid/data.py) checks this before joining them: each row ends with a record number after a `|`, and the two files must list the same numbers in the same order.

Each row has 29 features: age and sex, thirteen yes/no flags from the patient's history (on thyroxine, pregnant, thyroid surgery, lithium and so on), five hormone measurements, a "was it measured" flag for each, a sixth hormone (TBG) and the referring clinic.

## Three classes

The subtypes are merged into three classes:

| Class | From | Records | Test records |
|---|---|---|---|
| hypothyroid | compensated, primary and secondary hypothyroid | 220 | 71 |
| hyperthyroid | hyperthyroid, T3 toxic, goitre, secondary toxic | 77 | 25 |
| negative | everything else | 2,503 | 876 |

No record is positive in both files, so the merge never has to choose.

The classes are badly imbalanced. Hyperthyroid records are 2.75% of the data, and a model that always answers "negative" is right 89% of the time. That one fact shapes the whole evaluation (chapter 4).

## From 29 columns to 20 features

| Step | What and why |
|---|---|
| Drop | TBG (missing in all 2,800 rows), the referral source, the record number, and the six "measured" flags, which only say whether the hormone value is present |
| Drop TT4 | FTI is TT4 divided by T4U (in this data the two correlate at 0.9999), so TT4 adds almost nothing once both are in. The 2023 analysis confirmed it with variance inflation factors. |
| Fix age | One record gives an age of 455. Ages above 120 are treated as missing. |
| Impute | Missing hormone values get the training median; missing flags get the most common training value |
| Transform | Skewed measurements are compressed: square root for age, T3 and FTI; log(1 + x) for TSH and T4U. These were the transforms that left each feature closest to symmetric in 2023. |
| Encode | Sex becomes 1 for male, and each flag becomes 1 for true |

The result is 20 numbers per patient: five continuous (age, TSH, T3, T4U, FTI), then fifteen binary.

## Fitting on training rows only

The medians and most common values are *learned*. In [`Preprocessor`](../src/thyroid/data.py) they are learned in `fit()` from the training rows and only applied in `transform()`. In cross-validation the preprocessor is refitted inside every fold. If the median came from all 2,800 rows, information about the test rows would leak into the training features. The effect here is small, because a median barely moves, but the rule costs nothing and the same mistake can be large elsewhere.

## Balancing with SMOTE

To stop the models from learning that "negative" is almost always the right answer, the training rows are oversampled with SMOTE (Synthetic Minority Over-sampling Technique). For each minority record, SMOTE picks one of its nearest neighbours of the same class and creates a new record at a random point on the line between them, until every class is as large as the largest.

Two rules apply. SMOTE runs **after** the split and only on training rows; synthetic copies of test patients in the training set would inflate every score. And the test rows are never balanced, because they stand for patients as they actually arrive.

One side effect: a point between a 0 and a 1 is a fraction, so SMOTE produces flags like 0.4. Tree models simply split on them. The hybrid naive Bayes model rounds them back to 0 or 1.

# 1. Background

This chapter covers the medical side of the problem, where the data comes from, and how the project began. The later chapters cover the machine learning.

## The thyroid gland

The thyroid is a small gland at the front of the neck. It makes two hormones, thyroxine (T4) and triiodothyronine (T3), which set the pace of the body's metabolism: how fast it uses energy, how warm it stays, how fast the heart beats. T4 is made in larger amounts; much of it is converted to T3, the more active form, in the rest of the body.

The thyroid does not decide on its own how much to make. The pituitary gland, at the base of the brain, releases thyroid-stimulating hormone (TSH), which tells the thyroid to produce more. When thyroid hormone levels rise, the pituitary releases less TSH, and when they fall it releases more. This feedback loop keeps the levels steady.

```mermaid
flowchart LR
    P["Pituitary gland"] -->|"TSH"| T["Thyroid gland"]
    T -->|"T4 and T3"| B["The rest of the body"]
    T -.->|"high T4/T3 lowers TSH"| P
```

Because of the loop, TSH is often the first test a doctor looks at. In the most common forms of thyroid disease it moves in the opposite direction to the thyroid hormones.

## Two disorders

| | Hypothyroidism (underactive) | Hyperthyroidism (overactive) |
|---|---|---|
| What happens | Too little thyroid hormone | Too much thyroid hormone |
| Typical signs | Tiredness, weight gain, feeling cold, a slow heart rate | Weight loss, a fast or irregular heartbeat, anxiety, feeling hot |
| Typical blood tests | High TSH, low T4 | Low TSH, high T4 and/or T3 |
| Common treatments | Thyroxine tablets to replace the missing hormone | Antithyroid drugs, radioactive iodine (I131) or surgery |

The symptoms are vague and overlap with many other conditions, so the diagnosis rests on blood tests read together with the patient's history.

The records use finer diagnoses, which this study groups into the two classes:

| Diagnosis in the records | Meaning | Class here |
|---|---|---|
| Primary hypothyroid | The thyroid itself is failing; TSH is high | hypothyroid |
| Compensated hypothyroid | TSH is raised but T4 is still in range: the gland keeps up only under extra stimulation | hypothyroid |
| Secondary hypothyroid | The pituitary makes too little TSH, so the thyroid is under-stimulated; TSH is not raised | hypothyroid |
| Hyperthyroid | Too much thyroid hormone | hyperthyroid |
| T3 toxic | T3 raised while T4 may be normal | hyperthyroid |
| Toxic goitre | An enlarged thyroid producing too much hormone | hyperthyroid |
| Secondary toxic | The pituitary over-stimulates the thyroid (one patient, in the test file only) | hyperthyroid |

## What each record contains

**Blood tests.**

| Test | What it measures |
|---|---|
| TSH | Thyroid-stimulating hormone from the pituitary |
| T3 | Triiodothyronine, the more active thyroid hormone |
| TT4 | Total thyroxine: the hormone carried by blood proteins plus the small free part |
| T4U | Thyroxine uptake: an estimate of how much carrier protein is available |
| FTI | Free thyroxine index: TT4 corrected for carrier protein. In these records FTI equals TT4 divided by T4U |
| TBG | Thyroxine-binding globulin, the main carrier protein (never recorded in these files) |

Most thyroxine in the blood is bound to carrier proteins, and only the free part acts on the body. Pregnancy and some medicines raise the amount of carrier protein, which raises TT4 without any change in thyroid function. FTI corrects for this, which is why it is often more informative than TT4 alone.

**History flags.** Fifteen yes/no fields describe the patient: sex, whether they take thyroxine or antithyroid medication, past thyroid surgery or I131 treatment, pregnancy, current illness, lithium (a psychiatric medicine known to affect the thyroid), a goitre or tumour, an underactive pituitary, whether the referring doctor suspected an under- or overactive thyroid, and a psychiatric flag.

These matter because the same test result can mean different things. A low TSH in a patient taking thyroxine may only mean the dose is too high, and a patient who is unwell for other reasons can have abnormal thyroid tests without thyroid disease. A model, like a doctor, has to read the tests in the light of the history.

## Where the data comes from

The records were supplied by the Garvan Institute in Sydney (spelled "Garavan" in most of the UCI notes) together with J. Ross Quinlan, whom the notes place at the New South Wales Institute, Sydney. Quinlan left them at the University of California, Irvine, in 1987 for that year's Machine Learning Workshop, and they became part of the UCI Machine Learning Repository.

Quinlan is known for decision-tree learning, and the files are formatted for his C4 decision-tree program. The UCI notes point to two papers for the original experiments: *Inductive knowledge acquisition: a case study* (Quinlan, Compton, Horn and Lazarus, 1986) and *Induction of decision trees* (Quinlan, 1986). The records have been a standard benchmark for medical classification since.

The UCI collection holds several thyroid files. This study uses two, `allhypo.data` and `allhyper.data`, which hold the same 2,800 patients with a hypothyroid diagnosis in one and a hyperthyroid diagnosis in the other. Both also come with a separate test file, `allhypo.test` and `allhyper.test`, of 972 further patients. Model comparison and every choice of setting use only the 2,800; the 972 are kept back and used once, at the end, as an independent test.

## How the project began

The project began in 2023 as a single notebook, kept in [`notebooks/`](../notebooks). It explored the records, cleaned and transformed them, and compared models on one 70/30 train/test split:

- ten classical models, tuned by grid search and trained on the training rows balanced with two oversamplers, SMOTE and K-means SMOTE. One of the ten is the hybrid naive Bayes model, designed for this study, which combines two naive Bayes variants (chapter 3);
- four neural network designs in Keras, trained on the original, unbalanced training rows at budgets of 50, 100, 200 and 500 epochs.

Both oversamplers were applied after the split and to the training rows only, so no synthetic copy of a test patient reached training. Models were compared by accuracy, and a tuned random forest came out on top at 98.33%.

The current version keeps that split as one of its two protocols, so the results can be compared directly. It adds the parts that make the comparison sound on such unbalanced data: metrics that weigh every class equally, a majority-class baseline, repeated cross-validation, and preprocessing fitted on training rows only. The [technical report](REPORT.md) lists every change.

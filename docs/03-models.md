# 3. The models

Fourteen models are compared: ten from scikit-learn and four neural networks. Their settings are the ones the 2023 grid searches selected (see the notebook in this repository's first commit). They are fixed in code, so every run trains the same models.

## Classical models

| Model | Settings | Idea in one line |
|---|---|---|
| Decision tree | depth ≤ 12 | A sequence of yes/no questions about single features |
| Random forest | 200 trees, depth ≤ 18, √20 features per split, no bootstrap | Many decorrelated trees voting |
| SVM (RBF kernel) | C = 1000, γ = 1/20 | The widest boundary between classes in a curved feature space |
| Gaussian naive Bayes | defaults | Each feature normal within each class, features independent |
| Bernoulli naive Bayes | defaults | Each feature a yes/no coin within each class |
| Hybrid naive Bayes | α = 0.464 | Gaussian on the 5 measurements, Bernoulli on the 15 flags, blended |
| Logistic regression | multinomial, no penalty | A linear score per class, turned into probabilities |
| Linear discriminant analysis | shrinkage covariance | Normal classes sharing one covariance, giving linear boundaries |
| k-nearest neighbours | k = 1, Minkowski p = 1.2 | The label of the most similar training patient |
| MLP | 7 hidden layers, 80 down to 14 units, tanh | A feed-forward neural network, scikit-learn's version |

Models that depend on distances or on the scale of their inputs (SVM, logistic regression, k-NN, MLP) get a `StandardScaler` in front, fitted on the training rows. Trees and naive Bayes do not need one.

### The hybrid naive Bayes

The hybrid naive Bayes model was designed for this study. Naive Bayes multiplies one probability per feature. Gaussian naive Bayes models every feature as a bell curve, which suits a hormone level and makes no sense for a yes/no flag. Bernoulli naive Bayes models every feature as a coin flip, which suits a flag and throws away the size of a measurement. The hybrid fits each half of the features with the variant that suits it, then blends the two probability estimates:

```python
p = (1 - alpha) * gaussian.predict_proba(X[:, :5]) + alpha * bernoulli.predict_proba(X[:, 5:] > 0.5)
```

Both single variants fail badly on this data (chapter 4). The hybrid does far better than either, which is the point of building it. Most of the gain comes from the split itself: the Gaussian half alone, on the five measurements, already reaches a macro F1 of about 0.7. Blending in the Bernoulli half at α ≈ 0.46 adds a little more by cutting false alarms, and above α ≈ 0.6 the flags start to dominate and results fall. Section 5.5 of the [technical report](REPORT.md) has the numbers.

## Neural networks

The networks were designed in Keras in 2023 and are rebuilt here in PyTorch ([`neural.py`](../src/thyroid/neural.py)) with the same layers, widths, dropout, optimiser (Adam, learning rate 0.001), batch size 32 and epoch counts. Twenty per cent of the training rows are held back for monitoring, as Keras's `validation_split=0.2` did.

| Network | Layers | Epochs |
|---|---|---|
| 1: dense | Dense 64, dropout 0.2, Dense 32, dropout 0.2, output 3 | 50 |
| 2: LSTM | LSTM 64 over the features, dropout, Dense 32, dropout, output 3 | 200 |
| 3: dense then CNN | Dense 64, 128, 128 applied to each feature, max over features, Conv1D 64 × 3, max pool, output 3 | 50 |
| 4: MLP + CNN | an MLP branch and a two-layer 1D CNN branch, each producing 3 class probabilities, concatenated, Dense 64, output 3 | 500 |

Networks 2, 3 and 4 read the 20 features as a sequence of 20 values with one channel, which lets a convolution or an LSTM run over them. The order of the features is arbitrary, though: TSH sits next to age only because of where the columns were placed. A convolution assumes neighbouring inputs are related, as neighbouring pixels or time steps are. That assumption does not hold for a table, so these designs carry less advantage on tabular data than on images or signals.

The epoch counts are the ones that gave the best test accuracy in 2023. Choosing a setting by its test score makes that score optimistic, so the network results in chapter 4 lean slightly in the networks' favour.

## The baseline

`DummyClassifier(strategy="most_frequent")` always predicts the class that is most common in the training data, which is "negative". It is trained on the real class mix, never on balanced data. Every model has to beat it, and on accuracy alone that is harder than it sounds.

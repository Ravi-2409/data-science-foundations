# 08 - Intro Machine Learning: Classification and Customer Segmentation

> Code: `src/shopstats/ml.py`. Tests: `tests/test_ml.py`.
> Notebook: `notebooks/06_intro_ml.ipynb`.

## 1. What machine learning is (and is not)

Machine learning learns a function from data to make **predictions** or find
**structure**, judged by performance on data it has not seen.

| Type | Has a label? | Example here |
|---|---|---|
| Supervised - classification | yes, categorical | will a user buy in 4 weeks? |
| Supervised - regression | yes, numeric | next month's spend |
| Unsupervised - clustering | no | RFM customer segments |
| Unsupervised - anomaly | no | bot detection |

Statistics (docs 03-07) asks "what is the effect and how sure are we?". ML asks
"how well can we predict?". The skills overlap; the success criteria differ.
A model with AUC 0.9 can have meaningless coefficients, and a regression with
R-squared 0.05 can estimate an effect precisely.

## 2. Framing the prediction problem

The single most important step, and the one data engineers most influence:

- **Prediction time**: July 1 (experiment start).
- **Features**: only data available **before** July 1 - pre-period orders,
  revenue, sessions, tenure, age, device, channel, country, loyalty.
- **Label**: converted between assignment and July 28.
- **Population**: control-group users (their label reflects business as usual,
  not the treatment).

```
   past (features)                         future (label)
 |-------------------------------------|-------------------------|
 May 6                         July 1 (prediction time)      July 28
```

### Leakage

**Leakage** = information in the features that would not be available at
prediction time. It produces spectacular offline scores and useless models.
Examples: using `sessions` during the test window as a feature (it is
generated together with the label), a "days since last order" computed on
today's data, target encoding computed on the full dataset, or a
`refund_issued` column that only exists for buyers.
`tests/test_ml.py::test_classifier_beats_baseline_without_leakage` asserts that
no outcome-period column is among the features. In production, **point-in-time
correct** feature tables (feature stores) prevent leakage by construction
(doc 09).

## 3. Honest evaluation

### Train / validation / test

```
all labelled users (control group)
 |-- 75% train ------------------------------------| 25% test (touched ONCE)
      |-- 5-fold cross-validation for model choice
      |-- 20% validation slice for threshold tuning
```

- **Training set**: fit models.
- **Validation** (or CV): compare models, tune hyperparameters and thresholds.
- **Test set**: final, unbiased estimate. If you look at it repeatedly while
  tuning, it silently becomes a validation set and its score becomes
  optimistic.

`train_test_split(..., stratify=y)` keeps the 17% positive rate in every split.
For time-dependent problems, split by **time** (train on earlier, test on
later), never randomly.

### Cross-validation

k-fold CV trains k models, each validated on a different fold, and averages
the scores. It uses data efficiently and gives a variance estimate:

```
model                roc_auc  (+/- sd)   pr_auc   brier
baseline_majority     0.500   (0.000)    0.174    0.144
logistic_regression   0.678   (0.014)    0.357    0.132
gradient_boosting     0.681   (0.009)    0.357    0.132
```

The gradient-boosted trees are not meaningfully better than logistic
regression (difference << fold SD), so we choose the simpler, interpretable
model. Always include a **dummy baseline**: without it, "AUC 0.68" has no
reference.

### Pipelines prevent preprocessing leakage

Imputation, scaling and one-hot encoding live **inside** a scikit-learn
`Pipeline` (`ml._preprocessor`), so during CV they are fit on training folds
only. Fitting a scaler on the full dataset before CV leaks test-fold
statistics into training.

## 4. The bias-variance trade-off

```
error
  |\                                   / total error
  | \  bias^2                        /
  |  \___                        __/
  |      \______          ______/  variance
  |             \________/
  +-------------------------------------- model complexity
     underfit            sweet spot        overfit
```

- **Underfitting** (high bias): too simple; bad on train and test.
- **Overfitting** (high variance): memorises noise; great on train, worse on
  test.
- Remedies for overfitting: more data, regularisation (L1/L2 - logistic
  regression's default C=1), shallower trees (`max_depth=3`), early stopping,
  simpler features.

## 5. Classification metrics

### Confusion matrix

```
                 predicted 0     predicted 1
actual 0         TN               FP   (false alarm)
actual 1         FN (missed)      TP
```

- **Accuracy** = (TP + TN) / all. Useless for imbalanced data: predicting
  "nobody buys" scores 83%.
- **Precision** = TP / (TP + FP): of those we target, how many buy?
- **Recall** (sensitivity, TPR) = TP / (TP + FN): of the buyers, how many did
  we find?
- **F1** = harmonic mean of precision and recall.
- **Specificity** = TN / (TN + FP); **FPR** = 1 - specificity.

### Threshold-free metrics

- **ROC AUC**: probability that a random positive is scored above a random
  negative. 0.5 = random, 1 = perfect. Insensitive to class balance.
- **PR AUC** (average precision): area under precision-recall; its baseline is
  the positive rate (0.174), so 0.357 is about 2x better than random. More
  informative than ROC AUC for rare positives.
- **Brier score**: mean squared error of probabilities (calibration +
  discrimination); lower is better.
- **Lift at top k%**: conversion among the top-scored 10% divided by the
  average. Here **2.5x** - the number a marketer understands.

### Choosing the threshold

On the test set (`train_and_evaluate`):

```
threshold  accuracy  precision  recall   f1
0.50         0.830     0.59      0.07   0.13
0.22         0.784     0.38      0.36   0.37   (tuned for F1 on validation)
```

At 0.5 the model almost never predicts a purchase (probabilities rarely exceed
0.5 when the base rate is 17%). The right threshold depends on **costs**: if a
retention email costs 0.10 and a converted user is worth 20, you target
everyone with p > 0.005 - a much lower threshold. F1 is a generic default;
expected value is better. Tune thresholds on validation data, never on test.

### Calibration

A calibrated model's "0.3" means 30% of such users buy. Logistic regression is
usually well calibrated; boosted trees and resampled training sets often are
not (fix with Platt scaling or isotonic regression). Calibration matters
whenever probabilities feed decisions or budgets.

### Imbalanced data

Options: better metrics (PR AUC), threshold tuning, class weights, and only
then resampling (SMOTE/undersampling - which distorts calibration). With a 17%
positive rate, threshold tuning is enough.

## 6. Interpreting the model

Logistic regression coefficients on standardised features
(`ClassifierResult.coefficients`) show the main drivers: pre-period orders and
revenue, loyalty, and tenure. For tree models use permutation importance or
SHAP values. Remember: importance means "useful for prediction", not
"causes conversion" - a feature can be predictive because it is a symptom.

## 7. Unsupervised learning: k-means on RFM

### RFM features

`ml.rfm_table` (and the rule-based SQL version `sql/05_rfm.sql`), as of July 1:

- **Recency**: days since last order (lower = better).
- **Frequency**: number of orders.
- **Monetary**: total spend.

### Preprocessing for distance-based methods

k-means uses Euclidean distance, so:

1. **Log-transform** skewed features (`log1p`), otherwise a few big spenders
   dominate.
2. **Standardise** (z-scores), otherwise the feature with the largest units
   (money) dominates distances.

### The algorithm

```
1. pick k initial centroids (k-means++ spreads them out)
2. assign each point to the nearest centroid
3. move each centroid to the mean of its points
4. repeat 2-3 until assignments stop changing
```

It minimises **inertia** (within-cluster sum of squares), finds convex,
similar-sized clusters, depends on initialisation (hence `n_init=10`), and
always returns k clusters even if the data has none.

### Choosing k

- **Elbow**: inertia always falls with k; look for diminishing returns.
- **Silhouette score**: for each point, (b - a) / max(a, b), where a = mean
  distance to its own cluster and b = to the nearest other cluster. Ranges -1
  to 1; higher = better separated. Computed on a 4,000-point sample for speed
  (`choose_k`).

```
k            2     3     4     5     6
silhouette  0.42  0.36  0.36  0.29  0.30
```

Silhouette prefers k = 2 (buyers vs one-time buyers - true but not useful). We
choose **k = 4** for actionability; k = 4 is tied with k = 3 and clearly
better than 5+. The metric informs; the business decides.

### Profiling and naming segments

```
segment              customers  med. recency  med. freq  med. spend  revenue
Champions               1,197        10           5          696       42%
At-risk regulars        2,799        41           2          275       33%
New small baskets       2,257         7           1          104       11%
Hibernating             4,884        59           1           68       14%
```

Names come from rules on cluster medians (`ml.name_clusters`), making them
reproducible. Actions follow: protect Champions (11% of customers, 42% of
revenue - a classic Pareto pattern), win back At-risk regulars, nurture new
customers, and spend little on Hibernating.

Alternatives: hierarchical clustering (dendrograms, any distance), DBSCAN
(arbitrary shapes, finds noise/outliers), Gaussian mixtures (soft
assignments, elliptical clusters). Simple RFM quintile rules (SQL) are often
good enough and easier to explain.

## 8. From notebook to production (where DE comes in)

- **Feature pipelines**: the same feature code for training and serving
  (avoid **training-serving skew**); point-in-time joins; feature stores.
- **Reproducibility**: versioned data, code, seeds, and model artefacts.
- **Monitoring**: input drift (feature distributions), prediction drift,
  label-based performance once labels arrive, data-quality checks upstream.
- **Feedback loops**: targeting users changes their behaviour and future
  labels; keep a random holdout to measure true lift (an experiment again).
- **Batch vs online scoring**: nightly batch scores to a table vs a
  low-latency API.

## Common pitfalls

- Leakage through features or preprocessing.
- Reporting accuracy on imbalanced data.
- Tuning on the test set.
- Random splits for time-dependent problems.
- k-means on unscaled, skewed features.
- Treating cluster labels or feature importances as causal truths.

## Check yourself

1. Why is `sessions during the test window` a leaky feature?
2. A model has 83% accuracy predicting conversion at a 17% base rate. Good?
3. When is PR AUC more informative than ROC AUC?
4. Why must the scaler be inside the CV pipeline?
5. Precision 0.38, recall 0.36. Explain both to a marketer.
6. Why log-transform and standardise before k-means?
7. Silhouette is highest at k = 2. Why might you still choose k = 4?

**Answers**

1. It is measured during the label window and moves together with the label;
   it would not exist at prediction time.
2. Not necessarily: always predicting "no" also gives 83%. Look at
   precision/recall, PR AUC, lift.
3. When positives are rare and you care about the positive class; ROC AUC can
   look good while precision is poor.
4. Otherwise the scaler sees validation-fold statistics, leaking information
   and inflating CV scores.
5. Of the users we target, 38% buy; of all users who will buy, we reach 36%.
6. k-means uses Euclidean distance: skew and large-unit features (money) would
   dominate the clusters.
7. Two clusters may be statistically clean but not actionable; k = 4 has nearly
   the same silhouette and maps to distinct marketing actions.

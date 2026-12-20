# 11 - Glossary

Short definitions with a pointer to where each term is used in this repo.
Abbreviations: DE = data engineering, DS = data science.

## A

- **A/A test** - an experiment where both arms get the same experience; used to
  validate the platform (expect no SRM and ~alpha false positives). Doc 05.
- **A/B test** - a randomized controlled experiment comparing a control and a
  treatment. Doc 05, `experiment.py`.
- **Accuracy** - share of correct predictions; misleading on imbalanced data.
  Doc 08.
- **Alpha (significance level)** - the type I error rate accepted in advance,
  usually 0.05. `ExperimentConfig.alpha`.
- **Alternative hypothesis (H1)** - the claim that an effect exists. Doc 04.
- **AME (average marginal effect)** - average change in predicted probability
  per unit change of a predictor in a logistic model. Doc 07.
- **ANCOVA / regression adjustment** - adding pre-treatment covariates to the
  treatment regression to reduce variance. `regression_adjusted_ate`.
- **AOV (average order value)** - revenue / orders; a ratio metric. Doc 06.
- **At-least-once delivery** - a pipeline guarantee that can produce
  duplicates. Doc 09.
- **AUC (ROC)** - probability a random positive is ranked above a random
  negative. Doc 08.

## B

- **Base rate** - prior prevalence of a class or of true effects; ignoring it
  causes base-rate neglect. Doc 02.
- **Benjamini-Hochberg (BH)** - procedure controlling the false discovery rate.
  `hypothesis.benjamini_hochberg`.
- **Bessel's correction** - dividing by n - 1 for the sample variance. Doc 01.
- **Beta** - type II error rate; power = 1 - beta. Doc 04.
- **Bias (estimator)** - systematic difference between an estimator's expected
  value and the truth. Doc 03.
- **Bias-variance trade-off** - simple models underfit, complex models overfit.
  Doc 08.
- **Bonferroni correction** - multiply p-values by the number of tests; controls
  FWER. Doc 04.
- **Bootstrap** - resampling with replacement to approximate a sampling
  distribution. `descriptive.bootstrap_ci`.
- **Brier score** - mean squared error of predicted probabilities. Doc 08.

## C

- **Calibration** - predicted probabilities match observed frequencies. Doc 08.
- **Central Limit Theorem (CLT)** - sample means are approximately normal for
  large n. `descriptive.clt_table`.
- **Chi-square test** - tests independence of categorical variables or
  goodness of fit. `chi_square_independence`, `srm_check`.
- **Cluster bootstrap** - resampling whole clusters (users) instead of rows
  (sessions). `cluster_bootstrap_quantile_diff`.
- **Coefficient of variation (CV)** - SD / mean; drives required sample size.
  Doc 06.
- **Cohort** - users grouped by a shared start event. `sql/01_cohort_retention.sql`.
- **Collider** - a common effect of two variables; conditioning on it creates
  spurious association. Doc 04.
- **Confidence interval (CI)** - a range from a procedure that captures the true
  parameter in a stated share (e.g. 95%) of repetitions. Doc 03.
- **Confounder** - a variable affecting both treatment and outcome (loyalty in
  the coupon example). Doc 07.
- **Confusion matrix** - table of TP, FP, TN, FN. Doc 08.
- **Contract (data)** - agreed schema, semantics and quality of a dataset.
  Doc 09.
- **Correlation** - standardised linear (Pearson) or monotonic (Spearman)
  association. Doc 01.
- **Counter metric** - a metric paired with a goal metric to catch gaming.
  Doc 06.
- **Covariance** - joint variability of two variables. Doc 02.
- **Cross-validation** - repeated train/validate splits for model selection.
  Doc 08.
- **CUPED** - variance reduction using a pre-experiment covariate:
  Y - theta (X - mean X). `experiment.cuped_adjust`.

## D - F

- **Delta method** - linear approximation for the variance of a function of
  estimators (ratios, relative lifts). `experiment.ratio_metric`.
- **Dilution** - effect measured on users who never saw the change, shrinking
  the observed lift. Doc 05.
- **Effect size** - magnitude of an effect (difference, relative lift, Cohen's
  d, odds ratio). Doc 04.
- **Exposure** - the logged moment a user actually experiences a variant.
  Doc 05, 09.
- **External validity** - whether results generalise to other times and
  populations. Doc 05.
- **F1 score** - harmonic mean of precision and recall. Doc 08.
- **False discovery rate (FDR)** - expected share of false positives among
  rejected hypotheses. Doc 04.
- **Family-wise error rate (FWER)** - probability of at least one false
  positive across tests. `family_wise_error`.
- **Fan-out** - row multiplication from joining at mismatched grains. Doc 10.
- **Feature store** - system serving point-in-time-correct features for training
  and inference. Doc 09.
- **Funnel** - ordered steps toward a goal with step conversion rates.
  `sql/02_checkout_funnel.sql`.

## G - L

- **Goodhart's law** - a measure that becomes a target stops being a good
  measure. Doc 06.
- **Grain** - what one row represents. Doc 01.
- **Guardrail metric** - a metric that must not degrade beyond a tolerance.
  `ExperimentConfig.guardrails`.
- **Heteroskedasticity** - non-constant residual variance; use robust SEs.
  Doc 07.
- **Holm correction** - step-down FWER control, more powerful than Bonferroni.
  `hypothesis.holm`.
- **Interaction** - effect of one variable depends on another. Doc 07.
- **IQR** - Q3 - Q1; basis of Tukey outlier fences. `cleaning.iqr_bounds`.
- **k-means** - clustering by minimising within-cluster squared distances.
  `ml.segment_customers`.
- **Kurtosis** - tail heaviness. Doc 01.
- **Law of Large Numbers** - sample averages converge to the expectation.
  Doc 02.
- **Leakage** - features containing information unavailable at prediction
  time. Doc 08.
- **Lift** - relative improvement; in ML, rate among top-scored vs average.
- **Logistic regression** - models log-odds of a binary outcome. `fit_logit`.
- **Lognormal** - distribution whose log is normal; typical for money. Doc 02.

## M - O

- **MAD** - median absolute deviation; robust spread. `robust_zscore_outliers`.
- **Mann-Whitney U** - rank-based two-sample test. `hypothesis.mann_whitney`.
- **MAR / MCAR / MNAR** - missing at random / completely at random / not at
  random. Doc 01.
- **MDE (minimum detectable effect)** - smallest effect the design is powered to
  detect. `ExperimentConfig.mde_abs`.
- **Mediator** - variable on the causal path between treatment and outcome; do
  not adjust for it. Doc 07.
- **Metric layer / semantic layer** - single governed definitions of metrics.
  Doc 09.
- **Mix shift** - change in population composition that moves an aggregate.
  Doc 10.
- **Multicollinearity** - correlated predictors making coefficients unstable;
  see VIF. Doc 07.
- **North star metric** - the metric best capturing long-term customer value.
  Doc 06.
- **Novelty effect** - temporary response to something new. Doc 05.
- **Null hypothesis (H0)** - the "no effect" claim tested. Doc 04.
- **Odds ratio** - multiplicative change in odds. Doc 07.
- **OEC** - overall evaluation criterion combining metrics. Doc 06.
- **OLS** - ordinary least squares regression. `regression.fit_ols`.
- **Overfitting** - fitting noise; good train, poor test performance. Doc 08.

## P - R

- **p-hacking** - trying analyses until one is significant. Doc 04.
- **p-value** - probability under H0 of a result at least as extreme as
  observed. Doc 04.
- **Peeking** - repeatedly checking results and stopping when significant.
  `simulate_peeking`.
- **Percentage point (pp)** - absolute difference between two percentages
  (17.4% -> 18.96% = +1.56 pp). Doc 04.
- **Point-in-time correctness** - features computed only from data available at
  the prediction time. Doc 08.
- **Power** - probability of detecting a true effect of a given size.
  `power_two_proportions`.
- **Precision / recall** - TP / predicted positives; TP / actual positives.
  Doc 08.
- **Pre-registration** - fixing hypotheses and analysis before seeing data.
  `config.py`.
- **R-squared** - share of outcome variance explained by a model. Doc 07.
- **Randomization unit** - the entity randomly assigned (user here). Doc 05.
- **Ratio metric** - metric defined as a ratio of sums (AOV, CTR). Doc 06.
- **Regression to the mean** - extreme values tend to be followed by less
  extreme ones. Doc 04.
- **Retention** - share of a cohort still active after time k. Doc 10.
- **RFM** - recency, frequency, monetary customer features. `ml.rfm_table`.
- **Right-censoring** - outcome not yet observable for recent units. Doc 10.
- **Robust standard errors (HC3)** - SEs valid under heteroskedasticity. Doc 07.

## S - Z

- **Sample ratio mismatch (SRM)** - observed arm sizes inconsistent with the
  designed split; signals broken assignment or logging. `srm_check`.
- **Sampling distribution** - distribution of a statistic across repeated
  samples. Doc 03.
- **Sequential testing** - methods valid under continuous monitoring. Doc 05.
- **Silhouette score** - cluster separation quality in [-1, 1]. `ml.choose_k`.
- **Simpson's paradox** - a trend reverses when groups are combined.
  `simpsons_paradox_example`.
- **Skewness** - asymmetry of a distribution. Doc 01.
- **Standard error (SE)** - SD of an estimator's sampling distribution.
  Doc 03.
- **SUTVA** - no interference between units and one version of treatment;
  violated by network effects. Doc 05.
- **Surrogate metric** - short-term metric validated to predict a long-term
  outcome. Doc 06.
- **t-test (Welch, Student, paired)** - tests for mean differences.
  `welch_ttest`.
- **Triggered analysis** - analysing only units that reached the changed
  surface, logged identically in both arms. Doc 05.
- **Type I / Type II error** - false positive / false negative. Doc 04.
- **Type M / Type S error** - exaggerated magnitude / wrong sign among
  significant results. Doc 04.
- **VIF** - variance inflation factor, multicollinearity diagnostic.
  `regression.vif_table`.
- **Wilson interval** - well-behaved CI for a proportion. `proportion_ci`.
- **Winsorizing / capping** - limiting extreme values at a percentile.
  `cleaning.winsorize`.
- **z-score** - (x - mean) / SD. `cleaning.zscore_outliers`.

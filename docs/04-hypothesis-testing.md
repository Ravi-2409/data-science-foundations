# 04 - Hypothesis Testing: Intuition, Tests and Pitfalls

> Code: `src/shopstats/hypothesis.py`. Tests: `tests/test_hypothesis.py`.
> Notebook: `notebooks/03_hypothesis_testing.ipynb`.

## 1. The intuition: a courtroom

A hypothesis test is a court case against "nothing happened".

- **H0, the null hypothesis**: the defendant is innocent. "The new checkout has
  no effect on conversion" (p_treatment = p_control).
- **H1, the alternative**: "it has an effect" (two-sided: different; one-sided:
  greater).
- **Evidence**: a **test statistic** that measures how far the data are from
  what H0 predicts, in units of standard error. For our primary metric:
  z = (pB - pA) / SE = 3.38.
- **Verdict**: if the evidence would be very surprising under H0, reject H0.
  Otherwise "not guilty" - which is **not** the same as "innocent". Failing to
  reject H0 never proves no effect; the test may simply lack power.

## 2. The p-value, precisely

> The p-value is the probability, **assuming H0 is true**, of observing a test
> statistic at least as extreme as the one observed.

Our z = 3.38 gives p = 2 x P(Z > 3.38) = 0.0007. Under "no effect", a gap this
large (either direction) would appear about 7 times in 10,000 experiments.

What the p-value is **not**:

- Not the probability that H0 is true.
- Not the probability the result is a fluke.
- Not the size or importance of the effect (huge n makes trivial effects
  significant).
- Not 1 - probability the result replicates.

Under a true H0 a valid p-value is **uniformly distributed** on [0, 1]
(`p_value_distribution_under_null`, a KS test in the test suite checks it).
So with alpha = 0.05, exactly 5% of null experiments are "significant". If you
see a pile of p-values just under 0.05 across a company's experiments, someone
is p-hacking.

## 3. Errors, alpha and power

|                | H0 true | H0 false |
|---|---|---|
| Reject H0 | Type I (false positive), prob alpha | correct, prob = power |
| Keep H0 | correct, prob 1 - alpha | Type II (false negative), prob beta |

- **alpha** (significance level, usually 0.05): the false-positive rate you
  accept, chosen **before** looking.
- **beta**: false-negative rate; **power** = 1 - beta (usually target 0.8).
- Power depends on effect size, noise (variance), n and alpha.

Simulated in notebook 03 with n = 100 per group, SD = 1:

```
true shift 0.0  -> rejection rate  ~5%   (type I error)
true shift 0.2  -> rejection rate ~29%   (power: mostly missed)
true shift 0.4  -> rejection rate ~80%   (power)
```

**Why low power is worse than it sounds**: when power is low, the experiments
that *do* reach significance are the ones where noise inflated the estimate.
Significant results from underpowered tests systematically **overestimate**
the effect (the "winner's curse", Type M error) and can even have the wrong
sign (Type S error). Combined with base rates (doc 02: most ideas do not work),
a large share of "significant" wins from low-powered tests can be false.

## 4. Choosing a test

| Question | Data | Test | Function |
|---|---|---|---|
| Means differ? | continuous | Welch t | `welch_ttest` |
| Means, equal var | continuous | Student t | `student_ttest` |
| Rates differ? | binary | 2-prop z | `two_proportion_ztest` |
| Categories related? | counts r x c | chi-square | `chi_square_independence` |
| Distribution shift? | ordinal/skewed | Mann-Whitney U | `mann_whitney` |
| Observed = expected? | counts | chi-square GoF | `experiment.srm_check` |

### t-tests

t = (mean_B - mean_A) / SE. **Welch's** version estimates each group's variance
separately and adjusts the degrees of freedom (Welch-Satterthwaite). Student's
pooled version assumes equal variances; when that is false and group sizes
differ, its type I error is wrong. **Default to Welch** - when variances are
equal you lose almost nothing.

Normality assumption: the t-test needs the **sampling distribution of the
mean** to be roughly normal, not the data. With thousands of users per arm the
CLT provides that even for revenue (doc 03). With small n and heavy tails, use
a bootstrap or a rank test.

A **paired** t-test applies when each unit is measured twice (before/after on
the same users); it tests the mean of within-unit differences and is far more
powerful because between-unit variation cancels.

### Two-proportion z-test and chi-square

For conversion: z = (pB - pA) / sqrt(p_pool (1 - p_pool)(1/nA + 1/nB)). The
**pooled** p is used for the test (under H0 both groups share one rate); the
**unpooled** SE is used for the CI. For a 2x2 table the chi-square statistic
(without continuity correction) equals z^2 exactly:

```
z = 3.384, z^2 = 11.453, chi2 = 11.453, p = 7.1e-04
```

Chi-square generalises to more categories (e.g., device x converted) and
requires expected counts of at least ~5 per cell; otherwise use Fisher's exact
test.

### Mann-Whitney U

A rank test: it asks whether a random treatment value tends to exceed a random
control value. Its effect size is P(B > A) + 0.5 P(B = A). It is robust to
outliers, but it does **not** test means or medians unless the two
distributions have the same shape. On revenue per user (~82% zeros) it mostly
tests "did more people buy", not "did revenue increase". For business
decisions about money you usually need the mean (revenue = mean x users), so
prefer a t-test on capped/CUPED revenue, with Mann-Whitney as a robustness
check.

## 5. Effect sizes: significance is not importance

Always report an effect size with a CI:

- Absolute difference (+1.56 pp) and relative lift (+9.0%).
- Cohen's d = difference / pooled SD (0.2 small, 0.5 medium, 0.8 large -
  conventions, not laws).
- Odds ratios (logistic regression, doc 07), Cramer's V (chi-square).

**Percent vs percentage points**: 17.40% -> 18.96% is +1.56 percentage points
(pp) or +9.0% relative. Mixing them up in a stakeholder memo is a credibility
killer.

## 6. Multiple testing

Test 20 true-null metrics at alpha = 0.05 and P(at least one false positive) =
1 - 0.95^20 = 64%. Every additional metric, segment, or peek is another ticket
in the false-positive lottery.

- **FWER** (family-wise error rate): probability of **any** false positive.
  - *Bonferroni*: multiply p-values by m. Simple, conservative.
  - *Holm*: step-down version; same guarantee, uniformly more powerful. Use it
    instead of Bonferroni.
- **FDR** (false discovery rate): expected **share** of false positives among
  discoveries.
  - *Benjamini-Hochberg*: sort p-values, compare p_(i) to (i/m) alpha. Much
    more power when screening many metrics.

Notebook 03 with 3 real effects among 20 tests:

```
discoveries at 0.05:  raw 4   bonferroni 1   holm 1   bh_fdr 3
```

Choose by the cost of errors: a ship decision on one primary metric needs no
correction (it is one pre-registered test); a dashboard of 50 secondary metrics
or 30 segments needs FDR control; a regulatory claim needs FWER. All three are
implemented by hand in `hypothesis.py` and checked against statsmodels.

## 7. Pitfalls that fool smart people

### p-hacking and the garden of forking paths

Trying analyses until one is significant: different metrics, date ranges,
outlier rules, segments, covariates. Each looks innocent; together they make
false positives near-certain. Defences: **pre-register** the primary metric,
alpha, MDE, duration and analysis plan (here: `ExperimentConfig` in
`config.py`, committed before the data exists), and label everything else
exploratory.

### Peeking (optional stopping)

Checking the p-value daily and stopping at the first p < 0.05.
`simulate_peeking` runs A/A tests (no true effect) with 10 interim looks:

```
false positives, one final look:  ~5%
false positives, stop at first p<0.05 over 10 looks: ~21-23%
```

The p-value random-walks; given enough looks it crosses any threshold.
Solutions: fix the sample size in advance, or use sequential methods designed
for continuous monitoring - group-sequential designs with alpha spending
(O'Brien-Fleming), mSPRT / always-valid p-values, or Bayesian designs with
explicit decision rules.

### Simpson's paradox

A trend in every subgroup reverses when groups are combined because group
sizes differ (doc 03 has a worked example). Present in any non-randomized
comparison; also inside experiments if you compare **post-treatment**
subgroups (e.g., "converted users in treatment spent less" - the treatment
changed who is in the subgroup).

### Correlation vs causation

Correlation can come from:

1. **Causation** X -> Y.
2. **Reverse causation** Y -> X (customers who buy more join the loyalty
   program, not only the other way round).
3. **Confounding** Z -> X and Z -> Y (loyalty -> coupon use and loyalty ->
   spend; `regression.coupon_confounding_demo`).
4. **Selection / collider bias**: conditioning on a common effect creates
   correlation (only analysing users who reached checkout).
5. **Chance**, especially after many comparisons.

Randomization breaks 2-4 by construction - the reason A/B tests are the gold
standard. Without it, you need causal designs: regression adjustment (only for
measured confounders), difference-in-differences, instrumental variables,
regression discontinuity, synthetic control.

### Regression to the mean

Extreme measurements are partly luck, so they move toward the average next
time. "The 10 worst-converting countries improved after we fixed their
landing page" - they would have improved anyway. Need a control group.

### Other traps

- **Survivorship bias**: analysing only users who stayed.
- **Novelty effects**: a new design gets extra clicks because it is new.
- **Unit of analysis mismatch**: randomizing users but testing sessions as if
  independent (inflates significance).
- **Ignoring practical significance**: p = 1e-20 for a 0.01 pp change on a
  billion users.

## 8. A test-picking checklist

1. What is the unit of randomization/independence? Analyse at that unit.
2. What is the metric type: binary, continuous, count, ratio, quantile?
3. Is the distribution heavy-tailed? Cap, transform, or bootstrap.
4. One metric decides, or many? Correct accordingly.
5. Fixed horizon or monitoring? Use a sequential method if monitoring.
6. Report: effect, CI, p-value, and the decision it supports.

## Check yourself

1. Define the p-value in one sentence without saying "probability H0 is true".
2. p = 0.20. Does that show the new checkout has no effect?
3. Why prefer Welch's t-test by default?
4. Why does peeking inflate false positives if each individual test is valid?
5. You test 30 segments and 2 are significant at 0.05. Exciting?
6. Holm vs Benjamini-Hochberg: what does each control?
7. Conversion went from 10% to 11%. State the change in pp and in %.
8. Why are significant results from underpowered experiments likely
   exaggerated?

**Answers**

1. The probability, computed assuming H0, of a statistic at least as extreme as
   the one observed.
2. No. It means the data are compatible with no effect, but also maybe with a
   meaningful effect; look at the CI and the power.
3. It is valid when variances differ and costs almost nothing when they are
   equal.
4. Each look is another chance to cross the threshold; the probability that a
   random walk crosses at least once over many looks is far larger than at a
   single fixed point.
5. No: 30 x 0.05 = 1.5 false positives expected by chance. Apply FDR or
   FWER correction and treat survivors as hypotheses to retest.
6. Holm controls the probability of any false positive (FWER); BH controls the
   expected proportion of false discoveries (FDR).
7. +1 pp absolute; +10% relative.
8. Only the runs where noise pushed the estimate far above the true effect
   cross the significance bar (winner's curse / Type M error).

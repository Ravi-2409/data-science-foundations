# 03 - Sampling, the Central Limit Theorem and Confidence Intervals

> Code: `src/shopstats/descriptive.py`. Tests: `tests/test_descriptive.py`.
> Notebook: `notebooks/02_inference_clt_and_confidence_intervals.ipynb`.

Every number you compute from data is an **estimate**. This doc explains how much
an estimate can be trusted, which is the question every interviewer is really
asking when they say "is that difference real?".

## 1. Population, sample, parameter, statistic

- **Population**: everything you want to talk about (all future checkout
  visitors).
- **Sample**: what you observed (27,891 users in July).
- **Parameter**: a fixed, unknown number describing the population (the true
  conversion rate of the new checkout). Usually written with Greek letters:
  mu, sigma, p.
- **Statistic / estimator**: a number computed from the sample to estimate the
  parameter (the observed conversion 18.96%).

An estimator has a **sampling distribution**: if you could repeat the
experiment many times, the statistic would vary. Its standard deviation is the
**standard error (SE)**. The SD describes the spread of the data; the SE
describes the spread of the estimate. Mixing them up is a classic interview
mistake.

```
data:      x1, x2, ..., xn        spread = SD (does NOT shrink with n)
estimate:  mean of the xs         spread = SE = SD / sqrt(n) (shrinks with n)
```

## 2. How samples go wrong: bias vs variance

**Sampling error** (variance) shrinks as n grows. **Bias** does not; more data
just gives you a more precise wrong answer. Common biases:

| Bias | Example | Fix |
|---|---|---|
| Selection | only logged-in users tracked | log at the edge |
| Survivorship | analysing only retained users | start from cohorts |
| Non-response | survey answered by fans | weight / follow up |
| Self-selection | feature users vs non-users | randomize |
| Time/seasonality | July is not December | run full cycles |

Data engineers create or prevent most of these. An event pipeline that drops
events from old app versions, or a bot filter applied to one experiment arm,
silently biases every downstream analysis.

Sampling designs: **simple random**, **stratified** (sample within groups -
e.g. per country - to guarantee coverage and reduce variance), **cluster**
(sample whole groups, e.g. stores - cheaper but less information per row),
**systematic** (every k-th row; dangerous if the data has a period k).
Hash-based sampling (`hash(user_id) % 100 < 10`) gives a stable 10% user
sample - the same trick experimentation platforms use for assignment.

## 3. The Central Limit Theorem (CLT)

> For independent observations with finite variance, the distribution of the
> sample mean approaches a normal distribution with mean mu and SD
> sigma / sqrt(n) as n grows - whatever the shape of the original data.

This is why we can put a normal-based confidence interval around a mean of
wildly skewed order values, and why A/B tests on revenue work at all.

Demonstration (`clt_table(order_values)`, notebook 02):

```
   n   observed_se  theoretical_se  skew_of_means
   2        132.3          153.7          16.2
  10         60.2           68.8           8.5
  30         38.6           39.7           5.0
 100         21.3           21.7           2.7
 500          9.7            9.7           1.3
```

Read it like this:

- The SE follows sigma / sqrt(n) (columns 2 and 3 converge; at small n the
  observed SE is noisy because the tail is rarely sampled).
- The skew of the sample means shrinks toward 0, i.e. toward a normal shape.
- **"n = 30 is enough" is a myth for heavy tails.** At n = 30 the means of our
  order values are still strongly skewed (5.0). The required n depends on how
  heavy the tail is. In A/B tests with tens of thousands of users per arm the
  CLT is safe for means; for p99 latency or tiny segments it may not be.

```
 population (skewed)        means of n=5           means of n=200
 |#                         |  ##                  |      ##
 |##                        | ####                 |     ####
 |####                      |######                |    ######
 |########______            |########__            |  ##########
 +--------------->          +---------->           +------------>
```

The CLT does **not** apply to the median or p95 in the same simple form, and
not at all to dependent data unless you account for the dependence. That is
when the bootstrap (section 6) shines.

## 4. Confidence intervals: the idea

A 95% **confidence interval (CI)** is a range produced by a procedure that, if
the study were repeated many times, would contain the true parameter 95% of
the time.

The correct interpretation is about the **procedure**, not about one interval:
"95% of intervals built this way contain the truth". A specific computed
interval either contains it or not. Saying "there is a 95% probability the true
lift is in [0.66, 2.47] pp" is the Bayesian *credible interval* reading - not
strictly correct for a frequentist CI, though with flat priors the numbers
often agree. In interviews, give the correct version, then the practical one:
"the data are consistent with a true lift anywhere from about 0.7 to 2.5
points".

General shape:

```
estimate  +/-  critical value  x  standard error
   |              |                    |
 xbar       1.96 (z) or t_{n-1}     s / sqrt(n)
```

Width is driven by three things: confidence level (99% is wider), the data's
variability, and n (width ~ 1 / sqrt(n)).

## 5. The intervals in this repo

**Mean, t-interval** (`mean_ci`): xbar +/- t_{n-1, 0.975} x s / sqrt(n). Use t
instead of z because s is estimated; for large n they coincide.

```
order value mean: 129.3 [126.6, 132.1]
```

**Proportion, Wald vs Wilson** (`proportion_ci`):

- Wald: p +/- 1.96 sqrt(p(1-p)/n). Breaks down when n is small or p near
  0 or 1 (it can even go below 0).
- Wilson: inverts the score test; recommended default.

Coverage by simulation for a rare event (p = 0.02, n = 60), from
`tests/test_descriptive.py::test_wilson_beats_wald_for_rare_events`:

```
Wald   coverage ~ 0.70   (promised 0.95!)
Wilson coverage ~ 0.97
```

For conversion at 17% with 14,000 users both agree to many decimals - but
segment-level metrics (a small country, a rare event like returns) are exactly
where Wald fails.

**Difference of proportions** (the A/B primary metric,
`hypothesis.two_proportion_ztest`):

```
SE = sqrt(pA(1-pA)/nA + pB(1-pB)/nB)
CI = (pB - pA) +/- 1.96 x SE
memo: +1.56 pp, 95% CI [+0.66, +2.47] pp
```

**Ratio / relative lift** (`experiment.relative_change_ci`): delta method,
because the relative lift divides by a random control mean (doc 05).

## 6. The bootstrap

When no formula exists (median, p95, a trimmed mean, a ratio of medians), use
the **bootstrap** (Efron, 1979):

1. Treat the sample as a stand-in for the population.
2. Draw B resamples of size n **with replacement**.
3. Compute the statistic on each resample.
4. The spread of those B values approximates the sampling distribution; the
   2.5th and 97.5th percentiles give a **percentile CI**.

```python
ci = bootstrap_ci(order_values, np.median, n_boot=2000)
# median 91.39 [90.25, 92.39]
```

Practical notes:

- B = 1,000-10,000 for CIs; more for extreme percentiles.
- **Resample the independent unit.** Sessions of one user are correlated, so
  resample users and take all their sessions (a *cluster bootstrap*,
  `experiment.cluster_bootstrap_quantile_diff`). Resampling sessions would
  understate the uncertainty.
- The percentile bootstrap can undercover for small n and skewed statistics;
  BCa (bias-corrected and accelerated) or studentized bootstraps fix this.
- It fails for statistics at the edge of the support (the max) and for very
  small samples.
- At warehouse scale, the **Poisson bootstrap** (each row gets a
  Poisson(1) weight) parallelises without materialising resamples - a
  data-engineering-friendly trick.

## 7. Checking that "95%" is really 95%

`descriptive.ci_coverage(make_interval, true_value)` simulates thousands of
datasets from a known truth and counts how often the interval contains it. The
test suite asserts coverage between 93% and 97% for the t-interval on normal
data and on skewed exponential data with n = 200, Wilson's good coverage, and
reasonable bootstrap coverage. This is how you test statistical code: not "does
it return a number", but "does the number have the property it claims".

## 8. Precision, sample size and the square-root law

To estimate a conversion rate around 17% within +/- 0.5 pp (95%):

```
n = 1.96^2 x p(1-p) / margin^2 = 3.8416 x 0.1411 / 0.000025 ~= 21,700 users
```

Halving the margin costs 4x the users. This square-root law is the economic
reality behind experiment duration, and the reason variance-reduction methods
like CUPED are worth real money: a 10% variance reduction equals ~11% more
traffic (memo, section 5).

## 9. Simpson's paradox: when the sample is a mixture

`descriptive.simpsons_paradox_example()`:

```
device   design  sessions  conversion
desktop  old       8,000     12.0%
desktop  new       2,000     13.0%
mobile   old       2,000      5.0%
mobile   new       8,000      6.0%
pooled   old      10,000     10.6%
pooled   new      10,000      7.4%
```

The new design wins on every device yet loses overall, because it was rolled
out mostly to mobile traffic, which converts worse. Pooled estimates from
non-randomized data mix the effect you care about with differences in
composition. Randomization makes composition equal in expectation, which is
why A/B tests are immune (in expectation) - and why observational analyses must
adjust (doc 07).

## Common pitfalls

- Confusing SD and SE; reporting +/- SD as if it were uncertainty of a mean.
- Saying "95% probability the parameter is in this interval".
- Comparing two CIs by overlap: two 95% CIs can overlap while the difference is
  still significant. Build a CI for the **difference**.
- Bootstrapping the wrong unit (sessions instead of users).
- Trusting "n >= 30" with heavy-tailed data.

## Check yourself

1. What is the difference between the SD of order values and the SE of mean
   order value? Which one shrinks with more data?
2. Interpret a 95% CI of [+0.66, +2.47] pp for a conversion lift correctly.
3. Why does the Wald interval misbehave for p = 0.02 and n = 60?
4. You need a CI for p95 page load. What do you do, and what is the unit you
   resample?
5. Two arms have 95% CIs [10, 14] and [13, 17]. Can you conclude the
   difference is not significant?
6. You want to halve the CI width of a metric. How much longer must the test
   run, all else equal?

**Answers**

1. SD measures variability between orders and does not shrink; SE = SD/sqrt(n)
   measures uncertainty of the mean and shrinks with n.
2. The procedure captures the true lift 95% of the time; the data are
   consistent with true lifts from about 0.7 to 2.5 percentage points, all
   positive.
3. The normal approximation to the binomial is poor when np is tiny (~1.2);
   the interval is centred at the wrong place and often too narrow.
4. A bootstrap (cluster bootstrap if multiple sessions per user), resampling
   users, computing p95 over their sessions each time.
5. No. Overlapping individual CIs do not imply a non-significant difference;
   compute the CI of the difference (here roughly [0.2, 5.8] if each SE is ~1).
6. About 4x as long (width ~ 1/sqrt(n)), assuming traffic is constant.

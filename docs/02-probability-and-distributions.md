# 02 - Probability Basics and Common Distributions

> Code: `src/shopstats/synth.py` (every distribution below is used to generate the
> data), `src/shopstats/descriptive.py`.

Statistics is probability run backwards. Probability says "given how the world
works, what data will I see?"; statistics says "given the data I saw, what can I
say about how the world works?". You cannot do the second without the first.

## 1. Events and the rules of probability

A **probability** is a number in [0, 1] attached to an **event**. Three rules
carry almost everything:

- **Complement**: P(not A) = 1 - P(A).
- **Addition**: P(A or B) = P(A) + P(B) - P(A and B).
- **Multiplication**: P(A and B) = P(A) x P(B | A).

`P(B | A)` is a **conditional probability**: the probability of B among the
cases where A happened. Two events are **independent** when P(B | A) = P(B):
knowing A tells you nothing about B.

Worked example from our funnel (sessions in the control group):

```
P(view product)                    = 0.82
P(add to cart | viewed)            = 0.26
P(begin checkout | cart)           = 0.62
P(purchase | checkout)             = 0.50
P(purchase) = 0.82 x 0.26 x 0.62 x 0.50 ~= 0.066   (session conversion ~6.7%)
```

A funnel is a chain of conditional probabilities. This is why an improvement of
10% at one step becomes ~10% at the end - but only for sessions that reach that
step (doc 05, "dilution").

### The "at least one" trick

P(at least one success in m independent tries) = 1 - (1 - p)^m. This explains
two things in this repo:

- A user with several sessions converts more often than one session suggests.
- Testing 20 true-null metrics at alpha = 0.05 gives
  1 - 0.95^20 = 64% chance of at least one false positive
  (`hypothesis.family_wise_error(20)`).

## 2. Bayes' theorem and base rates

```
P(A | B) = P(B | A) x P(A) / P(B)
```

Example: a fraud model flags 95% of bots (sensitivity) and wrongly flags 2% of
humans. Bots are 0.1% of users. If a user is flagged, how likely is it a bot?

```
P(flag)       = 0.95 x 0.001 + 0.02 x 0.999 = 0.02093
P(bot | flag) = 0.95 x 0.001 / 0.02093      ~= 0.045
```

Only 4.5% of flagged users are bots. Ignoring the **base rate** is one of the
most common reasoning errors; it is also why precision collapses on rare
classes in ML (doc 08) and why most "significant" results from low-powered
tests can be false (doc 04).

## 3. Random variables, expectation and variance

A **random variable** maps outcomes to numbers (order value, number of
sessions). It has:

- **Expectation** E[X]: the long-run average.
- **Variance** Var(X) = E[(X - E[X])^2]: the spread.

Rules you will use constantly:

- E[aX + b] = a E[X] + b; Var(aX + b) = a^2 Var(X).
- E[X + Y] = E[X] + E[Y] always.
- Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y). For independent X, Y the
  covariance is 0. For a **difference** of independent group means,
  Var(mean_B - mean_A) = Var(mean_A) + Var(mean_B): variances add even when you
  subtract. This one line is the core of every A/B test standard error.
- Var(mean of n iid values) = sigma^2 / n, so SE = sigma / sqrt(n). Halving
  the noise needs **four times** the data.

CUPED (doc 05) is also just this algebra: Y - theta X has variance
Var(Y) + theta^2 Var(X) - 2 theta Cov(X, Y), minimised at
theta = Cov(X, Y) / Var(X), where it equals Var(Y)(1 - rho^2).

## 4. Discrete distributions

| Distribution | Models | Mean | Variance |
|---|---|---|---|
| Bernoulli(p) | one yes/no | p | p(1-p) |
| Binomial(n, p) | successes in n tries | np | np(1-p) |
| Poisson(lambda) | counts in an interval | lambda | lambda |
| Geometric(p) | tries until 1st success | 1/p | (1-p)/p^2 |

- **Bernoulli**: "did this user convert?" The variance p(1-p) is largest at
  p = 0.5. That is why a conversion test at 17% needs a specific sample size
  (doc 05) and why the SE of a proportion is sqrt(p(1-p)/n).
- **Binomial**: number of converters among n users. The basis of the
  two-proportion z-test and of the SRM check (is 13,819 vs 14,072 a plausible
  Binomial(27,891, 0.5) outcome?).
- **Poisson**: arrivals per unit time. The generator draws extra sessions per
  active week and items per order from Poisson distributions
  (`rng.poisson` in `synth.py`). Real counts are usually **over-dispersed**
  (variance > mean) because people differ - modelled by mixing Poissons with
  different rates (negative binomial). Our users have individual engagement
  levels, which creates exactly this over-dispersion.
- **Geometric**: number of sessions until a first purchase; memoryless.

## 5. Continuous distributions

| Distribution | Shape | Typical use |
|---|---|---|
| Uniform(a, b) | flat | random hashing, p-values under H0 |
| Normal(mu, sigma) | symmetric bell | sums/means (CLT), errors |
| Lognormal | right-skewed | money, sizes, latency |
| Exponential(rate) | decaying | waiting times |
| Student's t(df) | normal, fat tails | small-sample means |
| Chi-square(df) | right-skewed | sums of squared z's |

- **Normal**: 68% within 1 SD, 95% within 1.96 SD, 99.7% within 3 SD. Its
  importance comes from the CLT (doc 03): sums and means of many independent
  things are approximately normal, whatever the original shape.
- **Lognormal**: X is lognormal if log(X) is normal. It arises from
  multiplicative effects (price x quantity x discount). Order values here are
  generated as lognormal baskets; the log transform in doc 01 works because of
  this. Mean = exp(mu + sigma^2/2) > median = exp(mu).
- **Exponential**: time between events in a Poisson process; the generator uses
  it for gaps between funnel events.
- **t distribution**: what you get when you standardise a mean with an
  *estimated* SD. Heavier tails than the normal for small df; converges to the
  normal (df > ~30 it is close). This is why the t-test exists.
- **Chi-square**: the distribution of a sum of squared standard normals. The
  chi-square test statistic for a 2x2 table equals z^2 of the two-proportion
  test (verified in `tests/test_hypothesis.py`).
- **Uniform**: hash-based assignment maps users to buckets 0..9999 uniformly
  (`synth.hash_bucket`); and under a true null hypothesis p-values are
  Uniform(0, 1) (`hypothesis.p_value_distribution_under_null`).

### Heavy tails

A **heavy-tailed** distribution produces extreme values far more often than a
normal one. Revenue per user is the textbook case: most users spend 0, a few
spend hundreds, a handful thousands. Consequences:

- The sample mean converges slowly, and one observation can move it.
- t-tests are still valid with large n (CLT), but have low power.
- Fixes: capping/winsorizing, log transforms, CUPED, rank tests (which
  change the question), or bootstrap CIs.

## 6. The Law of Large Numbers

As n grows, the sample mean converges to the true mean. Note what it does
**not** say: it says nothing about short runs "balancing out" (the gambler's
fallacy), and it says nothing about the *shape* of the sampling distribution -
that is the CLT's job.

## 7. Joint behaviour: covariance and dependence

**Covariance** measures how two variables move together; correlation is
covariance rescaled to [-1, 1]. Zero correlation does not imply independence
(Y = X^2 with symmetric X has zero correlation but total dependence).

Dependence that matters in practice:

- **Clustering**: sessions of the same user are correlated (heavy users have
  many slow or fast sessions). Treating sessions as independent understates
  standard errors. The p95 latency guardrail therefore bootstraps **users**,
  not sessions (`experiment.cluster_bootstrap_quantile_diff`).
- **Time correlation**: today's metric resembles yesterday's.
- **Ratio metrics**: AOV = revenue / orders, both random; the delta method
  (doc 05) handles their covariance.

## 8. Simulation: the data scientist's calculator

When the maths is hard, simulate. This repo verifies almost every statistical
claim by simulation:

- CI coverage (`descriptive.ci_coverage`),
- type I error and power (`hypothesis.simulate_rejection_rate`),
- the cost of peeking (`hypothesis.simulate_peeking`),
- power formula vs reality (`tests/test_experiment.py`).

Recipe: (1) write down a generative model you believe; (2) simulate many
datasets; (3) run your procedure on each; (4) count how often it does what you
claim. If you cannot simulate it, you probably do not understand it yet.

## Common pitfalls

- Treating dependent observations (sessions, page views) as independent.
- Assuming normality for revenue at small n.
- Base-rate neglect when interpreting classifiers or "significant" results.
- Confusing P(A | B) with P(B | A) ("the probability of this data given H0" is
  not "the probability H0 is true").

## Check yourself

1. Each of 5 independent sessions converts with p = 0.07. Probability the user
   converts at least once?
2. Why is the variance of a difference of two independent means the SUM of
   their variances?
3. A metric has mean 129 and median 91. Which distribution family is a good
   first guess, and what transform helps?
4. Why do clustered observations make naive standard errors too small?
5. A test flags 95% of bad rows with a 2% false alarm rate; 0.1% of rows are
   bad. What share of flagged rows are bad?
6. How much more data do you need to halve a standard error?

**Answers**

1. 1 - 0.93^5 ~= 0.30.
2. Var(B - A) = Var(B) + Var(-A) = Var(B) + (-1)^2 Var(A), with zero
   covariance under independence.
3. Lognormal-like (right-skewed, multiplicative); analyse log(x).
4. Correlated observations carry less independent information than their count
   suggests; the effective sample size is smaller than n.
5. About 4.5% (Bayes with a low base rate).
6. Four times as much (SE scales with 1 / sqrt(n)).

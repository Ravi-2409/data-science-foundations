# 05 - Experimentation Design and A/B Testing End to End

> Code: `src/shopstats/experiment.py`, `src/shopstats/metrics.py`,
> `src/shopstats/report.py`, `src/shopstats/config.py` (the pre-registration).
> Output: `reports/ab_test_decision_memo.md`. Notebook: `notebooks/04_ab_test_end_to_end.ipynb`.

## 1. Why experiments

Observational data answer "what happened together"; experiments answer "what
happens if we change X". Randomly assigning users to control (old checkout) or
treatment (one-page checkout) makes the two groups identical **in expectation**
on everything - device, loyalty, intent, mood - measured or not. Any
systematic difference in outcomes must then come from the change (or chance,
which statistics quantifies). That is the only reason the A/B memo can say
"the new checkout **caused** +1.56 pp conversion".

## 2. The lifecycle

```
 1. hypothesis        "one-page checkout reduces drop-off at checkout"
 2. design            unit, metrics, MDE, alpha, power, duration   (config.py)
 3. implementation    assignment service + exposure logging          (synth.py)
 4. QA / A/A test     platform health, no SRM, ~5% false positives
 5. run               fixed horizon (4 weeks), no peeking
 6. trust checks      SRM, balance, data quality                     (experiment.py)
 7. analysis          primary, secondary, CUPED, guardrails, segments
 8. decision memo     ship / don't / extend, with caveats            (report.py)
 9. post-launch       holdout, long-term monitoring
```

## 3. Design decisions

### Hypothesis and metrics

Write it as: *"Because users abandon a 3-step checkout, a one-page checkout will
increase the share of users who purchase, without lowering order value or
slowing the page."* That sentence names the **primary metric** (conversion),
two **guardrails** (AOV, page load) and a mechanism the funnel can confirm
(the begin_checkout -> purchase step).

Pre-registered in `ExperimentConfig`:

| Item | Value |
|---|---|
| Primary metric | user conversion during test |
| Secondary | revenue/user, orders/user |
| Guardrails | AOV, return rate, p95 page load |
| alpha / power / MDE | 0.05 / 0.80 / 1.5 pp |

### Randomization unit

Options: user, session, page view, device, cluster (city, store). Rules:

- The unit should match how the treatment is experienced. A checkout redesign
  must be consistent across a user's visits -> **user**.
- Session-level randomization gives more units (more power) but users see both
  variants (contamination, learning effects).
- Analyse at the randomization unit. Analysing sessions while randomizing users
  treats correlated sessions as independent and overstates significance.

### Assignment: deterministic hashing

```python
bucket = int(md5(f"{experiment_id}:{user_id}").hexdigest()[:8], 16) % 10_000
variant = "treatment" if bucket < 5_000 else "control"
```

(`synth.hash_bucket` / `assign_variant`.) Properties: stateless (no lookup
table), stable (same user -> same variant), salted per experiment so
assignments are independent across experiments (tested in
`tests/test_generator.py`), and ramp-able (move the threshold from 100 to
5,000 buckets to ramp 1% -> 50%).

### Exposure and triggering

**Assignment** says which variant a user would see; **exposure** logs that
they actually reached the changed surface. Here users are assigned (and
logged) at their first session in the window. Many never reach checkout, so
the measured effect is **diluted**:

```
effect on checkout visitors:   ~ +10% relative on checkout -> purchase
effect on all assigned users:  +9.0% relative conversion, but noisier
```

A **triggered analysis** that only includes users who reached checkout
(logged at render time of the checkout page, in BOTH arms - counterfactual
logging in control) has much higher power. The trigger condition must be
identical in both arms, or you create selection bias.

### Sample size and power

For a binary metric (`sample_size_two_proportions`):

```
n per group = ( z_{1-a/2} sqrt(2 pbar qbar) + z_{1-b} sqrt(p1 q1 + p2 q2) )^2
              / (p2 - p1)^2

p1 = 0.17, p2 = 0.185, alpha = 0.05, power = 0.8  ->  10,185 users per group
```

Sanity anchor (tested): 10% -> 12% needs **3,841** per group. For means:
n = 2 (z_a + z_b)^2 sigma^2 / delta^2, i.e. ~16 sigma^2 / delta^2 per group
for alpha 0.05 and 80% power.

Intuition: n grows with variance and with 1 / MDE^2. Halving the MDE needs 4x
the users. Choosing the MDE is a **business** decision: the smallest lift worth
the cost of building and maintaining the feature, not the lift you hope for.

**Duration** = required users / eligible users per day, rounded up to **whole
weeks** (weekday/weekend behaviour differs) and at least one full business
cycle. Here: 4 weeks. Stopping early when it "looks significant" is peeking
(doc 04).

What was achieved: 13,819 / 14,072 users -> 90% power at the MDE; smallest
detectable lift at 80% power = 1.27 pp.

## 4. Trust before results

### Sample ratio mismatch (SRM)

If you designed 50/50 and observe 13,819 vs 14,072, is that chance? A
chi-square goodness-of-fit test (`srm_check`) gives p = 0.13: fine. SRM alarms
use a strict threshold (p < 0.001) because the check runs on every experiment.

Typical SRM causes (all data-engineering problems):

- Bot filtering or deduplication applied to one arm only.
- The treatment page crashes or redirects, losing logging for some users.
- Assignment logged after a step that the treatment changes.
- Caching serving stale variants; client-side assignment with ad blockers.
- Different data freshness / late-arriving events by arm.

**When SRM fires, do not analyse - debug.** Groups are no longer comparable and
no statistical fix is reliable.

### A/A tests and balance

An **A/A test** (both arms identical) validates the whole platform: SRM should
not fire and ~5% of metrics should be "significant". Balance checks compare
pre-experiment covariates between arms:

```
covariate          control  treatment  p      p_holm
pre_revenue         45.46     44.90    0.82   1.00
pre_sessions         5.13      5.08    0.44   1.00
is_loyalty_member    0.271     0.271   0.99   1.00
tenure_days         77.8      76.4     0.027  0.11
```

One raw p-value below 0.05 among four checks is expected by chance (that is
what alpha means); after Holm correction nothing is flagged. Do not "fix"
chance imbalances by re-randomizing after looking; CUPED/regression adjustment
handles them.

## 5. Analysis

### Primary metric

`metrics.experiment_user_table` builds one row per assigned user, **including
non-buyers** (a LEFT JOIN from assignments; dropping zero rows is a classic
bug). Then a two-proportion z-test:

```
control 17.40%  treatment 18.96%  diff +1.56 pp  95% CI [+0.66, +2.47] pp
relative +9.0%  z = 3.38  p = 0.0007
```

### Variance reduction with CUPED

CUPED (Controlled-experiment Using Pre-Experiment Data, Deng et al. 2013):

```
Y_cuped = Y - theta (X - mean(X)),   theta = cov(Y, X) / var(X)
Var(Y_cuped) = Var(Y) (1 - rho^2)
```

X is a covariate measured **before** assignment (here: the user's revenue or
orders in the 56 days before the test), so it cannot be affected by the
treatment and the expected difference is unchanged; only noise is removed.
theta is estimated on both arms pooled.

```
revenue/user (capped p99.9): rho = 0.32 -> variance -10.0%, SE 1.077 -> 1.022
conversion (X = pre orders): rho = 0.26 -> variance  -6.8%
```

A 10% variance reduction is equivalent to ~11% more traffic, for free. Gains
depend on how predictive the past is: mature products with stable users see
30-50%; new users have no history (covariate = 0), which limits the gain here
because many users signed up recently. CUPED is the single-covariate special
case of **regression adjustment** (ANCOVA): `revenue ~ treatment +
pre_revenue` in `regression.regression_adjusted_ate` gives the same idea with
statsmodels. Multiple covariates and ML predictions (CUPAC) extend it.

Tests prove the properties: variance falls by rho^2, theta equals the OLS
slope, the estimate is unbiased across simulated experiments, and a useless
covariate changes nothing (`tests/test_experiment.py`).

### Heavy tails: capping

Raw revenue per user has a few bulk orders; one 5,000 order moves an arm's
mean by ~0.36. The pre-registered metric caps revenue at p99.9 (computed on
both arms pooled). Capping trades a little bias for a lot of variance; decide
the cap **before** seeing results.

### Ratio metrics and the delta method

AOV = total revenue / total orders. The randomization unit is the user, but
orders are the denominator; one user can place several correlated orders. A
naive per-order t-test pretends orders are independent and understates the SE.
The **delta method** linearises the ratio of two user-level means:

```
R = mean(Y) / mean(X)
Var(R) ~= ( var(Y) - 2 R cov(X, Y) + R^2 var(X) ) / ( n mean(X)^2 )
```

`experiment.ratio_metric` implements it; a test checks it against a bootstrap.
`relative_change_ci` applies the delta method again for "% change" CIs.

### Quantile metrics: cluster bootstrap

p95 page load per variant: resample **users** with replacement, recompute the
session-level p95 with user multiplicities as weights, repeat 400 times
(`cluster_bootstrap_quantile_diff`). Result: +3.2% [+2.1%, +4.3%] - a real,
detected slowdown that is within the 10% tolerance.

## 6. Guardrails

A guardrail is a metric that must not get meaningfully worse. Each has a bad
direction and a tolerance. Status from the CI of the relative change
(`_guardrail`):

```
pass          whole CI on the good side of the tolerance  (non-inferiority shown)
fail          whole CI beyond the tolerance               (harm certain)
harm_detected CI excludes 0 on the bad side, crosses tol  (escalate)
underpowered  CI contains 0 and the tolerance             (can't rule harm out)
```

This run: AOV +7.5% [-0.2%, +15.2%] pass; return rate -9.3% [-24.7%, +6.1%]
pass; p95 load +3.2% [+2.1%, +4.3%] pass. Note that "significant" is not the
criterion: page load is significantly worse, yet acceptable by design.
Rare ratio metrics (returns) are frequently **underpowered**; the honest
response is post-launch monitoring with a holdout, not pretending the test
proved safety.

## 7. Decision rule (pre-registered)

`experiment.decide` applies, in order:

1. SRM -> do not decide, debug.
2. Primary not significant -> do not ship (no detectable effect).
3. Primary significantly worse -> do not ship.
4. Any guardrail **fail** -> do not ship.
5. Any **harm_detected** -> escalate (a human trade-off).
6. Any **underpowered** -> ship with post-launch monitoring.
7. Otherwise -> **SHIP**.

This run: **SHIP**.

## 8. Segments and heterogeneous effects

```
device=desktop   +1.13 pp  p_holm 0.32
device=mobile    +1.93 pp  p_holm 0.004
device=tablet    +0.72 pp  p_holm 0.66
```

Tempting story: "it only works on mobile". Reality: segment CIs are wide, three
tests were run, and the desktop effect is not significantly different from the
mobile effect (a difference-of-differences test, not two separate p-values, is
needed for that). Segment cuts are hypotheses for follow-up experiments.

## 9. Threats to validity

- **Novelty / primacy**: users click new things (novelty) or resist change
  (primacy). Plot the daily treatment effect; keep a long-term holdout.
- **Interference / network effects (SUTVA violations)**: in marketplaces or
  social products, treated users affect control users (shared inventory,
  messages). Use cluster or switchback randomization.
- **Seasonality / external validity**: July shoppers differ from Black Friday
  shoppers.
- **Carry-over**: users previously exposed to a related test.
- **Instrumentation changes**: treatment logs events differently (a new page
  fires `purchase` twice). Data contracts and event QA prevent this.
- **Multiple concurrent experiments**: usually fine thanks to independent hash
  salts (effects average out), but interacting changes on the same surface need
  mutual exclusion layers.

## 10. Beyond the fixed-horizon test

- **Sequential testing** (alpha spending, mSPRT, always-valid CIs) when you must
  monitor continuously.
- **Bayesian A/B testing**: posterior P(treatment > control), expected loss;
  intuitive outputs but still sensitive to peeking-like behaviour if decision
  rules are not fixed.
- **Multi-armed bandits**: shift traffic to winners while learning; optimise
  reward during the test but give weaker inference.
- **Quasi-experiments** when randomization is impossible: diff-in-diff,
  synthetic control, regression discontinuity.

## 11. The decision memo

Generated from code (`report.render_memo`), so numbers cannot drift. Structure:
decision first; headline table; trust checks (SRM, balance); power; secondary
metrics and CUPED; guardrails; segments with a warning; caveats; metric
definitions. Read `reports/ab_test_decision_memo.md` now - it is the artifact a
product manager actually sees.

## Common pitfalls (checklist)

- Analysing a unit different from the randomization unit.
- Dropping users with zero activity from the denominator.
- Choosing metrics, caps or segments after seeing results.
- Stopping when significant.
- Ignoring SRM because "the result looks plausible".
- Reporting relative lift without the baseline or the CI.
- Calling a non-significant guardrail "safe" without checking its CI width.

## Check yourself

1. Why is the user, not the session, the randomization unit for a checkout
   redesign?
2. The design needs 10,185 users per group; you have 5,000 per week per group.
   How long do you run?
3. 50/50 design, observed 51,000 vs 49,000. What do you do?
4. Why must the CUPED covariate be measured before assignment?
5. Why can't you compute the SE of AOV with a per-order t-test?
6. Page load is significantly slower (+3.2%), yet the guardrail passes. Explain.
7. Mobile shows a significant lift, desktop does not. Conclude "desktop users
   don't benefit"?
8. What is dilution and how does triggered analysis help?

**Answers**

1. Users experience the checkout across visits; session randomization would
   mix variants per user and violate independence between "units".
2. 10,185 / 5,000 = 2.04 weeks -> run 3 full weeks (whole weeks, covers cycles);
   or longer if you want a business-cycle buffer.
3. SRM (chi-square p ~ 2.5e-10). Stop the analysis; find the cause (logging,
   filtering, redirects) before trusting any metric.
4. Otherwise the treatment could change the covariate, and adjusting for it
   would remove part of the true effect or introduce bias.
5. Orders are clustered within users (the randomization unit); per-order
   independence is false, so the SE is too small. Use the delta method or a
   user-level bootstrap.
6. The criterion is non-inferiority: the whole CI (+2.1% to +4.3%) is below the
   10% tolerance agreed before the test.
7. No. Segment estimates are noisy, there are multiple comparisons, and the
   difference between segments was not tested. Treat as a hypothesis.
8. Including users who never reached the changed surface adds noise but no
   effect; restricting both arms to users who triggered the surface (with
   counterfactual logging in control) increases power without bias.

# Interview Prep: Data Science Foundations for a Data Engineer

This guide is for a data engineer (~4 years) who must speak confidently about
statistics, experimentation and ML basics - and connect them to the systems a
DE builds. Numbers quoted come from this repo's deterministic run (seed 42);
re-run `make run` and read `reports/ab_test_decision_memo.md` before the
interview so they are fresh.

---

## 1. Two-minute walkthrough (say it aloud)

> "This project is a data-science foundations portfolio built around a fictional
> online store that A/B tested a one-page checkout. I wrote a deterministic
> generator for users, sessions, funnel events, orders and experiment
> assignments, and I deliberately planted the problems real data has: a small
> true treatment effect, a confounder, bots, bulk-order outliers, duplicates
> from at-least-once delivery and three kinds of missingness.
>
> On top of that I built a tested Python package. It cleans the data with
> documented rules, then runs the experiment the way a mature platform would:
> power analysis before the test, a sample-ratio-mismatch check, covariate
> balance, a two-proportion z-test on user conversion, CUPED variance reduction
> with pre-period data, delta-method CIs for ratio guardrails like average
> order value, and a cluster bootstrap for p95 latency. A pre-registered
> decision rule produces a decision memo automatically: conversion went from
> 17.4% to 19.0%, plus 1.56 points with a CI of 0.66 to 2.47, all guardrails
> passed, so the recommendation is ship.
>
> Around that I added regression - including a confounding example where
> adjusting for loyalty changes the coupon effect from minus 4 to minus 13
> percent - a leakage-safe conversion classifier, k-means customer
> segmentation on RFM features, and DuckDB SQL for cohorts, funnels and
> percentiles. The SQL metric table is parity-tested against the Python one,
> which is the data-engineering point of the project: one metric, one
> definition, verified."

---

## 2. Ten-minute deep dive (with whiteboard cues)

**[0:00 - 1:00] Context.** "The question is whether a one-page checkout raises
purchases without hurting order value, returns or speed. I treat it like a
production readout, not a notebook exercise."

**[1:00 - 2:30] Draw the architecture.**

```
generator (seeded) -> raw CSV (bronze)
                          |
          cleaning.py / sql/00_staging.sql (silver)
          dedup, bots, nulls, outlier flags, audit log
                          |
          metrics.py  ==  sql/04_experiment_user_metrics.sql (gold)
          one row per assigned user, exposure-aware windows
                          |
   experiment.py: power, SRM, balance, z-test, CUPED, delta method,
                  cluster bootstrap, guardrails, decision rule
                          |
                report.py -> ab_test_decision_memo.md
   side tracks: regression.py, ml.py, sql/01-06, notebooks/
```

**[2:30 - 4:00] Data flow and key DE decisions.**

- Assignment is md5(experiment_id:user_id) mod 10,000: stateless, stable,
  salted per experiment.
- Users are assigned at first session in the window; outcomes count only after
  `assigned_at`; pre-period covariates come from 56 days before start.
- The user table starts from assignments with a LEFT JOIN, so non-buyers stay
  in the denominator.
- SQL and Python metric definitions are tested for equality per user.

**[4:00 - 6:30] Statistics.** "Before the test: baseline 17%, MDE 1.5 points,
alpha 0.05, power 80% gives 10,185 users per arm. We got ~13,800-14,000, so 90%
power. Trust first: SRM chi-square p = 0.13; balance checks with Holm
correction - one raw p of 0.027 on tenure is expected with four checks.
Primary: z-test, +1.56 pp, CI [0.66, 2.47], p = 0.0007. CUPED with pre-period
revenue cut variance 10% - worth 11% more traffic. AOV and return rate are
ratio metrics so I use the delta method at user level; p95 page load uses a
user-level cluster bootstrap: +3.2%, significant but within the 10%
tolerance, so it passes as a non-inferiority check."

**[6:30 - 8:00] Failures handled.** "Bots would distort sessions and dilute
conversion - removed by a log-scale IQR fence applied to both arms before
counting. Duplicated orders would double revenue - deduped on order_id with
QUALIFY. Bulk orders would dominate revenue per user - the revenue metric is
capped at p99.9, chosen in advance. Missing order values are MCAR and kept as
orders but excluded from value metrics. If SRM fires, the decision rule refuses
to decide."

**[8:00 - 10:00] At scale.** "With a billion events I would not move rows into
Python. I'd build a user-by-day aggregate in the warehouse, compute per-arm
sufficient statistics - n, sums, sums of squares, cross-products with the CUPED
covariate - and feed those to the stats engine. Percentiles via mergeable
sketches. Exposure logging as a shared SDK path with counterfactual logging for
triggered analysis, SRM and data-quality checks as pipeline gates, and
sequential testing if product wants to monitor daily."

---

## 3. Design decisions and trade-offs

| Decision | Choice | Alternative | When alternative wins |
|---|---|---|---|
| Unit | user | session | stateless UI tweaks, need power |
| Primary | conversion | revenue/user | long tests, low-variance revenue |
| Test | 2-prop z | logistic reg. | need covariates in one model |
| Variance red. | CUPED (1 cov.) | regression / CUPAC | many good covariates |
| Ratio CI | delta method | bootstrap | odd statistics, small n |
| Quantile CI | cluster bootstrap | sketch + approx | huge data, latency dashboards |
| Outliers | cap p99.9 | trim / log / rank | when the tail is not money |
| Horizon | fixed 4 weeks | sequential | must monitor / stop early |
| Guardrails | non-inferiority | "not significant" | never - CI width matters |
| Engine | DuckDB | Spark / warehouse | data > one machine |

Detail on three of them:

- **Conversion over revenue as primary.** Revenue per user is better aligned
  with business value, but its CV here is 3.2 vs 2.2 for conversion, so it
  needs ~2x the users for the same relative MDE (5-20x in heavy-tailed real
  businesses). Revenue is a secondary metric with capping and CUPED.
- **Fixed horizon over sequential.** Simpler to explain and exact; the cost is
  no early stopping. If the business demands daily looks, use alpha spending or
  always-valid inference rather than "peeking politely".
- **Hand-written stats helpers over a platform.** Teaching value and full
  control; every helper is cross-checked against scipy/statsmodels in tests.
  In a company, I'd use a platform (or a shared library) and spend effort on
  data correctness instead.

---

## 4. Tough questions with model answers

### Fundamentals

**Q1. What is a p-value, and what is it not?**
The probability, assuming the null is true, of a result at least as extreme as
observed. It is not the probability the null is true, not the effect size, and
not the chance the result replicates. Under H0 it is uniform, so 5% of null
tests come out "significant" at 0.05.
*Follow-up: "So p = 0.0007 means 99.93% chance the effect is real?"* No - that
needs a prior. If most ideas fail (low base rate), even significant results
carry a meaningful false-positive share; that's why power and pre-registration
matter.

**Q2. Standard deviation vs standard error?**
SD describes the spread of the data and doesn't shrink with n. SE is the SD of
an estimate's sampling distribution, SD / sqrt(n) for a mean; it shrinks with
more data and is what CIs use.

**Q3. Interpret a 95% confidence interval.**
If we repeated the experiment many times, 95% of intervals built this way would
contain the true value. Practically: the data are consistent with a lift
between 0.66 and 2.47 points. I verify coverage by simulation in the tests.

**Q4. When would you use Welch's t-test, Mann-Whitney, chi-square?**
Welch for mean differences (default, doesn't assume equal variance).
Chi-square or the two-proportion z-test for rates/categorical tables (z^2 =
chi-square for 2x2). Mann-Whitney when I care about a stochastic shift or have
small heavy-tailed samples - but it doesn't test means, so for revenue
decisions I prefer a t-test on capped/CUPED revenue.

**Q5. What is the CLT and why does it matter for A/B tests?**
Means of many independent observations are approximately normal regardless of
the data's shape, with SE sigma/sqrt(n). It justifies z/t tests on skewed
metrics like revenue at large n. It's slower for heavy tails - n = 30 is not a
universal rule.

**Q6. Type I vs Type II error; what is power?**
Type I: false positive (rate alpha). Type II: false negative (rate beta). Power
= 1 - beta, the probability of detecting a true effect of the MDE size. Power
rises with effect size, n, alpha, and falls with variance.

**Q7. Correlation vs causation - give an example from your project.**
Coupon orders look only 4% smaller than full-price orders, but loyalty members
both use more coupons and spend more. Adjusting for loyalty shows coupons cut
order value by ~13%. Randomization avoids this; observational data needs
adjustment for measured confounders or a causal design.

**Q8. What is Simpson's paradox?**
A trend in every subgroup reverses when pooled because group sizes differ. My
example: a non-randomized redesign wins on desktop and on mobile but loses
overall because it got mostly low-converting mobile traffic.

### This project's design

**Q9. Why is the user the randomization and analysis unit?**
The checkout is experienced across visits; session randomization would show
both variants to one user. Analysis must match the randomization unit or the
SE is understated because sessions of a user are correlated.

**Q10. How did you size the experiment?**
Two-proportion formula with baseline 17%, MDE 1.5 pp absolute, alpha 0.05
two-sided, power 0.8: 10,185 per group. Duration rounded to whole weeks.
*Follow-up: "How did you pick the MDE?"* It's the smallest lift worth
shipping - a business input (engineering and maintenance cost vs value), not
the effect I hope for. If that MDE needs more traffic than we have, we test a
bolder change, use a more sensitive metric, or use variance reduction.

**Q11. Explain CUPED in two sentences, then why it's unbiased.**
Subtract theta times the centred pre-period covariate from the outcome, with
theta = cov(Y,X)/var(X); variance drops by rho^2. It's unbiased because X is
measured before assignment, so its mean is equal across arms in expectation and
the adjustment removes noise, not effect.
*Follow-up: "What if the covariate were measured during the test?"* The
treatment could move it, and adjusting would absorb part of the effect - bias.

**Q12. Why the delta method for AOV?**
AOV = sum revenue / sum orders and orders are clustered within users, the
randomization unit. A per-order t-test assumes independent orders and
understates the SE. The delta method gives the variance of the ratio of
user-level means; I check it against a bootstrap in the tests.

**Q13. Page load was significantly slower but the guardrail passed. Isn't
that a contradiction?**
No. Guardrails are non-inferiority checks with a pre-agreed tolerance (10%).
The whole CI, +2.1% to +4.3%, is below 10%. Significance tells us the slowdown
is real; the tolerance says it's acceptable. I'd still flag it to the
performance team.

**Q14. How do you handle a guardrail that's "not significant"?**
Look at the CI. If it still includes harm larger than the tolerance, the test is
underpowered for that guardrail - "no evidence of harm" isn't "evidence of no
harm". My decision rule labels it underpowered and recommends shipping with
post-launch monitoring and a holdout.

**Q15. Mobile showed +1.9 pp (significant), desktop +1.1 pp (not). Do you
ship only on mobile?**
Not on this evidence. Three segments were tested; after Holm only mobile
survives, and I haven't shown that mobile and desktop effects differ - that
needs an interaction test. Segment results are hypotheses for a follow-up.

### Debugging / failure scenarios

**Q16. The experiment shows 52/48 instead of 50/50 with 100k users. What do
you do?**
That's an SRM (chi-square p ~ 1e-36). I stop interpreting results and debug:
compare assignment logs vs exposure logs per arm, check bot filtering and dedup
applied per arm, crashes or redirects in treatment, app version or browser
splits, and data freshness by arm. Results with SRM are untrustworthy.
*Follow-up: "Can't you just reweight?"* No - SRM means the missing users are
missing for a reason related to the treatment; reweighting can't fix unknown
selection.

**Q17. Yesterday's conversion lift was +4%, today it's +1%. Why?**
Likely noise early on (wide CIs, winner's curse on early peeks), or a novelty
effect fading. I'd look at the daily effect plot with CIs, check for a
logging/release change on that day, and stick to the pre-registered horizon.

**Q18. The metric pipeline for the experiment is 3x slower today. What do you
check?**
First, did data volume or skew change (a bot spike, a backfill, duplicate
events)? Then the query plan: a fan-out join (events joined to orders), a lost
partition filter on dates, a broadcast join that became a shuffle, or a
changed exposure table without clustering on user_id. Fix by aggregating to
user-day grain before joining and pruning by date.

**Q19. Revenue per user doubled in treatment overnight. Celebrate?**
No. Check for a handful of extreme orders (bulk, test or fraud orders),
duplicate order events, or a currency/units change in one code path. Compare
the capped metric and the median; if raw and capped diverge, it's an outlier
story. In my data raw revenue/user is +22% but capped is +14% - same reason.

**Q20. Data scientists say conversion in their notebook differs from the
dashboard by 3 points. How do you resolve it?**
Compare definitions line by line: denominator (users vs sessions vs
assigned), window (calendar vs since-assignment), filters (bots, internal
users), dedup, time zone. Then centralise the definition in the metric layer
and add a parity test like `test_sql_metrics_match_python`.

**Q21. A model shows AUC 0.98 predicting conversion. Your reaction?**
Suspect leakage first: a feature computed after prediction time (in-window
sessions, refunds, "last order date" from today's snapshot), or target
encoding fit on all data. Check feature timestamps and rerun with point-in-time
features. My honest model gets 0.68.

### Scale scenarios

**Q22. 100x more users and events. What changes?**
Statistics barely change - it's still means and variances. The pipeline
changes: compute user-day aggregates incrementally in the warehouse or Spark,
then per-arm sufficient statistics (n, sum, sum of squares, cross-products for
CUPED) - the stats engine needs kilobytes, not raw rows. Percentiles via
t-digest sketches merged across partitions. Bootstrap becomes a Poisson
bootstrap with per-row Poisson(1) weights, computed in SQL.

**Q23. 500 experiments running concurrently. Problems?**
Interactions on the same surface (use mutual-exclusion layers), traffic
splitting (layered hashing with independent salts), metric computation cost
(shared user-day tables, compute each metric once per day for all
experiments), and false discoveries across the portfolio (FDR thinking,
pre-registration, holdouts to measure cumulative impact).

**Q24. Product wants to check results daily and stop early.**
Use a sequential method: group-sequential with O'Brien-Fleming alpha spending,
or always-valid p-values (mSPRT). Simulation in my repo shows naive daily
peeking with 10 looks raises the false-positive rate from 5% to ~21%.

**Q25. How would you speed up experiments without more traffic?**
Variance reduction (CUPED/CUPAC, regression adjustment), more sensitive
surrogate metrics, triggered analysis to remove diluted users, capping heavy
tails, and better randomization units. CUPED gave 10% here; mature products
with stable users see 30-50%.

### Follow-up probes

**Q26. Bonferroni vs Holm vs BH - which and when?**
Holm when any false positive is costly (it dominates Bonferroni). BH when
screening many metrics or segments and a controlled share of false discoveries
is acceptable. A single pre-registered primary metric needs no correction.

**Q27. What's the difference between an odds ratio and a marginal effect?**
OR multiplies odds; AME is the average change in probability. Treatment OR
1.11 corresponds to an AME of +1.45 pp - the number to give stakeholders.

**Q28. Why log-transform order value in the regression?**
Money is multiplicative and right-skewed; on the log scale residuals are
symmetric and homoskedastic (Breusch-Pagan p 0.49 vs ~0 on raw), R-squared
doubles, and coefficients read as % effects.

**Q29. How do you choose k in k-means?**
Elbow and silhouette as evidence, then actionability. Silhouette prefers 2;
4 ties with 3 and maps to distinct actions (Champions, At-risk regulars, New,
Hibernating), so I chose 4 and profiled the clusters.

**Q30. What's leakage in preprocessing specifically?**
Fitting imputers/scalers/encoders on all data before CV. The fix is a
scikit-learn Pipeline so preprocessing is fit inside each training fold.

---

## 5. Statistics brain-teasers (with answers)

1. **Two children, at least one is a boy. P(both boys)?** 1/3 (BB, BG, GB
   equally likely). If "the older one is a boy", it's 1/2. Lesson: conditioning
   details matter - just like exposure definitions.
2. **A test is 99% sensitive and 99% specific; prevalence 1%. P(disease |
   positive)?** 0.99 x 0.01 / (0.99 x 0.01 + 0.01 x 0.99) = 50%. Base rates.
3. **You flip a fair coin until two heads in a row. Expected flips?** 6.
   (E = 1/p + 1/p^2 with p = 1/2.)
4. **20 independent tests at alpha 0.05, all nulls true. P(at least one
   significant)?** 1 - 0.95^20 = 64%.
5. **You have 3 A/B tests each with 80% power, and each effect is real.
   P(all three significant)?** 0.8^3 = 51%. Even true winners often "fail".
6. **Expected number of users until the first purchaser if p = 0.17?**
   Geometric mean 1/p ~= 5.9.
7. **A metric's CI is [1, 5]. You double the sample. New width?** About
   4 / sqrt(2) ~= 2.8 (width scales with 1/sqrt(n)).
8. **Mean of a lognormal with mu = 0, sigma = 1?** e^(0 + 1/2) ~= 1.65, while
   the median is 1. Means of money are dragged by tails.
9. **Variance of the difference of two independent means, each with SE 1?**
   2, so SE = sqrt(2) ~= 1.41 - variances add when you subtract.
10. **Correlation of X and X^2 when X ~ Uniform(-1, 1)?** 0, yet perfectly
    dependent. Zero correlation isn't independence.
11. **Birthday problem: people needed for >50% chance of a shared
    birthday?** 23. Analogy: hash collisions in bucketing and id generation.
12. **An A/A test across 100 metrics shows 6 significant at 0.05. Broken
    platform?** Not necessarily: expected 5, and 6 is well within binomial
    noise (SD ~2.2). 15 would be alarming.
13. **Why does the sample variance divide by n - 1?** The sample mean is fitted
    to the data, removing one degree of freedom; dividing by n underestimates
    variance.
14. **Regression to the mean riddle: the 10 worst stores last month improved
    after coaching. Did coaching work?** Unknown - extreme months partly
    reflect bad luck. Need a control group of similar stores without coaching.

---

## 6. Mini system design: "Design an experimentation metrics pipeline"

**Prompt.** "Our company runs ~200 concurrent A/B tests on 50M daily users.
Design the data platform that produces trustworthy daily scorecards."

**Requirements.**

- Functional: assignment, exposure logging, metric definitions, daily
  scorecards with CIs, SRM checks, guardrails, CUPED, segment drill-downs.
- Non-functional: results by 08:00 UTC, reproducible, auditable,
  cost-efficient, privacy-compliant.

**Estimates.**

```
events/day        50M users x ~40 events            ~ 2B events  (~1 TB raw)
exposures/day     200 exps x share of users         ~ 300M rows
user-day metrics  50M users x ~100 metrics          ~ 5B cells/day (columnar)
per-arm stats     200 exps x 2 arms x 100 metrics   ~ 40k rows -> trivial
```

**Architecture.**

```
SDK (hash assign + exposure) -> Kafka -> stream to lake (Iceberg/Delta, bronze)
                                         |
              dedup on event_id, bot filter (both arms), sessionise (silver)
                                         |
        user_day_metrics (gold): one row per user-day, ~100 measures,
        built incrementally, partitioned by date, clustered by user_id
                                         |
        exposures (first exposure per user per experiment)
                                         |
   daily job per experiment: join exposures x user_day (post-exposure only),
   add pre-period covariates, aggregate to per-arm sufficient statistics
                                         |
   stats service: SRM, z/t tests, CUPED, delta method, sequential bounds,
   guardrail statuses, FDR on secondary metrics -> scorecard store + UI
```

**Data model.** `experiments` (id, salt, layers, dates, metrics, MDE,
tolerances), `exposures` (experiment_id, user_id, variant, first_ts,
trigger), `user_day_metrics` (date, user_id, measures...),
`metric_definitions` (versioned, owner, SQL), `scorecards` (experiment_id,
metric, arm stats, effect, CI, p, status, run_id).

**Failure handling.** SRM gate before publishing; data-quality gates
(volume per arm, null rates, freshness); late data handled with a watermark
and next-day restatement flagged in the UI; idempotent daily runs keyed by
(experiment, date, metric_version); backfills when definitions change
create a new metric version, never silent rewrites.

**Trade-offs.** Precomputed user-day measures (fast, cheap, less flexible)
vs on-the-fly SQL (flexible, expensive); fixed horizon vs sequential;
platform-wide CUPED with standard covariates vs per-experiment covariates;
exact percentiles on samples vs sketches.

---

## 7. Tie it to your experience (STAR prompts)

Fill in from your real work; do not invent.

- **Situation:** "At [company/team], [stakeholder] relied on [metric/dashboard]
  built from [pipeline]."
  **Task:** "I needed to make [metric] trustworthy / faster / consistent."
  **Action:** "I [defined it once in a semantic layer / added dbt tests / added
  dedup on event_id / parity-tested old vs new], similar to how this project
  parity-tests SQL vs Python metrics."
  **Result:** "[Discrepancy reduced from X to Y / incident count down / time
  saved]."
- "When [event schema change] broke [downstream report], I introduced
  [contract / schema registry / CI check], which caught [N] breaking changes in
  [period]."
- "I supported an experiment / analysis on [topic] by building [exposure
  table / user-day aggregates / pre-period covariates], which let the analysts
  [cut runtime / use CUPED / reproduce results]."
- "I found [duplicates / bots / timezone bug] in [dataset] that inflated
  [metric] by [X%]; I fixed it by [dedup key / filter applied consistently /
  UTC normalisation] and added [check]."
- "To scale [heavy query], I pre-aggregated to [grain] and replaced exact
  percentiles with [approx_percentile / sketches], reducing cost by [X]."

---

## 8. Red flags vs seniority signals

**Red flags to avoid**

- "The p-value is the probability the result is due to chance."
- "Not significant, so there's no effect."
- "We stopped the test as soon as it hit significance."
- "We removed outliers from the treatment group."
- Mixing percent and percentage points.
- Reporting relative lift without baseline and CI.
- "AUC is 0.98, great model" without checking for leakage.
- Treating sessions or orders as independent when users were randomized.

**Phrases that signal seniority**

- "Trust before results: I check SRM and data quality before reading metrics."
- "The analysis unit matches the randomization unit."
- "That's a ratio metric, so I'd use the delta method at the user level."
- "Guardrails are non-inferiority tests with pre-agreed tolerances."
- "I'd pre-register the primary metric, MDE and horizon."
- "Segment results are hypotheses; let's correct for multiple comparisons."
- "CUPED buys power for free if we materialise pre-period covariates."
- "One metric, one definition, parity-tested."

---

## 9. One-page cheat sheet

```
KEY NUMBERS (this repo, seed 42)
  users 40,025 | sessions 462,838 | events 1,012,191 | orders 27,737
  assigned 27,891 (13,819 control / 14,072 treatment), SRM p = 0.13
  conversion 17.40% -> 18.96% = +1.56 pp (+9.0%), CI [+0.66, +2.47], p = 7e-4
  required n/group 10,185 (p 17%, MDE 1.5 pp, a 0.05, power 0.8); achieved 90%
  CUPED: revenue var -10.0% (rho 0.32), conversion var -6.8% (rho 0.26)
  guardrails: AOV +7.5% pass | returns -9.3% pass | p95 load +3.2% pass
  coupon effect: naive -4.0% vs adjusted -13.2% (confounder: loyalty)
  classifier: AUC 0.68 vs 0.50 baseline, lift@10% 2.5x; k-means k=4

FORMULAS
  SE(mean) = s / sqrt(n)            SE(p) = sqrt(p(1-p)/n)
  SE(pB-pA) = sqrt(pA qA/nA + pB qB/nB)
  n/group (means) ~ 16 sigma^2 / delta^2   (alpha .05, power .8)
  n/group (props) = (z.975 sqrt(2 pbar qbar) + z.8 sqrt(p1q1+p2q2))^2 / d^2
  CUPED: Y - theta(X - mean X), theta = cov(Y,X)/var(X), var x (1 - rho^2)
  delta (ratio): var(R) ~ (vY - 2R cXY + R^2 vX) / (n mX^2)
  FWER(m) = 1 - (1 - alpha)^m      z: 1.645 (90%), 1.96 (95%), 2.576 (99%)

COMMANDS
  make setup | make data | make run | make test | make sql | make notebooks-exec
  python scripts/run_sql.py checkout_funnel

DEFINITIONS
  p-value: P(data at least this extreme | H0)
  CI: procedure covering the truth in 95% of repetitions
  power: P(reject H0 | true effect = MDE)
  SRM: arm sizes inconsistent with design -> stop and debug
  MCAR/MAR/MNAR: missing randomly / explained by observed / by itself
```

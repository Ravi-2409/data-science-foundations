# 06 - Metrics Design: North Star, Inputs, Guardrails

> Code: `src/shopstats/metrics.py` (the metric layer), `src/shopstats/config.py`
> (metric choices for the experiment), `sql/04_experiment_user_metrics.sql`.

Statistics answers "is the difference real?". Metrics design answers the earlier
and more important question: "is this the right number to look at?". A
perfectly analysed experiment on a bad metric ships bad products.

## 1. A metric is a definition, not a column

"Conversion rate" is ambiguous until you fix:

| Part | Our choice |
|---|---|
| Numerator | assigned users with >= 1 order |
| Denominator | all assigned users |
| Unit | user (= randomization unit) |
| Window | assignment time to end of test |
| Filters | bots removed, duplicates removed |
| Edge cases | missing order value still counts |

Change any row and you get a different number. That is why the definition
lives in exactly one place (`metrics.experiment_user_table`) with a SQL twin
(`sql/04_experiment_user_metrics.sql`) and a test that asserts both agree
(`tests/test_sql.py::test_sql_metrics_match_python`). In a company this is the
job of a **metric layer / semantic layer** (doc 09).

## 2. The metric hierarchy

```
                    +----------------------------+
                    |  NORTH STAR                |
                    |  weekly purchasing         |
                    |  customers                 |
                    +-------------+--------------+
                                  |
          +-----------------------+------------------------+
          |                       |                        |
  +-------+--------+     +--------+--------+      +--------+--------+
  | acquisition    |     | conversion      |      | retention       |
  | new visitors   |     | visit -> buy    |      | repeat buyers   |
  +-------+--------+     +--------+--------+      +--------+--------+
          |                       |                        |
   channel mix, CAC     funnel steps: view,        cohort week-4 retention,
                        cart, checkout, purchase   orders per customer
                                  |
  GUARDRAILS (must not degrade): AOV, return rate, p95 page load, errors,
  unsubscribe rate, customer support contacts
```

### North star metric

One metric that best captures the value customers get and that predicts
long-term business success. Properties:

- Reflects **customer value**, not just revenue extraction.
- **Leading** indicator of long-term outcomes (revenue, retention).
- Understandable by everyone; movable by teams' work.

For Northwind Threads: *weekly purchasing customers* (people getting value by
buying). Revenue alone could be maximised by price increases that destroy
retention.

### Input (driver) metrics

Teams cannot move the north star directly in a 4-week test, so they own
**inputs** that mechanically feed it: funnel step rates, retention, frequency.
A **metric tree** decomposes the north star:

```
revenue = visitors x conversion x orders per buyer x AOV
```

The checkout team owns the `checkout -> purchase` step. The funnel query
(`sql/02_checkout_funnel.sql`) shows it moved from 50.2% to 55.5% while the
upstream steps did not move - exactly the mechanism hypothesised.

### Guardrail metrics

Metrics that protect the business and the user from local optimisation:

- **Business guardrails**: AOV, return rate, refunds, margin.
- **User-experience guardrails**: latency, crash/error rate, support tickets.
- **Trust guardrails**: SRM, data-quality checks, logging volume per arm.

Each guardrail needs a **bad direction** and a **tolerance** agreed in
advance (`ExperimentConfig.guardrails`): AOV must not drop > 5%, returns must
not rise > 10%, p95 load must not rise > 10%.

### Counter metrics

A paired metric that catches gaming. If the goal is "more orders", the counter
is "return rate"; if it is "more emails opened", the counter is
"unsubscribes". A one-page checkout that hides the total price would raise
conversion and returns together.

## 3. Properties of a good experiment metric

1. **Aligned**: moves in the direction of long-term value (validated by past
   experiments or long-term holdouts).
2. **Sensitive**: the treatment can move it within the test duration, and its
   variance allows detecting realistic effects. Revenue per user is aligned
   but noisy; conversion is less aligned but more sensitive. That is why
   conversion is primary here and revenue secondary.
3. **Directional**: an increase is unambiguously good (or bad).
4. **Robust / trustworthy**: not dominated by outliers, bots or logging quirks
   (hence capping and bot filtering).
5. **Attributable**: computed at the randomization unit, with clean exposure.
6. **Cheap and fast to compute**: available daily, reproducible.

**Sensitivity in numbers**: compare required sample sizes for a 5% relative
lift. CV^2 drives sample size: n per group ~ 16 CV^2 / (relative MDE)^2.
Conversion at 17% has SD = sqrt(0.17 x 0.83) = 0.376 and CV = 2.2; revenue per
user in this data has CV = 3.2, so the revenue test needs (3.2 / 2.2)^2 ~ 2.1x
more users for the same relative MDE. Real businesses with heavier tails see
revenue CVs of 5-10, i.e. 5-20x more users.

## 4. Metric types and their statistics

| Type | Example | Analysis |
|---|---|---|
| Proportion (per unit) | conversion | z-test / chi-square |
| Mean per unit | revenue/user | Welch t, CUPED, capping |
| Ratio of sums | AOV, CTR | delta method / bootstrap |
| Quantile | p95 load | (cluster) bootstrap |
| Count per unit | orders/user | t-test (or Poisson GLM) |
| Time-to-event | days to 2nd order | survival analysis |

**Ratio metrics trap**: "click-through rate = clicks / page views" when you
randomize users. The denominator is affected by the treatment too: if the
treatment makes people view more pages, CTR can drop while total clicks rise.
Always look at numerator and denominator separately, and analyse with the
delta method at the user level.

**Per-user vs per-session normalisation**: revenue per session can rise because
the treatment reduced the number of low-value sessions. Per-user metrics
(the randomization unit) avoid this.

## 5. Overall Evaluation Criterion (OEC)

Some companies combine several metrics into one weighted score (the OEC) so
that ship decisions are consistent: e.g., `OEC = conversion + w1 x revenue -
w2 x latency_penalty`. Pros: forces explicit trade-offs. Cons: weights are hard
to justify and can hide what moved. This repo uses a **lexicographic rule**
instead (primary must win; guardrails must not fail), which is easier to
explain in interviews.

## 6. Goodhart's law and metric gaming

> "When a measure becomes a target, it ceases to be a good measure."

Examples: optimising time-on-site with infinite scroll that annoys users;
optimising conversion with dark patterns that raise returns; support "ticket
closure time" improved by closing tickets unresolved. Defences: counter
metrics, guardrails, qualitative research, and periodic re-validation of the
north star against long-term outcomes.

## 7. Short-term vs long-term

A 4-week experiment measures short-term effects. Some changes win short-term
and lose long-term (aggressive promotions train customers to wait for
discounts). Tools:

- **Long-term holdouts**: keep 1-5% of users on the old experience for months.
- **Surrogate metrics**: short-term metrics statistically validated to predict
  long-term outcomes (e.g., week-1 repeat purchase predicting 6-month LTV).
- **Cohort analysis** (`sql/01_cohort_retention.sql`): did cohorts exposed to
  the change retain better?

## 8. Writing a metric spec (template)

```
name:          conversion_user_window
owner:         growth-analytics
description:   share of assigned users with >= 1 order after assignment
unit:          user
numerator:     count(distinct user_id with order_ts in [assigned_at, end])
denominator:   count(distinct assigned user_id)
filters:       exclude stg_bots; dedupe orders on order_id
window:        assignment time -> experiment end (inclusive day)
direction:     higher is better
type:          proportion -> two-proportion z-test
variance red.: CUPED with pre-period orders (56 days)
source:        stg_assignments, stg_orders  (sql/04_experiment_user_metrics.sql)
freshness:     daily by 06:00 UTC
tests:         SQL = Python parity; non-null; 0 <= value <= 1
```

Data engineers usually own most of this spec: sources, filters, freshness,
tests, lineage. Data scientists own direction, analysis method and
interpretation. The overlap is where most production incidents happen.

## 9. Metrics in this repo at a glance

| Metric | Role | Definition home |
|---|---|---|
| conversion | primary | `metrics.py`, `sql/04` |
| revenue/user (capped) | secondary | `experiment.py` |
| orders/user | secondary | `metrics.py` |
| AOV | guardrail | `experiment.ratio_metric` |
| return rate | guardrail | `experiment.ratio_metric` |
| p95 page load | guardrail | `cluster_bootstrap_quantile_diff` |
| funnel step rates | diagnostic | `sql/02_checkout_funnel.sql` |
| weekly retention | long-term | `sql/01_cohort_retention.sql` |

## Common pitfalls

- Picking the metric after seeing which one moved.
- Revenue as primary metric in a short, small test (too noisy).
- Ratio metrics analysed per denominator unit (per order/page view).
- Guardrails without tolerances ("we'll see").
- Dashboards with 5 definitions of "active user".

## Check yourself

1. Why is "weekly purchasing customers" a better north star than "revenue"?
2. Give a counter metric for "orders per user".
3. Why is conversion primary and revenue per user secondary in this test?
4. CTR fell but total clicks rose in treatment. How?
5. What is a surrogate metric and why is it useful?
6. Which parts of a metric spec does a data engineer typically own?

**Answers**

1. It reflects customer value and predicts long-term health; revenue can be
   raised short-term in ways that hurt customers (price hikes, dark patterns).
2. Return rate (or refunds / support contacts per order).
3. Conversion is sensitive (lower relative variance) and directly targeted by
   the change; revenue is aligned but heavy-tailed and needs far more users.
4. The treatment increased page views (the denominator) more than clicks.
5. A short-term metric validated to predict a long-term outcome; it lets short
   experiments make long-term decisions.
6. Sources, joins, filters, deduplication, freshness/SLAs, data tests, lineage
   and the single shared implementation.

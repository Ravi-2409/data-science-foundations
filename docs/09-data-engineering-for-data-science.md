# 09 - How Data Engineers Support Data Science

> Code that illustrates each idea: `src/shopstats/io.py` (schemas as contracts),
> `src/shopstats/synth.py` (event design, hashing), `src/shopstats/metrics.py` and
> `sql/04_experiment_user_metrics.sql` (metric layer), `sql/00_staging.sql`,
> `sql/06_data_quality_checks.sql` (quality), `config.py` (pre-registration).

Most data science failures are data failures: a logging change, a duplicated
event, a filter applied in one place but not another. This doc maps the
statistics of docs 01-08 onto the systems a data engineer builds.

## 1. The data science value chain

```
 product   ->  event      ->  ingestion  ->  bronze   ->  silver     ->  gold
 (client/      logging        (stream/       (raw,        (clean,        (metrics,
  server)      SDK            batch)         immutable)   deduped)       features)
                                                                            |
           +-----------------------+---------------------+-----------------+
           |                       |                     |
   experiment scorecards     dashboards / BI       ML training & serving
   (doc 05)                  (metric layer)        (feature store, doc 08)
```

In this repo: `synth.py` plays the product and logging, `data/raw/*.csv.gz` is
bronze, `sql/00_staging.sql` / `cleaning.py` is silver, `metrics.py` /
`sql/04_*.sql` is gold, and `experiment.py` / `report.py` is the scorecard.

## 2. Event logging design

Good analysis is impossible without good events. Principles:

### Identity

- A stable **user_id** (and an anonymous_id/device_id before login, with an
  identity-stitching table). Assignment hashing (`hash_bucket`) needs a
  stable id; if the id changes when users log in, they can switch variants.
- **session_id** and **event_id** (unique, generated client-side as UUIDs) so
  that retries can be deduplicated.

### Schema

```
event_id        uuid        unique; dedup key
event_name      enum        from a tracking plan, not free text
event_ts        timestamp   UTC, client time
received_ts     timestamp   server time (detect clock skew, late data)
user_id         string      stable id
session_id      string
platform        enum        web / ios / android
app_version     string      catch "only the new version logs X" bugs
properties      struct      typed, versioned (schema registry)
experiments     array       active assignments at event time
```

- **Tracking plan**: a reviewed catalogue of events and properties; changes go
  through code review like APIs.
- **Timestamps**: store UTC; keep both client and server times; define
  sessionisation rules (30-minute inactivity) once.
- **Delivery semantics**: mobile SDKs retry -> **at-least-once** -> duplicates.
  Our raw orders contain 55 duplicates; `stg_orders` dedups with
  `QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id ...) = 1`. Exactly-once is
  achieved end-to-end by idempotent writes keyed on event_id, not by hoping.
- **Server-side events for money**: purchases should come from the order
  service (source of truth), not only from the client, which ad-blockers and
  crashes can drop.

### Experiment exposure logging

- Log **assignment** (which variant) and **exposure** (the user actually saw
  the changed surface) as separate events, with experiment_id, variant,
  timestamp and the trigger condition.
- Log **counterfactual exposure** in control ("would have seen the new
  checkout") to enable triggered analysis.
- Make exposure logging identical across arms: different code paths per arm
  are the #1 cause of SRM.

## 3. Data contracts

A **data contract** is an agreement between a producer (an app team) and
consumers (analytics, DS, ML) about a dataset's schema, semantics and quality:

```yaml
dataset: orders
owner: checkout-team
primary_key: order_id
grain: one row per order
columns:
  order_id:    {type: string, nullable: false, unique: true}
  user_id:     {type: string, nullable: false}
  order_ts:    {type: timestamp, timezone: UTC}
  order_value: {type: decimal(12,2), nullable: true, min: 0}
  coupon_code: {type: string, nullable: true, meaning: "NULL = no coupon"}
freshness: "< 2 hours"
quality:
  - duplicate_order_id_rate < 0.5%
  - null order_value < 1%
change_policy: additive changes only; breaking changes need a new version
```

`io.SCHEMAS` is a minimal executable version: explicit dtypes and a check that
contracted columns exist. Contracts move quality checks **left**, to the
producer, and turn silent breakages ("coupon_code started containing empty
strings") into failed CI builds. Note the semantic line on `coupon_code`:
documenting that NULL is structural prevents an analyst from imputing it.

## 4. The metric layer (semantic layer)

Problem: "conversion" is defined in 12 dashboards, 6 notebooks and the
experimentation platform, with 4 different denominators. Results disagree and
trust dies.

Solution: define each metric **once** - entities, measures, dimensions,
filters, time grain - and let every consumer query through that definition.
Tools: dbt Semantic Layer / MetricFlow, Cube, LookML, or a governed SQL view
plus a Python package.

This repo demonstrates the core idea at small scale:

- `metrics.experiment_user_table` (Python) and
  `sql/04_experiment_user_metrics.sql` (SQL) are two implementations of the
  **same** definitions.
- `tests/test_sql.py::test_sql_metrics_match_python` asserts they produce
  identical numbers on every user. Parity tests like this are how you migrate
  metric logic between systems safely.

Metric-layer design choices a DE makes: grain of the base tables (user-day
aggregates are the usual experimentation workhorse), incremental computation,
backfills when definitions change (with versioned metric names), and access
control.

## 5. Experimentation platforms

Typical architecture (Optimizely, Statsig, Eppo, GrowthBook, or in-house):

```
 +--------------+   config   +----------------+  exposures  +----------------+
 | experiment   |----------->| assignment     |------------>| event pipeline |
 | registry     |            | service / SDK  |             | (stream/batch) |
 | (design,     |            | hash(salt,id)  |             +--------+-------+
 |  metrics,    |            +----------------+                      |
 |  MDE, dates) |                                                   v
 +------+-------+                                       +-----------------------+
        |                                               | metric computation    |
        |  pre-registration                             | user x day aggregates |
        +---------------------------------------------->| join exposures        |
                                                        | CUPED covariates      |
                                                        +-----------+-----------+
                                                                    |
                                       +----------------------------v-----------+
                                       | stats engine: SRM, tests, CIs, guards, |
                                       | sequential tests, corrections          |
                                       +----------------------------+-----------+
                                                                    |
                                                         scorecards / decision memo
```

Data engineering responsibilities:

- **Assignment correctness**: deterministic hashing, salts per experiment,
  mutual-exclusion layers, ramping without reshuffling users.
- **Exposure joins**: only count outcomes **after** each user's first exposure
  (`metrics.py` filters `order_ts >= assigned_at`).
- **Pre-period covariates** for CUPED, computed from a window before the start
  (`pre_period_days = 56`).
- **Scale**: compute user-level sufficient statistics (n, sum, sum of squares,
  cross-products) per arm in SQL; the stats engine needs only these to compute
  means, variances, CUPED theta and delta-method ratios. A billion events
  become a few numbers per metric per arm.
- **Trust checks as pipeline gates**: SRM, data-quality checks, logging volume
  per arm, and A/A tests run continuously.

## 6. Data quality for analytics

`sql/06_data_quality_checks.sql` expresses checks as queries returning
violation counts with a severity:

| Check | Severity | Why it matters |
|---|---|---|
| duplicate order_id after staging | error | double-counted revenue |
| orders without session | error | broken joins, orphan facts |
| user in both variants | error | contaminated experiment |
| assignment outside window | error | wrong exposure logic |
| purchase event without order | error | client/server mismatch |
| null order_value | warn | MCAR loss, track the rate |

Dimensions to cover: completeness, uniqueness, validity (ranges, enums),
consistency (cross-table), timeliness (freshness), and **distribution** checks
(sudden shifts in null rates or means - statistical process control on your
own metrics). Tools: dbt tests, Great Expectations, Soda, Monte Carlo-style
anomaly detection.

## 7. Reproducibility

Analyses must be re-runnable to the same numbers:

- Deterministic data generation (`SEED = 42`, gzip `mtime=0` for
  byte-identical files).
- Pinned dependency ranges (`requirements.txt`), CI on every commit.
- Pre-registration in version control (`ExperimentConfig`).
- Generated reports (`report.py`) instead of copy-pasted numbers.
- Notebooks generated from tested modules (`scripts/build_notebooks.py`),
  not hand-edited logic.
- For real data: snapshot or time-travel tables (Delta/Iceberg) so an
  experiment readout can be reproduced months later.

## 8. Feature stores and ML data

- **Point-in-time correctness**: join features "as of" the prediction
  timestamp to avoid leakage (doc 08).
- **Offline/online consistency**: one feature definition, materialised to a
  warehouse (training) and a key-value store (serving).
- **Backfills** for new features; **TTLs** and freshness SLAs.
- Monitoring of feature distributions (drift) is the ML twin of data-quality
  checks.

## 9. Privacy and governance

- Minimise PII in analytics tables; pseudonymise user ids; separate PII
  lookups behind access controls.
- Respect consent flags in event pipelines (do not track opted-out users,
  including in experiment exposure logs).
- Retention policies and deletion requests (GDPR/CCPA) must propagate to
  derived tables, feature stores and model training sets.
- Aggregates over tiny groups can re-identify people; enforce minimum group
  sizes in dashboards.

## 10. Talking about this as a data engineer

The strongest DE answers connect a statistical concept to a system guarantee:

- "SRM checks are only as good as exposure logging, so I made exposure logging
  a shared code path and added a per-arm volume check to the pipeline."
- "CUPED needs pre-period covariates, so the metric pipeline materialises a
  56-day pre-window per experiment."
- "Ratio metrics need user-level aggregates for the delta method, so our gold
  layer is at user x day grain, not order grain."
- "We define metrics once in the semantic layer and parity-test them against
  the old dashboards before migrating."

## Common pitfalls

- Logging purchases only client-side.
- Changing an event's meaning without versioning it.
- Filtering bots in one arm, or after assignment counts are taken.
- Computing outcomes before the user's exposure time.
- One-off notebook metric definitions that drift from dashboards.

## Check yourself

1. Why should events carry a client-generated event_id?
2. What is counterfactual exposure logging and why does it matter?
3. Name three data problems that cause SRM.
4. How can a stats engine compute a t-test on a billion users without moving
   raw rows?
5. What belongs in a data contract besides column types?
6. Why is a parity test between SQL and Python metric definitions valuable?

**Answers**

1. Retries create duplicates; a stable event_id allows idempotent dedup.
2. Logging, in control, the moment the user would have seen the treatment;
   it enables triggered analysis with the same filter in both arms.
3. Arm-specific bot filtering, treatment crashes/redirects losing events,
   assignment logged after a treatment-affected step (also caching, ad
   blockers, late data by arm).
4. By aggregating per arm the sufficient statistics (n, sum, sum of squares,
   cross-products) in SQL; means, variances, CUPED and delta-method SEs are
   functions of these.
5. Grain, primary key, semantics (e.g., meaning of NULL), freshness SLA,
   quality thresholds, ownership and change policy.
6. It proves two implementations of the same metric agree, so migrations or
   refactors cannot silently change reported numbers.

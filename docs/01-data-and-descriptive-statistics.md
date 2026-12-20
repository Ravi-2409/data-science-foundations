# 01 - Data, Measurement and Descriptive Statistics

> Code: `src/shopstats/cleaning.py`, `src/shopstats/descriptive.py`.
> Notebook: `notebooks/01_eda_and_cleaning.ipynb`.

As a data engineer you already move data. Data science starts one step later:
**describing** data well enough that nobody draws a wrong conclusion from it.
This doc teaches that from zero, using the fictional store *Northwind Threads*
whose raw tables live in `data/raw/` after `make data`.

## 1. What is a row? (grain)

Before any statistic, state the **grain**: what one row represents.

| Table | Grain | Primary key |
|---|---|---|
| users | one person who signed up | user_id |
| sessions | one visit | session_id |
| events | one tracked action | event_id |
| orders | one purchase | order_id |
| assignments | one user in one experiment | (experiment_id, user_id) |

Most analysis bugs are grain bugs. "Conversion rate" can mean purchases per
session, per user, or per checkout visit, and the three numbers differ by
2-3x in our data (session conversion ~7%, user conversion ~17%). Joining
orders to sessions to users without thinking about grain causes **fan-out**:
the same order counted several times.

## 2. Types of data and measurement scales

Stevens' four scales tell you which operations are meaningful:

| Scale | Meaning | Example here | Valid stats |
|---|---|---|---|
| Nominal | labels, no order | country, channel | counts, mode |
| Ordinal | ordered, gaps unknown | RFM score 1-5 | + median, ranks |
| Interval | equal gaps, no true zero | calendar date | + mean, diffs |
| Ratio | true zero, ratios ok | order value, ms | + ratios, CV |

Two practical additions:

- **Binary** (a special nominal): `is_loyalty_member`, `converted`. The mean of
  a 0/1 column is a proportion - which is why conversion can be analysed with
  the same machinery as means.
- **Count** data (sessions, orders): non-negative integers, usually skewed.

Data types in storage (`int64`, `string`, `category`) are not the same thing as
measurement scales. A zip code stored as an integer is still nominal; averaging
it is meaningless. `src/shopstats/io.py` declares dtypes explicitly
(`SCHEMAS`) - a small data contract that fails loudly if a producer changes a
type.

Another split: **discrete** (countable: orders) vs **continuous** (measurable:
page load time), and **structured** vs **unstructured** (text, images).

## 3. Describing location: mean, median, mode

- **Mean** (`sum / n`): uses every value, so one bulk order of 12,000 moves it.
- **Median**: the middle value; robust to outliers.
- **Mode**: most frequent value; the only "average" for nominal data.
- **Trimmed mean**: drop the top/bottom x% then average - a compromise.

Our order values (run `make run`, section 2):

```
mean 129.35   median 91.39   skew 25.8   p99 548
```

Mean > median signals **right skew**: a long tail of big orders. When mean and
median disagree, report both and say why. "Average order value" in a dashboard
is a mean - fine for revenue maths (revenue = AOV x orders) but misleading as a
description of a "typical" order.

## 4. Describing spread

- **Range** (max - min): dominated by the two most extreme points.
- **Variance**: average squared deviation from the mean. The sample version
  divides by `n - 1` (Bessel's correction) because the sample mean is itself
  fitted to the data, which makes deviations from it slightly too small.
- **Standard deviation (SD)**: square root of variance, in the data's units.
- **IQR** = Q3 - Q1: spread of the middle 50%, robust.
- **MAD** (median absolute deviation): the robust cousin of the SD.
- **Coefficient of variation** = SD / mean: unit-free, compares spread across
  metrics (order value CV is ~1.8: very noisy).
- **Percentiles** (p50, p90, p95, p99): the language of latency and of
  skewed business metrics. SLOs are written as "p95 page load < 2 s" because
  averages hide the slow tail users actually feel.

`describe_numeric()` in `descriptive.py` returns all of these in one Series.

## 5. Describing shape

- **Skewness**: asymmetry. Positive = long right tail (revenue, latency,
  sessions per user). Almost every money or time metric is right-skewed.
- **Kurtosis** (excess): tail heaviness relative to a normal (0). Our order
  values have excess kurtosis near 950: rare, enormous values dominate.
- **Modality**: one or several peaks. Two peaks usually means two populations
  mixed (e.g., retail and wholesale customers).

A **log transform** turns multiplicative, right-skewed data into roughly
symmetric data. `cleaning.skewness_table()` shows skew before and after
`log1p`. Use logs for modelling and outlier detection; report results back in
the original units.

```
 raw order value             log(order value)
 |#                           |        ##
 |###                         |      ######
 |#####                       |    ##########
 |#######__________________   |  ##############
 +---------------------------  +-----------------
  0   200  400  ...  12000       2     4     6    8
```

## 6. Exploratory data analysis (EDA): a checklist

1. **Grain and keys**: is the primary key unique? (`orders` is not: 55
   duplicate rows from at-least-once delivery.)
2. **Types and ranges**: negative prices? dates in the future? ages of 200?
3. **Missingness**: how much, where, and why (section 7).
4. **Distributions**: histograms of every numeric column, frequency tables of
   categoricals (`frequency_table()`).
5. **Outliers**: extreme but real, or broken (section 8)?
6. **Relationships**: correlations, cross-tabs, plots by segment.
7. **Time**: daily volumes - do they have gaps, spikes, weekly cycles?
8. **Write it down**: the cleaning log (`CleanData.log`) records every
   decision so that the analysis can be audited.

EDA is not optional decoration before "the real work". Every number in the
A/B memo depends on choices made here.

## 7. Missing data: mechanisms matter

Rubin's taxonomy:

- **MCAR** - Missing Completely At Random: unrelated to anything. Our 0.4%
  missing `order_value` (a logging bug that randomly drops the field). Safe to
  drop rows for value metrics; only power is lost.
- **MAR** - Missing At Random *given observed data*: `age` is missing 28% of
  the time for social-media signups vs 8% otherwise. If you analyse age
  without accounting for channel, social users are under-represented.
- **MNAR** - Missing Not At Random: missingness depends on the missing value
  itself, e.g., high earners skipping an income field. Cannot be fixed from
  the data alone; needs design changes or sensitivity analysis.
- **Structural** missingness: `coupon_code` is NULL because no coupon was
  used. It means "not applicable", so the right fix is a flag
  (`has_coupon`), not imputation.

Testing MCAR vs MAR in practice: compare missing rates across groups
(`missingness_by_group(users, "age", "acquisition_channel")`). If rates
differ a lot, the data is not MCAR.

Handling options, from simplest to best:

| Option | When it is OK | Danger |
|---|---|---|
| Drop rows | MCAR, small share | bias if MAR |
| Mean/median impute | quick ML baseline | shrinks variance |
| Impute + indicator | ML features | still not inference |
| Model-based / MICE | MAR, inference | complexity |

Rule: never mean-impute before computing a confidence interval - it fakes
precision by adding values exactly at the centre. The ML pipeline in
`ml.py` uses `SimpleImputer(add_indicator=True)` inside a scikit-learn
Pipeline, so the "was missing" signal is kept and the imputer is fitted on
training folds only.

## 8. Outliers: detect, understand, decide

An outlier is a value far from the bulk. It can be:

1. **An error** (a test order of 999,999; a bot) - remove or fix.
2. **Real but from another population** (wholesale bulk orders) - flag and
   analyse separately or cap.
3. **Real and important** (your best customer) - keep.

Detection rules implemented in `cleaning.py`:

- **Tukey/IQR fences**: outside `[Q1 - k*IQR, Q3 + k*IQR]`, with k = 1.5
  ("outlier") or 3 ("far out"). No distribution assumption.
- **z-score**: `|x - mean| / SD > 3`. Assumes roughly normal data and suffers
  from **masking**: big outliers inflate the SD so much that they hide
  themselves (see `tests/test_cleaning.py::test_zscore_masking_vs_robust`).
- **Robust (modified) z-score**: `0.6745 (x - median) / MAD > 3.5`. Median and
  MAD are not dragged by outliers.

Scale matters. On raw order values the IQR rule flags 5.9% of orders - mostly
legitimate big baskets. On the log scale with k = 3 it flags 0.08% - the true
bulk orders. Bots are found the same way: on log(session count) the 25 bots
(1,500+ sessions) sit far beyond the fence while real power users (max ~150)
do not.

Treatments:

- **Remove** (bots, test accounts): document it, apply it to BOTH experiment
  arms identically (otherwise you create a sample ratio mismatch).
- **Winsorize / cap** at a percentile (`winsorize()`): keeps n, limits the
  influence of extreme values. The A/B memo caps revenue at p99.9.
- **Transform** (log): for models.
- **Robust statistics** (median, rank tests): for descriptions and tests.

## 9. Relationships: correlation

**Pearson's r** measures *linear* association, from -1 to 1. It is sensitive to
outliers and blind to non-linear patterns. **Spearman's rho** is Pearson on
ranks: it measures *monotonic* association and resists outliers.

From notebook 01 (`correlations()`):

```
                 pearson  spearman
pre_revenue~revenue  0.17      0.25
pre_sessions~sessions 0.60     0.46
```

A gap between the two hints at outliers or curvature. Three classic warnings:

- **Anscombe's quartet**: four datasets with identical means, variances and
  r = 0.82 that look completely different when plotted. Always plot.
- **r^2** is the share of variance explained: r = 0.3 explains only 9%.
- **Correlation is not causation** (doc 04 and doc 07): loyalty members both
  use more coupons and spend more; coupon use and order size correlate for
  that reason, not because coupons make baskets bigger.

For two categorical variables use a contingency table and the chi-square test
or Cramer's V (doc 04).

## 10. How this connects to data engineering

- Profiling (row counts, null rates, distinct counts, min/max, percentiles)
  is exactly what data-quality tools (Great Expectations, Soda, dbt tests)
  automate. `sql/06_data_quality_checks.sql` is the SQL version.
- Declared types and grain are the core of a **data contract** (doc 09).
- Percentile computation at scale uses sketches (t-digest, KLL) because exact
  percentiles need a full sort; DuckDB's `approx_quantile` is one
  (`sql/03_percentiles.sql`).

## Common pitfalls

- Reporting a mean of a skewed metric as "typical".
- Averaging averages (mean of per-day conversion rates != overall rate when
  days have different traffic).
- Dropping NULLs silently in SQL: `AVG()` ignores NULLs, `COUNT(col)` skips
  them, `COUNT(*)` does not.
- Deleting outliers in one experiment arm only.
- Treating ordinal scores as interval ("a 4-star product is twice a 2-star").

## Check yourself

1. A column `rating` holds 1-5 stars. Which scale is it, and is its mean
   meaningful?
2. Mean order value is 129, median 91. What does that tell you?
3. Why does the sample variance divide by n - 1?
4. Age is missing more often for social signups. MCAR, MAR or MNAR? What goes
   wrong if you drop those rows and report average age?
5. Why can a z-score rule fail to flag two huge outliers in a small sample?
6. Pearson r = 0.1 but Spearman rho = 0.6. What might be going on?
7. Why should bot removal be applied before experiment assignment counts are
   compared?

**Answers**

1. Ordinal. The mean is commonly reported but assumes equal gaps between
   stars; the median or the full distribution is safer.
2. Right skew: a minority of large orders pulls the mean up.
3. Deviations are measured from the sample mean, which minimises them; dividing
   by n - 1 corrects this downward bias of the variance estimate.
4. MAR (explained by the observed channel). Dropping rows under-represents
   social users, biasing the average age toward other channels.
5. Masking: the outliers inflate the mean and SD, so their own z-scores shrink
   below 3. Use a robust z-score or IQR.
6. A monotonic but non-linear relation, or outliers that hurt Pearson.
7. If bots are removed differently per arm (or only after the fact in one arm),
   group sizes become unequal for a non-random reason - a sample ratio mismatch
   that invalidates the comparison.

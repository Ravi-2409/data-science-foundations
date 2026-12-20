![10-data-science-foundations](docs/cover.png)

# Data Science Foundations for Data Engineers: E-commerce Experimentation and Analytics

> **Printable guide:** this README, every learning doc and the interview prep are also bundled as one PDF in [docs/GUIDE.pdf](docs/GUIDE.pdf).

## What this is

A complete, tested learning project that teaches the statistics, experimentation
and machine-learning foundations every data engineer is expected to discuss -
from "what is a median" to CUPED variance reduction - through one realistic
story. **Northwind Threads**, a fictional online clothing store, ran a 4-week
A/B test of a new one-page checkout and wants to understand its customers. A
deterministic generator creates the store's users, sessions, funnel events,
orders and experiment assignments, with real-world problems planted on purpose
(a small true effect, a confounder, bots, outliers, duplicates, three kinds of
missing data). A Python package and DuckDB SQL then take the data through EDA
and cleaning, inference, hypothesis testing, a full A/B analysis with an
auto-generated **decision memo**, regression, intro ML and analytics SQL. Eleven
docs teach every concept from zero, and `docs/INTERVIEW_PREP.md` turns it into
interview answers.

## Architecture

```
+--------------------------------------------------------------------------------+
| scripts/generate_data.py  (src/shopstats/synth.py, seed 42)                    |
| users | sessions | events | orders | assignments   + planted effect/issues     |
+---------------------------------------+----------------------------------------+
                                        | gzip CSV  (bronze: data/raw/)
                     +------------------+------------------+
                     |                                     |
        Python (pandas)                          SQL (DuckDB, in-process)
        io.py: typed load = contract             sql/00_staging.sql
        cleaning.py: dedup, bots, nulls,         stg_* views: same rules
          outlier flags, audit log                         |
                     |                                     |
        metrics.py: user-level table   <== parity test ==> sql/04_experiment_
          (gold, one row per user)                         user_metrics.sql
                     |                                     |
   +---------+-------+-------+----------+          sql/01 cohorts, 02 funnel,
   |         |               |          |          03 percentiles, 05 RFM,
descriptive hypothesis  experiment   regression    06 data-quality checks
 CLT, CIs,  t/Welch/MWU, power, SRM,  OLS, logit,          |
 bootstrap  chi2, FDR,   CUPED, delta  diagnostics,        |
            peeking      guardrails   confounding          |
   |         |               |          |      ml.py       |
   +---------+-------+-------+----------+  classifier,     |
                     |                     k-means RFM     |
        report.py -> reports/ab_test_decision_memo.md      |
        plots.py  -> reports/figures/*.png (gitignored)    |
        scripts/build_notebooks.py -> notebooks/01..07 <---+
```

## Tech stack

| Tool | Why it is used | Alternatives |
|---|---|---|
| Python 3.10+ | lingua franca of DS/DE | R, Scala |
| pandas / NumPy | tabular wrangling, vector maths | Polars |
| SciPy | distributions, classic tests | statsmodels only |
| statsmodels | regression, diagnostics, power | linearmodels, R |
| scikit-learn | ML pipelines, CV, k-means | XGBoost, PyTorch |
| DuckDB | in-process OLAP SQL on files | Postgres, BigQuery |
| matplotlib | static figures | seaborn, plotly |
| nbformat/nbclient | generated, executed notebooks | jupytext |
| pytest / ruff | tests and lint | unittest, flake8 |
| GitHub Actions | CI: lint, tests, end-to-end | GitLab CI |
| Docker Compose | optional reproducible env + Lab | conda, devcontainer |

## How it works (data flow)

1. **Generate** (`synth.py`): 40,025 users (25 are bots), 463k sessions, 1.0M
   funnel events, 27.7k orders. Users get latent spend/engagement traits, a
   loyalty flag (the confounder) and a deterministic md5-hash variant.
   Treatment raises the checkout -> purchase step by 10% relative and page load
   by 3% during July 1-28, 2026.
2. **Load with a contract** (`io.py`): explicit dtypes; missing columns fail.
3. **Clean** (`cleaning.py` / `sql/00_staging.sql`): drop 55 duplicate orders,
   remove 25 bots (log-scale IQR fence), label missing devices, flag bulk
   orders, keep MCAR-missing order values out of value metrics. Every step is
   logged.
4. **Metric layer** (`metrics.py` = `sql/04_*.sql`): one row per assigned user,
   outcomes counted only after assignment, CUPED covariates from 56 days
   before the start. Parity-tested.
5. **Inference** (`descriptive.py`, `hypothesis.py`): CLT by simulation,
   t/Wilson/bootstrap CIs, coverage checks, tests, error rates, peeking,
   multiple-testing corrections.
6. **A/B analysis** (`experiment.py`): power, SRM, balance, z-test, CUPED,
   delta-method and cluster-bootstrap guardrails, segments with Holm, and a
   pre-registered decision rule.
7. **Memo** (`report.py`): `reports/ab_test_decision_memo.md`, generated.
8. **Regression and ML** (`regression.py`, `ml.py`): confounding demo,
   diagnostics, logistic odds ratios and marginal effects, leakage-safe
   classifier, RFM k-means.
9. **SQL analytics** (`sql/`): cohorts, funnels, percentiles, RFM, DQ checks.

## Quickstart

### Without Docker

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
make data      # ~15 s: writes data/raw/*.csv.gz (deterministic, seed 42)
make run       # ~15 s: analysis + memo + figures
make test      # ~20 s: 73 tests
make sql       # print every DuckDB query result
make notebooks-exec   # rebuild + execute notebooks/01..07
```

Without `make`: `PYTHONPATH=src python scripts/generate_data.py`, then
`PYTHONPATH=src python scripts/run_analysis.py`, then `pytest -q`.

Expected output of `make run` (abridged):

```
4. A/B test
  n per variant: {'control': 13819, 'treatment': 14072}; SRM p=0.130
  required n/group: 10,185; achieved power 90%
  conversion: control 17.40% vs treatment 18.96%; diff +1.56 pp [+0.66, +2.47], p=0.00071
  CUPED revenue variance reduction: 10.0%; conversion: 6.8%
  guardrail aov                +7.5% [-0.2%, +15.2%] -> pass
  guardrail return_rate        -9.3% [-24.7%, +6.1%] -> pass
  guardrail p95_page_load_ms   +3.2% [+2.1%, +4.3%] -> pass
  DECISION: SHIP
5. Regression
  coupon effect on order value: naive -4.0%, adjusted -13.2%
6. Intro ML
  test @ threshold 0.22: precision 0.38, recall 0.36, F1 0.37, ROC AUC 0.677
```

### With Docker

```bash
cp .env.example .env            # then change JUPYTER_TOKEN
docker compose run --rm --build pipeline   # generate + analyse + test
docker compose up --build lab              # JupyterLab at http://localhost:8888
```

Tip: the data is small, so `OMP_NUM_THREADS=1` (set by the Makefile, CI and
Dockerfile) is the fastest setting and avoids thread oversubscription on
shared runners.

## Repo structure

```
.
|-- README.md                      this file
|-- Makefile                       setup, data, run, sql, test, lint, notebooks, docker
|-- requirements*.txt, pyproject.toml   dependencies, package + pytest/ruff config
|-- Dockerfile, docker-compose.yml, .env.example   optional container setup
|-- .github/workflows/ci.yml       lint + tests + end-to-end on GitHub Actions
|-- src/shopstats/
|   |-- config.py                  paths, seed, pre-registered experiment design
|   |-- synth.py                   synthetic data generator (ground truth)
|   |-- io.py                      typed loading (mini data contract)
|   |-- cleaning.py                EDA helpers, outliers, missingness, cleaning
|   |-- metrics.py                 metric layer: user-level experiment table
|   |-- descriptive.py             descriptive stats, CLT, CIs, bootstrap
|   |-- hypothesis.py              tests, error rates, peeking, corrections
|   |-- experiment.py              power, SRM, CUPED, delta method, decision
|   |-- report.py                  decision memo renderer
|   |-- regression.py              OLS, diagnostics, confounding, logistic
|   |-- ml.py                      classifier, CV, metrics, RFM k-means
|   |-- sql_analytics.py           DuckDB runner for sql/
|   |-- plots.py                   figures (PNG, gitignored)
|   `-- pipeline.py                end-to-end orchestration
|-- sql/00..06_*.sql               staging, cohorts, funnel, percentiles,
|                                  metric table, RFM, data-quality checks
|-- scripts/                       generate_data, run_analysis, run_sql,
|                                  build_notebooks
|-- notebooks/01..07_*.ipynb       generated + executed teaching notebooks
|-- tests/                         73 pytest tests (stats verified by simulation)
|-- reports/ab_test_decision_memo.md   generated decision memo (committed)
`-- docs/                          11 learning docs + INTERVIEW_PREP.md
```

## What you'll learn (read in this order)

1. [Data, measurement and descriptive statistics](docs/01-data-and-descriptive-statistics.md) -
   scales, location/spread/shape, EDA, missingness (MCAR/MAR/MNAR), outliers,
   correlation.
2. [Probability and distributions](docs/02-probability-and-distributions.md) -
   rules, Bayes and base rates, expectation/variance algebra, common
   distributions, heavy tails, simulation.
3. [Sampling, CLT and confidence intervals](docs/03-sampling-clt-and-confidence-intervals.md) -
   SE vs SD, CLT by simulation, t/Wilson/bootstrap intervals, coverage,
   Simpson's paradox.
4. [Hypothesis testing](docs/04-hypothesis-testing.md) - p-values, errors and
   power, choosing tests, multiple testing, p-hacking, peeking, causation.
5. [Experimentation and A/B testing](docs/05-experimentation-and-ab-testing.md) -
   design, hashing, power, SRM, CUPED, delta method, guardrails, decisions.
6. [Metrics design](docs/06-metrics-design.md) - north star, metric trees,
   guardrails, sensitivity, Goodhart, metric specs.
7. [Regression](docs/07-regression.md) - OLS, interpretation, confounding,
   diagnostics, logistic regression, regression adjustment.
8. [Intro machine learning](docs/08-intro-machine-learning.md) - framing,
   leakage, CV, metrics, thresholds, k-means and RFM.
9. [Data engineering for data science](docs/09-data-engineering-for-data-science.md) -
   event logging, data contracts, metric layers, experimentation platforms.
10. [SQL for analytics](docs/10-sql-for-analytics.md) - cohorts, funnels,
    percentiles, window functions, pitfalls.
11. [Glossary](docs/11-glossary.md).
12. [Interview prep](docs/INTERVIEW_PREP.md) - scripts, 30 Q&As, brain-teasers,
    system design, cheat sheet.

Each doc ends with a "Check yourself" quiz with answers. Pair each with its
notebook in `notebooks/`.

## Production considerations

- **Scale**: move the metric layer to the warehouse (dbt + semantic layer),
  pre-aggregate at user x day grain, compute per-arm sufficient statistics in
  SQL, use mergeable sketches for percentiles and a Poisson bootstrap for
  quantile CIs. The Python stats code then handles kilobytes, not terabytes.
- **Cost**: incremental models partitioned by date; compute each metric once
  per day for all experiments; avoid re-scanning raw events.
- **Security and privacy**: pseudonymous user ids, PII kept out of analytics
  tables, consent flags respected in exposure logging, minimum group sizes in
  segment reports, no credentials in code (`.env.example` only has placeholders).
- **Monitoring**: SRM and data-quality checks as pipeline gates; per-arm event
  volume alerts; freshness SLAs; A/A tests on a schedule; drift monitoring for
  the ML model.
- **Governance**: pre-registration in version control, metric definitions with
  owners and versions, generated (not hand-copied) decision memos.

### Next steps / extensions

- Sequential testing (O'Brien-Fleming alpha spending or mSPRT) with a
  simulation showing controlled error under daily looks.
- Triggered analysis using counterfactual exposure at checkout render.
- CUPAC: ML-predicted covariates for stronger variance reduction.
- Bayesian A/B analysis (Beta-Binomial) next to the frequentist memo.
- Heterogeneous treatment effects (interaction tests, causal forests).
- Port the metric layer to dbt with tests and a semantic layer; run on
  Parquet in object storage.
- Survival analysis for time-to-second-order.

## How to talk about this in an interview

Lead with the decision and the trust checks, then the data-engineering
choices: "A one-page checkout lifted conversion by 1.56 points (CI 0.66-2.47)
with no guardrail breaches, so the pre-registered rule says ship. Before
reading that, I verified no sample-ratio mismatch and balanced pre-period
covariates; the metric table is defined once and parity-tested between SQL and
Python; CUPED cut variance 10% using pre-period data I materialised; ratio
guardrails use the delta method at the user level." Then be ready to go deep on
any box in the diagram. Full scripts, 30 model answers, brain-teasers and a
system-design walkthrough are in [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md).

## License

MIT - see [LICENSE](LICENSE). All data is synthetic; the company is fictional.

"""Build the teaching notebooks in notebooks/ from the source modules.

Notebooks are GENERATED, not hand-edited: the logic lives in src/shopstats (tested),
and each notebook is a narrated tour that calls it. This keeps notebooks thin,
reviewable in diffs, and impossible to drift from the tested code.

Usage:
    python scripts/build_notebooks.py            # write notebooks (no outputs)
    python scripts/build_notebooks.py --execute  # also run them (needs ipykernel)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """\
import os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")  # small data: one thread is fastest
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams["figure.dpi"] = 72  # keep committed notebooks small
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:,.4f}".format)

from shopstats.io import load_raw
from shopstats.cleaning import clean_all
raw = load_raw()            # generates data/raw/*.csv.gz on first run (deterministic)
clean = clean_all(raw)
print("\\n".join(clean.log))"""

MD, PY = new_markdown_cell, new_code_cell

NOTEBOOKS: dict[str, list] = {
    "01_eda_and_cleaning.ipynb": [
        MD("# 01 - Exploratory data analysis and cleaning\n\n"
           "Theory: `docs/01-data-and-descriptive-statistics.md`. Code: `src/shopstats/cleaning.py`.\n\n"
           "Goal: understand the raw tables of the fictional store *Northwind Threads* before "
           "any statistics. EDA answers: what is a row? what types are the columns? what is "
           "missing, duplicated, impossible or extreme?"),
        PY(SETUP),
        MD("## 1. What does a row mean? (grain)\n\nAlways state the grain first: one row per "
           "user, per session, per event, per order, per assignment."),
        PY("for name, df in raw.items():\n    print(f\"{name:<12} {len(df):>9,} rows  \"\n"
           "          f\"columns: {', '.join(df.columns)}\")"),
        PY("raw['users'].head()"),
        MD("## 2. Measurement scales\n\n- nominal: `country`, `acquisition_channel`\n"
           "- ordinal: (none raw; RFM scores in `sql/05_rfm.sql` are ordinal)\n"
           "- interval: dates (differences meaningful, no true zero)\n"
           "- ratio: `order_value`, `pages_viewed`, `page_load_ms`\n"
           "- binary: `is_loyalty_member`, `is_returned`"),
        PY("raw['users'].dtypes"),
        MD("## 3. Missingness: how much, and which mechanism?\n\n"
           "MCAR = unrelated to anything; MAR = explained by observed columns; MNAR = depends on "
           "the missing value itself. We can test MCAR vs MAR by comparing missing rates across "
           "groups."),
        PY("from shopstats.cleaning import missingness_report, missingness_by_group\n"
           "missingness_report(raw['users'])"),
        PY("missingness_by_group(raw['users'], 'age', 'acquisition_channel')"),
        MD("Social signups skip `age` ~3.5x more often -> **MAR**, not MCAR. Mean-imputing age "
           "would bias any age analysis toward non-social users."),
        PY("missingness_report(raw['orders'])"),
        MD("`coupon_code` is missing by design (no coupon used) - *structural* missingness, "
           "which means 'not applicable', not 'unknown'. `order_value` has a small MCAR loss "
           "from a logging bug."),
        MD("## 4. Duplicates\n\nPipelines with at-least-once delivery produce duplicate rows. "
           "Check the declared primary key."),
        PY("o = raw['orders']\nprint('duplicate order_id rows:', o['order_id'].duplicated().sum())\n"
           "o[o['order_id'].duplicated(keep=False)].sort_values('order_id').head(6)"),
        MD("## 5. Distributions and skew"),
        PY("from shopstats.descriptive import describe_numeric\n"
           "describe_numeric(clean.orders['order_value'])"),
        PY("from shopstats.plots import order_value_distribution\n"
           "order_value_distribution(clean.orders['order_value']);"),
        MD("Mean > median and skew >> 0: a long right tail. Medians and percentiles describe "
           "it better; a log transform makes it roughly symmetric."),
        MD("## 6. Outliers: IQR vs z-score vs robust z"),
        PY("from shopstats.cleaning import iqr_outliers, zscore_outliers, robust_zscore_outliers\n"
           "v = clean.orders['order_value'].dropna()\n"
           "pd.Series({\n"
           "    'IQR k=1.5 (raw scale)': iqr_outliers(v).mean(),\n"
           "    'IQR k=3 (log scale)': iqr_outliers(np.log(v), 3).mean(),\n"
           "    'z > 3 (raw scale)': zscore_outliers(v).mean(),\n"
           "    'robust z > 3.5 (log scale)': robust_zscore_outliers(np.log(v)).mean(),\n"
           "}).map('{:.2%}'.format)"),
        MD("On a skewed variable the raw-scale IQR rule flags many legitimate big orders. "
           "Decide on the scale where the data is roughly symmetric, and **flag, don't "
           "delete**: an outlier is often the most interesting row."),
        PY("sess = raw['sessions'].groupby('user_id').size()\n"
           "print(sess.describe())\nprint('bots flagged:', len(clean.bot_user_ids))\n"
           "sess.sort_values().tail(8)"),
        MD("## 7. Correlations: Pearson vs Spearman"),
        PY("from shopstats import metrics\nfrom shopstats.descriptive import correlations\n"
           "users = metrics.experiment_user_table(clean)\n"
           "c = correlations(users, ['pre_revenue', 'pre_sessions', 'revenue', 'sessions', "
           "'tenure_days'])\nc['pearson'].round(2)"),
        PY("c['spearman'].round(2)"),
        MD("Spearman (ranks) is robust to the heavy revenue tail; a big gap between the two "
           "usually means outliers or a non-linear monotonic relation.\n\n"
           "## Cleaning log\n\nEvery decision is recorded (`clean.log`) so that the analysis "
           "is auditable - see the decision table at the top of `cleaning.py`."),
    ],
    "02_inference_clt_and_confidence_intervals.ipynb": [
        MD("# 02 - Sampling, the CLT and confidence intervals\n\n"
           "Theory: `docs/03-sampling-clt-and-confidence-intervals.md`. "
           "Code: `src/shopstats/descriptive.py`."),
        PY(SETUP),
        MD("## 1. The Central Limit Theorem, by simulation\n\n"
           "Treat all order values as a 'population'. Draw many samples of size n and look at "
           "the distribution of their means."),
        PY("from shopstats.descriptive import clt_table\nfrom shopstats.plots import clt_panel\n"
           "pop = clean.orders['order_value'].dropna().to_numpy()\n"
           "clt_panel(pop, (1, 5, 30, 200));"),
        PY("clt_table(pop, ns=(2, 10, 30, 100, 500))"),
        MD("The standard error matches sigma/sqrt(n), and the skew of the sample means "
           "shrinks toward 0. Note n=30 is **not** magic: with this heavy tail the means are "
           "still visibly skewed at n=30."),
        MD("## 2. Confidence intervals"),
        PY("from shopstats.descriptive import mean_ci, proportion_ci, bootstrap_ci\n"
           "v = clean.orders['order_value'].dropna()\n"
           "print('mean, t-interval:     ', mean_ci(v))\n"
           "print('median, bootstrap:    ', bootstrap_ci(v, np.median, n_boot=2000))\n"
           "print('p95, bootstrap:       ', bootstrap_ci(v, lambda x: np.quantile(x, .95), "
           "n_boot=1000))\n"
           "ret = clean.orders['is_returned']\n"
           "print('return rate, Wilson:  ', proportion_ci(int(ret.sum()), len(ret)))"),
        MD("## 3. What does '95%' mean? Coverage by simulation"),
        PY("from shopstats.descriptive import ci_coverage\n"
           "p, n = 0.02, 60\n"
           "for method in ('wald', 'wilson'):\n"
           "    cov = ci_coverage(lambda rng: proportion_ci(int(rng.binomial(n, p)), n, "
           "method=method), p, n_sims=3000)\n"
           "    print(f'{method:<7} coverage for p={p}, n={n}: {cov:.1%}')"),
        MD("The Wald interval promises 95% but delivers far less for rare events; Wilson keeps "
           "its promise. This is checked in `tests/test_descriptive.py`."),
        PY("rng = np.random.default_rng(0)\ntrue_mean = pop.mean()\n"
           "fig, ax = plt.subplots(figsize=(7, 4))\nmiss = 0\n"
           "for i in range(50):\n"
           "    ci = mean_ci(rng.choice(pop, 200))\n"
           "    hit = ci.contains(true_mean)\n    miss += not hit\n"
           "    ax.plot([ci.low, ci.high], [i, i], color='#257de0' if hit else '#f47230', lw=2)\n"
           "ax.axvline(true_mean, color='#191919', ls='--')\n"
           "ax.set_title(f'50 intervals from 50 samples: {miss} miss the true mean')\n"
           "ax.set_yticks([]);"),
        MD("## 4. Simpson's paradox"),
        PY("from shopstats.descriptive import simpsons_paradox_example, simpsons_summary\n"
           "df = simpsons_paradox_example()\ndisplay(df)\nsimpsons_summary(df)"),
        MD("Within each device the new design wins, but pooled it loses - because the "
           "rollout was not randomized and the new design got mostly (low-converting) mobile "
           "traffic. Randomization is what removes this problem in A/B tests."),
    ],
    "03_hypothesis_testing.ipynb": [
        MD("# 03 - Hypothesis testing\n\nTheory: `docs/04-hypothesis-testing.md`. "
           "Code: `src/shopstats/hypothesis.py`."),
        PY(SETUP),
        PY("from shopstats import hypothesis as h, metrics\n"
           "users = metrics.experiment_user_table(clean)\n"
           "c, t = (users[users.variant == v] for v in ('control', 'treatment'))"),
        MD("## 1. The same question, several tests\n\nIs revenue per user different between "
           "the variants?"),
        PY("rows = []\nfor name, r in [\n"
           "    ('Welch t (means, unequal var)', h.welch_ttest(c.revenue, t.revenue)),\n"
           "    ('Student t (means, equal var)', h.student_ttest(c.revenue, t.revenue)),\n"
           "    ('Mann-Whitney U (ranks)', h.mann_whitney(c.revenue, t.revenue)),\n"
           "]:\n    rows.append({'test': name, 'statistic': r.statistic, 'p_value': r.p_value, "
           "'effect': r.effect})\npd.DataFrame(rows)"),
        MD("Mann-Whitney's effect is P(random treatment user > random control user); with ~80% "
           "zeros it mostly measures *whether* people bought, not how much."),
        PY("zt = h.two_proportion_ztest(int(c.converted.sum()), len(c), int(t.converted.sum()), "
           "len(t))\n"
           "table = pd.crosstab(users.variant, users.converted)\nchi = "
           "h.chi_square_independence(table)\n"
           "print(table)\nprint(f'z = {zt.statistic:.3f}, z^2 = {zt.statistic**2:.3f}, "
           "chi2 = {chi.statistic:.3f}, p = {zt.p_value:.2e}')"),
        MD("## 2. Type I error, power and the p-value distribution"),
        PY("p = h.p_value_distribution_under_null(n_sims=2000)\n"
           "plt.hist(p, bins=20, color='#257de0', edgecolor='white')\n"
           "plt.title('p-values when H0 is true: uniform');\n"
           "print('share < 0.05:', (p < 0.05).mean())"),
        PY("for shift in (0.0, 0.2, 0.4):\n"
           "    rate = h.simulate_rejection_rate(lambda rng: (rng.normal(0, 1, 100), "
           "rng.normal(shift, 1, 100)), n_sims=1500)\n"
           "    label = 'type I error' if shift == 0 else 'power'\n"
           "    print(f'true shift {shift}: rejection rate {rate:.1%} ({label})')"),
        MD("## 3. Peeking"),
        PY("h.simulate_peeking(n_per_arm=5000, looks=10, n_sims=500)"),
        MD("Checking 10 times and stopping at the first p < 0.05 roughly quadruples the false "
           "positive rate in an A/A test. Fix the sample size in advance or use a sequential "
           "method."),
        MD("## 4. Multiple testing"),
        PY("rng = np.random.default_rng(7)\n"
           "pvals = np.r_[[0.0004, 0.003, 0.011], rng.uniform(0, 1, 17)]  # 3 real effects, 17 nulls\n"
           "df = pd.DataFrame({'raw': pvals, 'bonferroni': h.bonferroni(pvals), "
           "'holm': h.holm(pvals), 'bh_fdr': h.benjamini_hochberg(pvals)})\n"
           "print('discoveries at 0.05:')\n(df < 0.05).sum()"),
        MD("Bonferroni and Holm protect against ANY false positive (FWER) and pay with power; "
           "Benjamini-Hochberg controls the expected SHARE of false discoveries (FDR) and keeps "
           "more true effects. Pick the error you care about before looking."),
        PY("print(f'P(at least one false positive) with 20 null tests: "
           "{h.family_wise_error(20):.0%}')"),
    ],
    "04_ab_test_end_to_end.ipynb": [
        MD("# 04 - The checkout A/B test, end to end\n\n"
           "Theory: `docs/05-experimentation-and-ab-testing.md`, `docs/06-metrics-design.md`. "
           "Code: `src/shopstats/experiment.py`, output: `reports/ab_test_decision_memo.md`."),
        PY(SETUP),
        MD("## 1. Design: power analysis BEFORE the test"),
        PY("from shopstats import experiment as e\nfrom shopstats.config import EXP\n"
           "print(EXP)\nn = e.sample_size_two_proportions(EXP.baseline_conversion, "
           "EXP.baseline_conversion + EXP.mde_abs)\nprint(f'required users per group: {n:,}')"),
        PY("from shopstats.plots import power_curve\n"
           "power_curve(EXP.baseline_conversion, np.linspace(1000, 30000, 30).astype(int), "
           "(0.01, 0.015, 0.02));"),
        MD("## 2. Build the user-level metric table (unit = randomization unit)"),
        PY("from shopstats import metrics\nusers = metrics.experiment_user_table(clean)\n"
           "orders = metrics.experiment_orders(clean)\n"
           "sessions = metrics.experiment_sessions(clean)\n"
           "users.head()"),
        MD("## 3. Trust first: SRM and balance"),
        PY("counts = users.variant.value_counts()\nprint(counts)\ne.srm_check(counts.sort_index())"),
        PY("e.srm_check({'control': 14500, 'treatment': 13800})  # what a broken split looks like"),
        MD("## 4. Run the pre-registered analysis"),
        PY("rep = e.analyze_experiment(users, orders, sessions)\n"
           "print(rep.decision)\nrep.primary"),
        PY("rep.balance"),
        MD("## 5. CUPED"),
        PY("pd.Series(rep.cuped).round(4)"),
        PY("y = users.revenue.clip(upper=users.revenue.quantile(.999))\n"
           "x = users.pre_revenue.clip(upper=users.pre_revenue.quantile(.999))\n"
           "adj = e.cuped_adjust(y.to_numpy(), x.to_numpy())\n"
           "print(f'var raw {y.var():.1f} -> CUPED {adj.var():.1f}; "
           "mean raw {y.mean():.3f} -> CUPED {adj.mean():.3f}')"),
        MD("## 6. Guardrails and segments"),
        PY("pd.DataFrame([g.__dict__ for g in rep.guardrails])"),
        PY("rep.segments"),
        MD("## 7. The decision memo"),
        PY("from shopstats.report import render_memo\nfrom IPython.display import Markdown\n"
           "Markdown(render_memo(rep))"),
    ],
    "05_regression.ipynb": [
        MD("# 05 - Regression\n\nTheory: `docs/07-regression.md`. "
           "Code: `src/shopstats/regression.py`."),
        PY(SETUP),
        PY("from shopstats import regression as r, metrics\n"
           "of = r.order_model_frame(clean)\nof[['order_value', 'log_value', 'has_coupon', "
           "'is_loyalty_member', 'n_items', 'device']].head()"),
        MD("## 1. Linear regression and confounding\n\nQuestion from marketing: *do coupons "
           "make orders smaller?*"),
        PY("naive = r.fit_ols('log_value ~ has_coupon', of)\nprint(naive.summary().tables[1])"),
        PY("adj = r.fit_ols('log_value ~ has_coupon + is_loyalty_member + log_items + C(device)', "
           "of)\nprint(adj.summary())"),
        PY("demo = r.coupon_confounding_demo(of)\ndemo"),
        MD("Loyalty members use coupons ~2.7x more often AND spend more. The naive model mixes "
           "the two; adding the confounder isolates the coupon effect (a log-outcome "
           "coefficient b means roughly 100*(e^b - 1)% change)."),
        MD("## 2. Assumptions and diagnostics"),
        PY("r.raw_vs_log_diagnostics(of).round(3)"),
        PY("r.vif_table(of, ['has_coupon', 'is_loyalty_member', 'log_items'])"),
        PY("fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))\n"
           "idx = np.random.default_rng(0).choice(len(adj.resid), 2000, replace=False)\n"
           "ax[0].scatter(adj.fittedvalues.iloc[idx], adj.resid.iloc[idx], s=3, alpha=.4, "
           "color='#257de0')\n"
           "ax[0].axhline(0, color='#191919'); ax[0].set_title('residuals vs fitted')\n"
           "import scipy.stats as st\nst.probplot(adj.resid, plot=ax[1]); "
           "ax[1].set_title('Q-Q plot');"),
        MD("## 3. Regression adjustment in the experiment (CUPED's cousin)"),
        PY("users = metrics.experiment_user_table(clean)\nr.regression_adjusted_ate(users)"),
        MD("## 4. Logistic regression"),
        PY("logit = r.fit_logit(users)\nr.odds_ratio_table(logit).round(3)"),
        PY("r.marginal_effects(logit).round(4)"),
        MD("Odds ratios multiply odds, not probabilities. Average marginal effects translate "
           "the model back to percentage points, the unit stakeholders understand."),
    ],
    "06_intro_ml.ipynb": [
        MD("# 06 - Intro machine learning\n\nTheory: `docs/08-intro-machine-learning.md`. "
           "Code: `src/shopstats/ml.py`."),
        PY(SETUP),
        MD("## 1. Supervised: who will buy in the next 4 weeks?\n\nFeatures from BEFORE "
           "July 1, label from AFTER: no leakage."),
        PY("from shopstats import ml, metrics\nusers = metrics.experiment_user_table(clean)\n"
           "x, y = ml.conversion_dataset(users, clean)\nprint(x.shape, 'positive rate', "
           "round(y.mean(), 3))\nx.head()"),
        PY("res = ml.train_and_evaluate(x, y)\nres.cv.round(3)"),
        PY("pd.DataFrame({'threshold 0.5': res.test_default, 'tuned threshold': "
           "res.test_tuned}).round(3)"),
        MD("At threshold 0.5 the model predicts almost nobody buys: accuracy looks great "
           "(~83%, the same as always predicting 'no') while recall is under 10%. "
           "Imbalanced problems need PR-AUC, precision/recall and a threshold "
           "chosen for the business use."),
        PY("from shopstats.plots import roc_and_confusion\n"
           "roc_and_confusion(res.y_test, res.proba_test, res.threshold);\n"
           "print(f'lift in top 10%: {res.lift_top10:.1f}x')"),
        PY("res.coefficients.round(3)"),
        MD("## 2. Unsupervised: RFM segmentation with k-means"),
        PY("from shopstats.config import EXP\n"
           "rfm = ml.rfm_table(clean.orders, pd.Timestamp(EXP.start))\nrfm.describe()"),
        PY("k_table = ml.choose_k(ml.rfm_features(rfm))\nfrom shopstats.plots import k_selection\n"
           "k_selection(k_table);\nk_table"),
        PY("seg = ml.segment_customers(rfm, k=4)\nml.segment_profile(seg)"),
        MD("Silhouette prefers k=2, but 2 segments are not actionable. Choosing k=4 is a "
           "business decision informed by - not dictated by - the metric. Always profile "
           "clusters and sanity-check them against simple rules (`sql/05_rfm.sql`)."),
    ],
    "07_sql_analytics.ipynb": [
        MD("# 07 - SQL for analytics with DuckDB\n\nTheory: `docs/10-sql-for-analytics.md`. "
           "Queries: `sql/`. Code: `src/shopstats/sql_analytics.py`."),
        PY(SETUP.replace("raw = load_raw()", "raw = load_raw(tables=('users',))")
           .replace("clean = clean_all(raw)\nprint(\"\\n\".join(clean.log))", "")),
        PY("from shopstats import sql_analytics as sqla\ncon = sqla.connect()\n"
           "con.execute('SHOW TABLES').df()"),
        MD("## 1. Cohort retention"),
        PY("print((ROOT / 'sql' / '01_cohort_retention.sql').read_text())"),
        PY("cohorts = sqla.run_query(con, 'cohort_retention')\n"
           "m = sqla.retention_matrix(cohorts)\nm.round(3)"),
        PY("from shopstats.plots import retention_heatmap\nretention_heatmap(m);"),
        MD("## 2. Funnel by variant"),
        PY("sqla.run_query(con, 'checkout_funnel').T"),
        MD("Only `begin_checkout -> purchase` moves: exactly where the treatment acts. A "
           "funnel tells you *where* an effect happens; the A/B test tells you *whether*."),
        MD("## 3. Percentiles"),
        PY("sqla.run_query(con, 'percentiles')"),
        MD("## 4. The governed experiment metric table, in SQL"),
        PY("sqla.run_query(con, 'experiment_user_metrics').groupby('variant')"
           "[['converted', 'orders', 'revenue']].mean()"),
        MD("## 5. RFM (rule-based) and data-quality checks"),
        PY("sqla.run_query(con, 'rfm')"),
        PY("sqla.run_query(con, 'data_quality')"),
    ],
}


def build(execute: bool = False) -> list[Path]:
    NB_DIR.mkdir(exist_ok=True)
    paths = []
    for name, cells in NOTEBOOKS.items():
        nb = new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                     "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        if execute:
            from nbclient import NotebookClient

            os.environ.setdefault("OMP_NUM_THREADS", "1")
            NotebookClient(nb, timeout=900, kernel_name="python3",
                           resources={"metadata": {"path": str(NB_DIR)}}).execute()
        path = NB_DIR / name
        nbformat.write(nb, path)
        paths.append(path)
        print(f"wrote {path.relative_to(ROOT)}{' (executed)' if execute else ''}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    build(ap.parse_args().execute)

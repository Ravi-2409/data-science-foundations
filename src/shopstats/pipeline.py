"""End-to-end analysis: load -> clean -> EDA -> inference -> A/B -> regression
-> ML -> SQL -> memo + figures. Entry point: ``python scripts/run_analysis.py``.

Each step prints a short, readable section so the console output doubles as a
tour of the project.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shopstats import cleaning, descriptive, experiment, hypothesis, metrics, ml, regression
from shopstats import sql_analytics as sqla
from shopstats.config import EXP, REPORTS_DIR
from shopstats.io import load_raw
from shopstats.report import write_memo


def _h(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def run(make_figures: bool = True, out_dir: Path = REPORTS_DIR) -> dict:
    t0 = time.time()
    summary: dict = {}

    _h("1. Load & clean")
    raw = load_raw()
    for k, v in raw.items():
        print(f"  raw {k:<12} {len(v):>9,} rows")
    clean = cleaning.clean_all(raw)
    for line in clean.log:
        print(f"  - {line}")
    miss = cleaning.missingness_by_group(clean.users, "age", "acquisition_channel")
    print("  age missing by channel (MAR check):")
    print(miss.round(1).to_string().replace("\n", "\n    "))
    summary["clean_log"] = clean.log

    _h("2. Descriptive statistics & inference")
    ov = clean.orders["order_value"].dropna()
    d = descriptive.describe_numeric(ov)
    print(f"  order value: mean {d['mean']:.2f}, median {d['median']:.2f}, "
          f"skew {d['skew']:.1f}, p99 {d['p99']:.0f}")
    print(f"  mean 95% t-CI:        {descriptive.mean_ci(ov)}")
    print(f"  median bootstrap CI:  {descriptive.bootstrap_ci(ov, np.median, n_boot=2000)}")
    clt = descriptive.clt_table(ov.to_numpy(), seed=1)
    print("  CLT (skew of sample means shrinks as n grows):")
    print(clt.round(3).to_string().replace("\n", "\n    "))
    summary["order_value"] = {k: float(v) for k, v in d.items()}

    _h("3. Hypothesis testing toolbox")
    peek = hypothesis.simulate_peeking(n_sims=400, seed=3)
    print(f"  A/A false-positive rate, 1 look: {peek['false_positive_single_look']:.1%}; "
          f"10 peeks: {peek['false_positive_peeking']:.1%}")
    print(f"  P(>=1 false positive) across 20 metrics: {hypothesis.family_wise_error(20):.0%}")
    summary["peeking"] = peek

    _h("4. A/B test")
    users = metrics.experiment_user_table(clean)
    orders = metrics.experiment_orders(clean)
    sessions = metrics.experiment_sessions(clean)
    rep = experiment.analyze_experiment(users, orders, sessions)
    p = rep.primary
    print(f"  n per variant: {rep.n_per_variant}; SRM p={rep.srm['p_value']:.3f}")
    print(f"  required n/group: {rep.required_n_per_group:,}; achieved power {rep.achieved_power:.0%}")
    print(f"  conversion: control {p.control:.2%} vs treatment {p.treatment:.2%}; "
          f"diff {p.abs_diff * 100:+.2f} pp [{p.ci_low * 100:+.2f}, {p.ci_high * 100:+.2f}], "
          f"p={p.p_value:.2g}")
    print(f"  CUPED revenue variance reduction: {rep.cuped['var_reduction']:.1%}; "
          f"conversion: {rep.cuped['conv_var_reduction']:.1%}")
    for g in rep.guardrails:
        print(f"  guardrail {g.name:<18} {g.rel_change:+.1%} [{g.ci_low:+.1%}, {g.ci_high:+.1%}] "
              f"-> {g.status}")
    print(f"  DECISION: {rep.decision}")
    memo = write_memo(rep, out_dir / "ab_test_decision_memo.md")
    print(f"  memo written to {memo.relative_to(memo.parents[1])}")
    summary["experiment"] = {
        "n": rep.n_per_variant, "srm_p": rep.srm["p_value"], "decision": rep.decision,
        "conv_control": p.control, "conv_treatment": p.treatment, "diff": p.abs_diff,
        "ci": [p.ci_low, p.ci_high], "p_value": p.p_value,
        "required_n": rep.required_n_per_group, "cuped": rep.cuped,
        "guardrails": {g.name: g.status for g in rep.guardrails},
    }

    _h("5. Regression")
    of = regression.order_model_frame(clean)
    demo = regression.coupon_confounding_demo(of)
    print(f"  coupon use: loyal {demo.coupon_share_loyal:.0%} vs non-loyal "
          f"{demo.coupon_share_nonloyal:.0%} (confounder)")
    print(f"  coupon effect on order value: naive {demo.naive_pct:+.1%}, "
          f"adjusted {demo.adjusted_pct:+.1%}")
    ate = regression.regression_adjusted_ate(users)
    print("  treatment effect on revenue/user, plain vs regression-adjusted:")
    print(ate.round(4).to_string().replace("\n", "\n    "))
    logit = regression.fit_logit(users)
    ort = regression.odds_ratio_table(logit)
    print(f"  logistic: odds ratio for treatment {ort.loc['treatment', 'odds_ratio']:.3f} "
          f"[{ort.loc['treatment', 'or_ci_low']:.3f}, {ort.loc['treatment', 'or_ci_high']:.3f}]")
    summary["regression"] = {"naive_coupon": demo.naive_pct, "adjusted_coupon": demo.adjusted_pct}

    _h("6. Intro ML")
    x, y = ml.conversion_dataset(users, clean)
    clf = ml.train_and_evaluate(x, y)
    print("  5-fold CV on training data:")
    print(clf.cv.round(3).to_string().replace("\n", "\n    "))
    t = clf.test_tuned
    print(f"  test @ threshold {t['threshold']:.2f}: precision {t['precision']:.2f}, "
          f"recall {t['recall']:.2f}, F1 {t['f1']:.2f}, ROC AUC {t['roc_auc']:.3f}, "
          f"lift@top10% {clf.lift_top10:.1f}x")
    rfm = ml.rfm_table(clean.orders, pd.Timestamp(EXP.start))
    k_table = ml.choose_k(ml.rfm_features(rfm))
    seg = ml.segment_customers(rfm, k=4)
    print(f"  RFM customers: {len(rfm):,}; silhouette by k: "
          + ", ".join(f"k={k}:{s:.2f}" for k, s in k_table["silhouette"].items()))
    print(ml.segment_profile(seg).round(2).to_string().replace("\n", "\n    "))
    summary["ml"] = {"test": clf.test_tuned, "lift_top10": clf.lift_top10,
                     "silhouette": k_table["silhouette"].to_dict()}

    _h("7. SQL analytics (DuckDB)")
    con = sqla.connect()
    res = sqla.run_all(con)
    print(res["checkout_funnel"].to_string(index=False).replace("\n", "\n    "))
    dq = res["data_quality"]
    print("  data quality:", ", ".join(f"{r.check_name}={r.violations}" for r in dq.itertuples()))
    retention = sqla.retention_matrix(res["cohort_retention"])
    print("  retention week 1 / week 4 by cohort:")
    print(retention[[1, 4]].round(3).to_string().replace("\n", "\n    "))

    if make_figures:
        from shopstats import plots

        conv_ci = pd.DataFrame(
            {v: {"rate": i.estimate, "low": i.low, "high": i.high}
             for v, i in ((v, descriptive.proportion_ci(int(g["converted"].sum()), len(g)))
                          for v, g in users.groupby("variant"))}
        ).T
        figs = plots.save_all_figures(
            {"orders": clean.orders, "baseline": EXP.baseline_conversion, "conv_ci": conv_ci,
             "retention": retention, "k_table": k_table,
             "roc": (clf.y_test, clf.proba_test, clf.threshold)}
        )
        print(f"\n  {len(figs)} figures written to reports/figures/")

    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nDone in {time.time() - t0:.1f}s")
    return summary

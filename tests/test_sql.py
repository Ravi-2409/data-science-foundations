"""SQL and Python must agree: one metric, one definition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shopstats import metrics
from shopstats import sql_analytics as sqla


@pytest.fixture(scope="module")
def con(raw_dir):
    return sqla.connect(raw_dir)


def test_sql_metrics_match_python(con, clean):
    sql = sqla.run_query(con, "experiment_user_metrics").set_index("user_id").sort_index()
    py = metrics.experiment_user_table(clean).set_index("user_id").sort_index()
    assert list(sql.index) == list(py.index)
    for col in ["orders", "revenue", "valued_orders", "returned_orders", "pre_orders",
                "pre_revenue", "converted"]:
        np.testing.assert_allclose(sql[col].to_numpy(float), py[col].to_numpy(float),
                                   rtol=1e-9, err_msg=col)


def test_bots_and_duplicates_removed_in_staging(con, clean):
    bots = set(con.execute("SELECT user_id FROM stg_bots").df()["user_id"])
    assert bots == clean.bot_user_ids
    n = con.execute("SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM stg_orders").fetchone()[0]
    assert n == 0


def test_data_quality_errors_are_zero(con):
    dq = sqla.run_query(con, "data_quality")
    errors = dq[dq["severity"] == "error"]
    assert (errors["violations"] == 0).all(), errors


def test_funnel_is_monotonic(con):
    f = sqla.run_query(con, "checkout_funnel")
    for _, r in f.iterrows():
        steps = [r["sessions"], r["view_product"], r["add_to_cart"], r["begin_checkout"],
                 r["purchase"]]
        assert all(a >= b for a, b in zip(steps, steps[1:], strict=False))


def test_cohort_retention_is_a_rate(con):
    c = sqla.run_query(con, "cohort_retention")
    assert c["retention_rate"].between(0, 1).all()
    assert (c.groupby("cohort")["week_number"].min() == 0).all()
    m = sqla.retention_matrix(c)
    assert isinstance(m, pd.DataFrame) and m.shape[0] == 6


def test_percentiles_ordered(con):
    p = sqla.run_query(con, "percentiles")
    assert ((p["p50"] <= p["p90"]) & (p["p90"] <= p["p99"])).all()


def test_rfm_shares_sum_to_one(con):
    r = sqla.run_query(con, "rfm")
    assert r["revenue_share"].sum() == pytest.approx(1.0, abs=1e-3)

"""The metric layer: one governed definition per metric, computed in one place.

Data engineers usually own this layer. If "conversion" is defined in five
dashboards five different ways, experiments become unarguable. Here every metric
used by the A/B analysis is derived from the cleaned tables by ONE function, and
the same definitions exist in SQL in sql/04_experiment_user_metrics.sql (a test
checks that both agree, see tests/test_sql.py).

Unit of analysis = the randomization unit = the user. Each assigned user gets one
row, including users with zero orders (dropping them is a classic bug that
inflates conversion and breaks randomization).
"""

from __future__ import annotations

import pandas as pd

from shopstats.cleaning import CleanData
from shopstats.config import EXP, ExperimentConfig


def _window(exp: ExperimentConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(exp.start), pd.Timestamp(exp.end) + pd.Timedelta(days=1)


def experiment_user_table(clean: CleanData, exp: ExperimentConfig = EXP) -> pd.DataFrame:
    """One row per assigned user with outcome metrics and pre-period covariates.

    Outcomes are counted only AFTER each user's assignment time and inside the
    window. Pre-period covariates (for CUPED) come from the ``pre_period_days``
    before the experiment start, so they cannot be affected by the treatment.
    """
    start, end = _window(exp)
    pre_start = start - pd.Timedelta(days=exp.pre_period_days)
    a = clean.assignments[["user_id", "variant", "assigned_at"]].copy()

    o = clean.orders.merge(a[["user_id", "assigned_at"]], on="user_id", how="inner")
    post = o[(o["order_ts"] >= o["assigned_at"]) & (o["order_ts"] < end)]
    post_agg = post.groupby("user_id").agg(
        orders=("order_id", "nunique"),
        revenue=("order_value", lambda v: v.fillna(0).sum()),
        valued_orders=("order_value", "count"),
        returned_orders=("is_returned", "sum"),
    )

    pre = clean.orders[(clean.orders["order_ts"] >= pre_start) & (clean.orders["order_ts"] < start)]
    pre_agg = pre.groupby("user_id").agg(
        pre_orders=("order_id", "nunique"),
        pre_revenue=("order_value", lambda v: v.fillna(0).sum()),
    )
    s = clean.sessions
    pre_s = s[(s["session_start"] >= pre_start) & (s["session_start"] < start)]
    pre_sess = pre_s.groupby("user_id").size().rename("pre_sessions")
    post_s = s.merge(a[["user_id", "assigned_at"]], on="user_id")
    post_s = post_s[(post_s["session_start"] >= post_s["assigned_at"]) & (post_s["session_start"] < end)]
    sess = post_s.groupby("user_id").size().rename("sessions")

    u = clean.users.set_index("user_id")[
        ["signup_date", "is_loyalty_member", "primary_device", "country", "acquisition_channel"]
    ]
    df = (
        a.set_index("user_id")
        .join(post_agg)
        .join(pre_agg)
        .join(pre_sess)
        .join(sess)
        .join(u)
    )
    fill0 = ["orders", "revenue", "valued_orders", "returned_orders", "pre_orders",
             "pre_revenue", "pre_sessions", "sessions"]
    df[fill0] = df[fill0].fillna(0)
    int_cols = ["orders", "valued_orders", "returned_orders", "pre_orders", "pre_sessions",
                "sessions"]
    df[int_cols] = df[int_cols].astype(int)
    df["converted"] = (df["orders"] > 0).astype(int)
    df["tenure_days"] = (start - pd.to_datetime(df["signup_date"])).dt.days
    df["variant"] = df["variant"].astype(str)
    return df.reset_index()


def experiment_orders(clean: CleanData, exp: ExperimentConfig = EXP) -> pd.DataFrame:
    """Order-level rows for assigned users after assignment (for AOV / returns)."""
    start, end = _window(exp)
    a = clean.assignments[["user_id", "variant", "assigned_at"]]
    o = clean.orders.merge(a, on="user_id")
    o = o[(o["order_ts"] >= o["assigned_at"]) & (o["order_ts"] < end)].copy()
    o["variant"] = o["variant"].astype(str)
    return o


def experiment_sessions(clean: CleanData, exp: ExperimentConfig = EXP) -> pd.DataFrame:
    """Session-level rows for assigned users after assignment (for latency)."""
    _, end = _window(exp)
    a = clean.assignments[["user_id", "variant", "assigned_at"]]
    s = clean.sessions.merge(a, on="user_id")
    s = s[(s["session_start"] >= s["assigned_at"]) & (s["session_start"] < end)].copy()
    s["variant"] = s["variant"].astype(str)
    return s

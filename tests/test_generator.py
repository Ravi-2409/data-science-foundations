"""The generator is the 'ground truth'. Test that it plants what the docs promise."""

from __future__ import annotations

import numpy as np
import pandas as pd

from shopstats.config import EXP
from shopstats.synth import assign_variant, generate, hash_bucket
from tests.conftest import SMALL


def test_deterministic(small_dataset):
    again = generate(SMALL)
    for name, df in small_dataset.tables().items():
        pd.testing.assert_frame_equal(df, again.tables()[name], obj=name)


def test_schemas(small_dataset):
    assert {"user_id", "signup_date", "is_loyalty_member", "age"} <= set(small_dataset.users)
    assert {"order_id", "order_value", "coupon_code", "is_returned"} <= set(small_dataset.orders)
    assert set(small_dataset.events["event_name"]) == {
        "session_start", "view_product", "add_to_cart", "begin_checkout", "purchase"}


def test_planted_data_quality_issues(small_dataset):
    o = small_dataset.orders
    assert o["order_id"].duplicated().sum() > 0, "duplicates should be planted"
    assert o["order_value"].isna().sum() > 0, "MCAR missing values should be planted"
    u = small_dataset.users
    miss = u.groupby("acquisition_channel")["age"].apply(lambda s: s.isna().mean())
    assert miss["social"] > 2 * miss["organic"], "age should be MAR (social skips it)"
    counts = small_dataset.sessions.groupby("user_id").size()
    assert counts.max() > 10 * counts.quantile(0.99), "bots should be extreme outliers"


def test_hash_assignment_is_stable_and_balanced():
    assert assign_variant("exp", "u000001") == assign_variant("exp", "u000001")
    buckets = np.array([hash_bucket("exp", f"u{i}") for i in range(20_000)])
    share = (buckets < 5_000).mean()
    assert abs(share - 0.5) < 0.015
    # Different experiments -> independent assignments (salting).
    a = np.array([assign_variant("exp_a", f"u{i}") for i in range(5_000)])
    b = np.array([assign_variant("exp_b", f"u{i}") for i in range(5_000)])
    agreement = (a == b).mean()
    assert 0.45 < agreement < 0.55


def test_assignments_unique_and_in_window(small_dataset):
    a = small_dataset.assignments
    assert a["user_id"].is_unique
    assert (a["assigned_at"] >= pd.Timestamp(EXP.start)).all()
    assert (a["assigned_at"] < pd.Timestamp(EXP.end) + pd.Timedelta(days=1)).all()
    assert set(a["variant"]) == {"control", "treatment"}

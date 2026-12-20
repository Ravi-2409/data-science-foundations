from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from shopstats import metrics, ml


def test_classification_metrics_on_toy_example():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.6, 0.2, 0.1, 0.1, 0.05])
    r = ml.classification_report_at(y, p, 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 4)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["accuracy"] == pytest.approx(6 / 8)


def test_lift_at_top():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(1, 0, 10)
    assert ml.lift_at_top(y, p, 0.1) == pytest.approx(1 / 0.2)


def test_rfm_table():
    orders = pd.DataFrame({
        "user_id": ["a", "a", "b", "c"],
        "order_id": ["1", "2", "3", "4"],
        "order_ts": pd.to_datetime(["2026-06-01", "2026-06-20", "2026-05-01", "2026-07-05"]),
        "order_value": [10.0, 20.0, 5.0, 99.0],
    })
    rfm = ml.rfm_table(orders, pd.Timestamp("2026-07-01"))
    assert list(rfm.index) == ["a", "b"]  # c ordered after the snapshot: excluded
    assert rfm.loc["a"].tolist() == [11, 2, 30.0]


def test_silhouette_finds_true_k():
    x, _ = make_blobs(n_samples=1_500, centers=3, cluster_std=0.6, random_state=0)
    table = ml.choose_k(x, ks=range(2, 7))
    assert table["silhouette"].idxmax() == 3


def test_segments_get_unique_names():
    rng = np.random.default_rng(0)
    rfm = pd.DataFrame({"recency_days": rng.integers(0, 120, 800),
                        "frequency": 1 + rng.poisson(1, 800),
                        "monetary": rng.lognormal(4, 1, 800)})
    seg = ml.segment_customers(rfm, k=4)
    assert seg["segment"].nunique() == 4
    prof = ml.segment_profile(seg)
    assert prof["revenue_share"].sum() == pytest.approx(1.0)


def test_classifier_beats_baseline_without_leakage(clean):
    users = metrics.experiment_user_table(clean)
    x, y = ml.conversion_dataset(users, clean)
    # Leakage guard: no outcome-period columns among the features.
    assert not {"orders", "revenue", "converted", "sessions"} & set(x.columns)
    res = ml.train_and_evaluate(x, y)
    assert res.cv.loc["logistic_regression", "roc_auc_mean"] > res.cv.loc[
        "baseline_majority", "roc_auc_mean"]
    assert 0 <= res.test_tuned["precision"] <= 1

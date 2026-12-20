from __future__ import annotations

import numpy as np
import pandas as pd

from shopstats import cleaning


def test_iqr_bounds_known_values():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
    lo, hi = cleaning.iqr_bounds(s)
    # pandas linear quantiles: Q1=2.75, Q3=6.25, IQR=3.5
    assert lo == 2.75 - 1.5 * 3.5 and hi == 6.25 + 1.5 * 3.5


def test_zscore_masking_vs_robust():
    # Two huge outliers inflate the std so much that the plain z-score misses them
    # on a small sample ("masking"); the median/MAD version catches them.
    s = pd.Series([10, 11, 9, 10, 12, 10, 11, 9, 500, 520], dtype=float)
    assert cleaning.zscore_outliers(s, 3).sum() == 0
    assert cleaning.robust_zscore_outliers(s).sum() == 2


def test_winsorize_caps_but_keeps_n():
    s = pd.Series(np.arange(100, dtype=float))
    w = cleaning.winsorize(s, 0.05, 0.95)
    assert len(w) == 100 and w.max() <= s.quantile(0.95) and w.min() >= s.quantile(0.05)


def test_missingness_report_and_by_group():
    df = pd.DataFrame({"a": [1, None, 3, None], "g": ["x", "x", "y", "y"]})
    rep = cleaning.missingness_report(df)
    assert rep.loc["a", "pct_missing"] == 50
    by = cleaning.missingness_by_group(df, "a", "g")
    assert list(by["pct_missing"]) == [50, 50]


def test_flag_bots_only_flags_extremes():
    rows = [("u1", i) for i in range(2_000)] + [(f"r{i}", j) for i in range(200)
                                                for j in range(1 + i % 15)]
    sessions = pd.DataFrame(rows, columns=["user_id", "n"])
    assert cleaning.flag_bots(sessions) == {"u1"}


def test_clean_all_removes_duplicates_and_bots(clean, small_dataset):
    assert clean.orders["order_id"].is_unique
    assert len(clean.bot_user_ids) == 5
    assert not clean.sessions["user_id"].isin(clean.bot_user_ids).any()
    assert "unknown" in set(clean.sessions["device"].astype(str))
    assert clean.orders["is_bulk_outlier"].dtype == bool

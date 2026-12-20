"""Intro machine learning: a conversion classifier and RFM customer segmentation.

Theory: docs/08-intro-machine-learning.md. Notebook: notebooks/06_intro_ml.ipynb.

Two rules that matter more than the choice of algorithm:

* No leakage: features are computed only from data BEFORE the prediction time
  (the experiment start); the label is what happens AFTER it.
* Honest evaluation: preprocessing lives inside a Pipeline so cross-validation
  fits imputers/scalers on training folds only, and the test set is touched once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from shopstats.cleaning import CleanData

NUMERIC = ["pre_orders", "pre_revenue", "pre_sessions", "tenure_days", "age"]
CATEGORICAL = ["primary_device", "acquisition_channel", "country"]
BINARY = ["is_loyalty_member"]


# --------------------------------------------------------------- classification
def conversion_dataset(users: pd.DataFrame, clean: CleanData) -> tuple[pd.DataFrame, pd.Series]:
    """Features known at experiment start -> label 'converted during the test'.

    Uses CONTROL users only, so the label reflects business-as-usual behaviour
    and is not mixed with the treatment effect."""
    ctrl = users[users["variant"] == "control"]
    ages = clean.users.set_index("user_id")["age"]
    x = ctrl.set_index("user_id").join(ages)[NUMERIC + CATEGORICAL + BINARY].copy()
    x["is_loyalty_member"] = x["is_loyalty_member"].astype(int)
    for c in CATEGORICAL:
        x[c] = x[c].astype(str)
    y = ctrl.set_index("user_id")["converted"].astype(int)
    return x, y


def _preprocessor(scale: bool) -> ColumnTransformer:
    num_steps: list = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("bin", "passthrough", BINARY),
        ]
    )


def candidate_models(seed: int = 0) -> dict[str, Pipeline]:
    return {
        "baseline_majority": Pipeline([("prep", _preprocessor(False)),
                                       ("clf", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("prep", _preprocessor(True)),
                                         ("clf", LogisticRegression(max_iter=1000))]),
        "gradient_boosting": Pipeline([("prep", _preprocessor(False)),
                                       ("clf", HistGradientBoostingClassifier(
                                           max_depth=3, learning_rate=0.05, max_iter=200,
                                           random_state=seed))]),
    }


def cross_validate_models(x: pd.DataFrame, y: pd.Series, seed: int = 0, folds: int = 5) -> pd.DataFrame:
    """Stratified k-fold CV on the TRAINING data: mean and std of each score."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in candidate_models(seed).items():
        res = cross_validate(model, x, y, cv=cv, scoring=["roc_auc", "average_precision", "neg_brier_score"])
        rows.append(
            {
                "model": name,
                "roc_auc_mean": res["test_roc_auc"].mean(),
                "roc_auc_std": res["test_roc_auc"].std(),
                "pr_auc_mean": res["test_average_precision"].mean(),
                "brier_mean": -res["test_neg_brier_score"].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def classification_report_at(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Threshold-dependent metrics + the threshold-free ones, in one dict."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Pick the threshold that maximizes F1 (choose it on validation data!)."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def lift_at_top(y_true: np.ndarray, proba: np.ndarray, frac: float = 0.1) -> float:
    """Conversion rate in the top ``frac`` scored users / overall rate."""
    k = max(1, int(len(proba) * frac))
    top = np.argsort(-proba)[:k]
    return float(np.mean(np.asarray(y_true)[top]) / np.mean(y_true))


@dataclass
class ClassifierResult:
    cv: pd.DataFrame
    test_default: dict[str, float]
    test_tuned: dict[str, float]
    lift_top10: float
    chosen_model: str
    coefficients: pd.Series
    threshold: float
    y_test: np.ndarray
    proba_test: np.ndarray


def train_and_evaluate(x: pd.DataFrame, y: pd.Series, seed: int = 0) -> ClassifierResult:
    """Split -> CV on train -> pick threshold on a validation slice -> test once."""
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
    cv = cross_validate_models(x_tr, y_tr, seed)
    chosen = "logistic_regression"  # interpretable; GBM is compared in the CV table
    model = candidate_models(seed)[chosen]
    # Hold out a validation slice of the training data for threshold tuning.
    x_fit, x_val, y_fit, y_val = train_test_split(x_tr, y_tr, test_size=0.2, stratify=y_tr,
                                                  random_state=seed)
    model.fit(x_fit, y_fit)
    thr = best_f1_threshold(y_val.to_numpy(), model.predict_proba(x_val)[:, 1])
    model.fit(x_tr, y_tr)  # refit on all training data
    proba = model.predict_proba(x_te)[:, 1]
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values()
    return ClassifierResult(
        cv,
        classification_report_at(y_te.to_numpy(), proba, 0.5),
        classification_report_at(y_te.to_numpy(), proba, thr),
        lift_at_top(y_te.to_numpy(), proba, 0.1),
        chosen,
        coefs,
        thr,
        y_te.to_numpy(),
        proba,
    )


# -------------------------------------------------------------------- RFM + k-means
def rfm_table(orders: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Recency (days since last order), Frequency (orders), Monetary (revenue)
    for every customer with at least one valued order before ``snapshot``."""
    o = orders[(orders["order_ts"] < snapshot) & orders["order_value"].notna()]
    g = o.groupby("user_id").agg(last=("order_ts", "max"), frequency=("order_id", "nunique"),
                                 monetary=("order_value", "sum"))
    g["recency_days"] = (snapshot - g["last"]).dt.days
    return g[["recency_days", "frequency", "monetary"]]


def rfm_features(rfm: pd.DataFrame) -> np.ndarray:
    """log1p to tame skew, then standardize so no feature dominates distances."""
    x = np.log1p(rfm[["recency_days", "frequency", "monetary"]].to_numpy(float))
    return StandardScaler().fit_transform(x)


def choose_k(x: np.ndarray, ks: range = range(2, 9), seed: int = 0,
             sample: int = 4_000) -> pd.DataFrame:
    """Inertia (for the elbow plot) and silhouette score for each k."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(sample, len(x)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(x[idx], km.labels_[idx])})
    return pd.DataFrame(rows).set_index("k")


def segment_customers(rfm: pd.DataFrame, k: int = 4, seed: int = 0) -> pd.DataFrame:
    """Fit k-means and give each cluster a business-friendly name."""
    x = rfm_features(rfm)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    out = rfm.copy()
    out["cluster"] = km.labels_
    prof = out.groupby("cluster")[["recency_days", "frequency", "monetary"]].median()
    out["segment"] = out["cluster"].map(name_clusters(prof, rfm))
    return out


def name_clusters(prof: pd.DataFrame, rfm: pd.DataFrame) -> dict[int, str]:
    """Rule-based names from each cluster's median R, F, M vs the overall medians.

    Clustering finds groups; naming them is a human step. Rules keep it
    reproducible. Duplicate names get a numeric suffix."""
    med = rfm.median()
    names: dict[int, str] = {}
    for c, r in prof.iterrows():
        recent = r["recency_days"] <= med["recency_days"]
        repeat = r["frequency"] >= 2
        big = r["monetary"] >= med["monetary"]
        if recent and repeat and big:
            name = "Champions"
        elif repeat and big:
            name = "At-risk regulars"
        elif recent and big:
            name = "Promising big spenders"
        elif recent:
            name = "New small baskets"
        elif big:
            name = "Lapsed big spenders"
        else:
            name = "Hibernating"
        while name in names.values():
            name += "+"
        names[int(c)] = name
    return names


def segment_profile(seg: pd.DataFrame) -> pd.DataFrame:
    p = seg.groupby("segment").agg(
        customers=("frequency", "size"),
        median_recency=("recency_days", "median"),
        median_frequency=("frequency", "median"),
        median_monetary=("monetary", "median"),
        revenue_share=("monetary", "sum"),
    )
    p["revenue_share"] = p["revenue_share"] / p["revenue_share"].sum()
    return p.sort_values("median_monetary", ascending=False)

"""Linear and logistic regression with statsmodels, plus diagnostics.

Theory: docs/07-regression.md. Notebook: notebooks/05_regression.ipynb.

Three stories are told with these functions:

1. Confounding: "coupon orders are almost as big as full-price orders" (naive
   model) vs "a coupon makes the same customer's order ~12% smaller" (adjusted
   for loyalty membership, which drives both coupon use and spending).
2. Regression adjustment in experiments: revenue ~ treatment + pre_revenue is the
   regression cousin of CUPED and shrinks the treatment standard error.
3. Logistic regression: odds ratios and average marginal effects for conversion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from shopstats.cleaning import CleanData


def order_model_frame(clean: CleanData) -> pd.DataFrame:
    """Order-level modelling table: valued orders, bulk outliers removed."""
    o = clean.orders[clean.orders["order_value"].notna() & ~clean.orders["is_bulk_outlier"]]
    s = clean.sessions[["session_id", "device"]]
    u = clean.users[["user_id", "is_loyalty_member"]]
    df = o.merge(s, on="session_id").merge(u, on="user_id")
    df["log_value"] = np.log(df["order_value"])
    df["log_items"] = np.log(df["n_items"])
    df["has_coupon"] = df["has_coupon"].astype(int)
    df["is_loyalty_member"] = df["is_loyalty_member"].astype(int)
    df["device"] = df["device"].astype(str)
    return df


def fit_ols(formula: str, df: pd.DataFrame, robust: bool = True):
    """OLS with heteroskedasticity-robust (HC3) standard errors by default.

    Robust SEs keep the coefficient estimates and only fix the uncertainty, which
    is almost always the right default for observational business data."""
    model = smf.ols(formula, data=df)
    return model.fit(cov_type="HC3") if robust else model.fit()


@dataclass
class ConfoundingDemo:
    naive_coef: float
    adjusted_coef: float
    naive_pct: float  # exp(coef) - 1
    adjusted_pct: float
    coupon_share_loyal: float
    coupon_share_nonloyal: float


def coupon_confounding_demo(df: pd.DataFrame) -> ConfoundingDemo:
    """Compare the coupon coefficient with and without the confounder."""
    naive = fit_ols("log_value ~ has_coupon", df)
    adj = fit_ols("log_value ~ has_coupon + is_loyalty_member + log_items + C(device)", df)
    share = df.groupby("is_loyalty_member")["has_coupon"].mean()
    return ConfoundingDemo(
        float(naive.params["has_coupon"]),
        float(adj.params["has_coupon"]),
        float(np.expm1(naive.params["has_coupon"])),
        float(np.expm1(adj.params["has_coupon"])),
        float(share.get(1, np.nan)),
        float(share.get(0, np.nan)),
    )


def diagnostics(result, df: pd.DataFrame | None = None) -> dict[str, float]:
    """Assumption checks for a fitted OLS model.

    * Jarque-Bera: residual normality (matters for small-n inference only).
    * Breusch-Pagan: heteroskedasticity -> use robust SEs if p is small.
    * Durbin-Watson: autocorrelation of residuals (~2 = none); matters for time order.
    * max Cook's distance: single observations that move the fit a lot.
    * condition number: multicollinearity warning when large (> ~30 after scaling).
    """
    resid = result.resid
    jb_stat, jb_p, skew, kurt = jarque_bera(resid)
    bp = het_breuschpagan(resid, result.model.exog)
    infl = result.get_influence() if hasattr(result, "get_influence") else None
    cooks = infl.cooks_distance[0] if infl is not None else np.array([np.nan])
    return {
        "r2": float(result.rsquared),
        "adj_r2": float(result.rsquared_adj),
        "jarque_bera_p": float(jb_p),
        "resid_skew": float(skew),
        "resid_kurtosis": float(kurt),
        "breusch_pagan_p": float(bp[1]),
        "durbin_watson": float(durbin_watson(resid)),
        "max_cooks_distance": float(np.nanmax(cooks)),
        "n_cooks_gt_4_over_n": int((cooks > 4 / len(resid)).sum()),
        "condition_number": float(result.condition_number),
    }


def vif_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Variance inflation factors: how much a coefficient's variance is inflated
    by correlation with the other predictors. > 5-10 is a red flag."""
    x = sm.add_constant(df[cols].astype(float))
    return pd.DataFrame(
        {"vif": [variance_inflation_factor(x.to_numpy(), i) for i in range(1, x.shape[1])]},
        index=cols,
    )


def raw_vs_log_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Same predictors, raw vs log outcome: the log model behaves far better."""
    raw = fit_ols("order_value ~ has_coupon + is_loyalty_member + log_items + C(device)", df, False)
    log = fit_ols("log_value ~ has_coupon + is_loyalty_member + log_items + C(device)", df, False)
    return pd.DataFrame({"raw_value": diagnostics(raw), "log_value": diagnostics(log)})


def regression_adjusted_ate(users: pd.DataFrame) -> pd.DataFrame:
    """Treatment effect on revenue/user: plain difference vs adjusted for the
    pre-period covariate (ANCOVA). Same estimand, smaller standard error."""
    df = users.assign(
        treatment=(users["variant"] == "treatment").astype(int),
        revenue_c=users["revenue"].clip(upper=users["revenue"].quantile(0.999)),
        pre_revenue_c=users["pre_revenue"].clip(upper=users["pre_revenue"].quantile(0.999)),
    )
    rows = {}
    for label, f in (
        ("unadjusted", "revenue_c ~ treatment"),
        ("adjusted", "revenue_c ~ treatment + pre_revenue_c"),
    ):
        r = fit_ols(f, df)
        ci = r.conf_int().loc["treatment"]
        rows[label] = {"ate": r.params["treatment"], "se": r.bse["treatment"],
                       "ci_low": ci[0], "ci_high": ci[1], "p_value": r.pvalues["treatment"]}
    return pd.DataFrame(rows).T


def fit_logit(users: pd.DataFrame):
    """Logistic regression for user conversion during the experiment."""
    df = users.assign(
        treatment=(users["variant"] == "treatment").astype(int),
        loyal=users["is_loyalty_member"].astype(int),
        log_pre_orders=np.log1p(users["pre_orders"]),
        tenure_weeks=users["tenure_days"] / 7,
        device=users["primary_device"].astype(str),
    )
    return smf.logit(
        "converted ~ treatment + loyal + log_pre_orders + tenure_weeks + C(device)", data=df
    ).fit(disp=False)


def odds_ratio_table(result) -> pd.DataFrame:
    """exp(coef) = odds ratio; exp(CI) = its CI. OR 1.2 = odds 20% higher,
    holding the other predictors fixed (NOT probability 20% higher)."""
    ci = result.conf_int()
    return pd.DataFrame(
        {
            "coef": result.params,
            "odds_ratio": np.exp(result.params),
            "or_ci_low": np.exp(ci[0]),
            "or_ci_high": np.exp(ci[1]),
            "p_value": result.pvalues,
        }
    )


def marginal_effects(result) -> pd.DataFrame:
    """Average marginal effects: change in PROBABILITY per unit change, averaged
    over the sample. This is the number a product manager can use."""
    return result.get_margeff(at="overall").summary_frame()

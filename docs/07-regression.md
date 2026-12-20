# 07 - Regression: Linear, Logistic, Diagnostics and Confounding

> Code: `src/shopstats/regression.py`. Tests: `tests/test_regression.py`.
> Notebook: `notebooks/05_regression.ipynb`.

Regression is the Swiss-army knife of data science: it describes relationships,
adjusts for confounders, reduces variance in experiments and serves as the
first predictive model. A data engineer who can read a regression table
confidently is rare and valuable.

## 1. Linear regression in one picture

```
y = b0 + b1 x1 + b2 x2 + ... + error

 y |              .  /
   |          .   ./  .        OLS picks the line that minimises the
   |       .   . /.            sum of squared vertical distances
   |    .    ./   .            (residuals) between points and line.
   |  .   . /  .
   |    . /.
   +------------------ x
```

**Ordinary least squares (OLS)** chooses coefficients minimising
sum((y - y_hat)^2). Closed form: b = (X'X)^-1 X'y. Each coefficient bj is the
expected change in y for a one-unit change in xj **holding the other
predictors constant** - the phrase that makes regression a tool for
adjustment.

With statsmodels' formula API (`regression.fit_ols`):

```python
smf.ols("log_value ~ has_coupon + is_loyalty_member + log_items + C(device)",
        data=orders).fit(cov_type="HC3")
```

`C(device)` creates dummy variables with one level dropped as the reference
(desktop); each dummy coefficient is the difference vs desktop.

## 2. Reading the output

From notebook 05 (order-level, log of order value, n ~ 27,500):

```
                       coef     se
Intercept            3.9468  0.0090
has_coupon          -0.1414  0.0092
is_loyalty_member    0.2935  0.0082
log_items            0.7854  0.0078
C(device)[T.mobile]  0.0129  0.0084
R-squared            0.292
```

- **coef**: effect estimate. With a log outcome, a coefficient b means about
  100 x (e^b - 1)% change: coupon orders are e^-0.1414 - 1 = **-13.2%**
  smaller for the same customer type and basket size; loyalty members spend
  +34% more.
- **log-log** coefficients are **elasticities**: +1% items -> +0.79% value.
- **se**: standard error; **t = coef / se**; **p-value** tests b = 0.
- **95% CI**: coef +/- ~1.96 se.
- **R-squared**: share of variance explained (29%). Low R-squared does not mean
  a useless model for inference: the coupon effect is estimated precisely even
  though most variation in order value is unexplained individual taste.
- Mobile vs desktop: 0.013 +/- 0.016 - no detectable difference.

## 3. Confounding and omitted variable bias

Marketing asks: "Do coupons make orders smaller?"

```
naive     log_value ~ has_coupon                        coupon: -4.0%
adjusted  log_value ~ has_coupon + loyalty + items + ...  coupon: -13.2%
```

Why do they differ? Loyalty membership is a **confounder**:

```
             loyalty member
             /             \
   (+) more coupons     (+) bigger baskets
           |                    |
       has_coupon  ---?--->  order value
```

Loyalty members use coupons 41% of the time vs 15% for others, and they spend
more. In the naive model the coupon coefficient absorbs part of the loyalty
effect, making coupons look almost free. Formally, **omitted variable bias**:

```
bias = (effect of Z on Y) x (association between Z and X)
```

Here both are positive, so the naive estimate is biased upward (toward zero
from below). The generator's truth (`synth.py`) is a +3% basket effect minus a
10-20% discount, about -12.5% overall: the adjusted model recovers it. The
unit test builds an even stronger confounder where the naive coefficient
**flips sign** (`test_adjusting_for_confounder_recovers_truth`).

Limits of adjustment:

- It only removes bias from **measured** confounders.
- Do **not** adjust for **mediators** (variables on the causal path - e.g.,
  "items in cart" if the coupon causes people to add items) or **colliders**
  (common effects) - that introduces bias. Draw the causal graph first.
- Randomized experiments do not need adjustment for unbiasedness; they use it
  only for precision (section 7).

## 4. Assumptions (LINE) and diagnostics

| Assumption | Check | If violated |
|---|---|---|
| Linearity | residuals vs fitted | transform, splines |
| Independence | design, Durbin-Watson | cluster-robust SE |
| Normal errors | Q-Q, Jarque-Bera | large n: fine; bootstrap |
| Equal variance | Breusch-Pagan | robust (HC3) SE, log |

Plus: no perfect **multicollinearity**, and no overly **influential points**.

`regression.raw_vs_log_diagnostics` fits the same model on raw and log value:

```
                     raw_value  log_value
r2                       0.145      0.292
resid_skew               9.857      0.119
resid_kurtosis         196.5        3.67
breusch_pagan_p          0.000      0.488
max_cooks_distance       0.092      0.011
```

The raw model has wildly skewed, heteroskedastic residuals dominated by a few
huge orders; the log model is well behaved (no heteroskedasticity detected,
near-symmetric residuals) and explains twice the variance. Jarque-Bera rejects
normality for both - with 27,000 rows it rejects any tiny deviation, which is
why you read the **size** of skew/kurtosis, not the p-value, and why
normality barely matters for inference at large n (CLT on the coefficients).

Other diagnostics in `diagnostics()`:

- **Durbin-Watson** ~2 = no autocorrelation (relevant when rows are ordered in
  time).
- **Cook's distance**: influence of each row on the fit. The "4/n" rule flags
  hundreds of rows in big data; look at the largest values and at what those
  rows are, not at the count.
- **Condition number** / **VIF**: multicollinearity. VIF_j = 1 / (1 - R_j^2)
  where R_j^2 comes from regressing x_j on the other predictors. Here all VIFs
  are ~1.1. VIF > 5-10 means coefficients are unstable and their SEs inflated
  (`test_vif_flags_collinearity`). Collinearity does not bias predictions; it
  makes individual coefficients uninterpretable.

**Robust standard errors**: `fit_ols` defaults to HC3 heteroskedasticity-robust
SEs - same coefficients, honest uncertainty. When observations are grouped
(orders within users), use **cluster-robust** SEs by user.

## 5. Interactions and non-linearity

- **Interaction** `has_coupon * is_loyalty_member`: does the coupon effect
  differ for members? The coefficient on the product term is the difference in
  slopes.
- **Polynomials / splines** for curved relationships (tenure).
- **Log transforms** for multiplicative relationships (money).

Every extra term is another hypothesis; the multiple-testing warnings of doc 04
apply to regression too.

## 6. Logistic regression

For a binary outcome (converted), linear regression can predict probabilities
below 0 or above 1. Logistic regression models the **log-odds**:

```
log( p / (1 - p) ) = b0 + b1 x1 + ...        p = 1 / (1 + e^-(b0 + b1 x1 + ...))
```

Fitted by maximum likelihood (`regression.fit_logit`):

```
                coef   odds_ratio  95% CI           AME (pp)
treatment      0.106     1.112    [1.043, 1.184]    +1.45
loyal          0.441     1.555    [1.453, 1.663]    +6.06
log_pre_orders 1.369     3.933    [3.668, 4.216]   +18.80
tenure_weeks  -0.019     0.981    [0.977, 0.986]    -0.26
```

- **Odds ratio** = e^coef. OR 1.112 means treatment multiplies the **odds** of
  converting by 1.112 (+11.2% odds) holding the rest fixed. Odds are not
  probabilities: at p = 0.17, odds = 0.205; x1.112 -> 0.228 -> p = 0.186.
- **Average marginal effect (AME)**: the average change in **probability**
  (`regression.marginal_effects`). Treatment: +1.45 pp - close to the raw
  +1.56 pp difference, as it should be in a randomized test. Report AMEs to
  stakeholders; report ORs to statisticians.
- `log_pre_orders`: past buyers buy again - the same signal CUPED and the ML
  model exploit.
- Negative tenure effect: newer users are in their high-activity early weeks
  (doc 10, retention curves).

Evaluation of logistic models for **prediction** (AUC, calibration) is in
doc 08.

## 7. Regression in experiments: adjustment for precision

In a randomized test, regressing the outcome on the treatment dummy reproduces
the difference in means. Adding pre-treatment covariates leaves the estimate
unbiased but shrinks the SE (`regression.regression_adjusted_ate`):

```
              ate    se     ci                 p
unadjusted   3.90   1.08   [1.79, 6.01]   0.0003
adjusted     3.68   1.02   [1.68, 5.68]   0.0003
```

This is ANCOVA, the regression twin of CUPED (doc 05). Rules: only covariates
measured **before** assignment; pre-specify them; with unequal arm sizes or
heterogeneous effects, interact covariates (centred) with treatment (Lin's
estimator) to stay unbiased.

## 8. Regression vs machine learning

| Goal | Regression | ML |
|---|---|---|
| Explain / estimate effect | primary tool | partial (SHAP is not causal) |
| Predict accurately | baseline | usually better |
| Uncertainty of coefficients | yes | rarely |
| Needs causal thinking | yes | for features, leakage |

A logistic regression is both: in doc 08 the same model family is evaluated
purely on predictive performance.

## Common pitfalls

- Interpreting coefficients causally without a causal argument.
- Adjusting for mediators or colliders ("bad controls").
- Reading p-values of normality tests at large n.
- Using default (non-robust) SEs on heteroskedastic business data.
- Interpreting an odds ratio as a probability ratio.
- Extrapolating beyond the range of the data.

## Check yourself

1. In `log(value) = ... - 0.14 has_coupon`, what is the coupon effect in %?
2. Why does the naive coupon coefficient differ from the adjusted one?
3. Which assumption does Breusch-Pagan test, and what do you do if it fails?
4. VIF of 15 on two predictors: what breaks and what does not?
5. OR = 1.5 at baseline p = 0.10. What is the new probability?
6. In a randomized A/B test, why add pre-period revenue to the regression?
7. Should you control for "number of checkout page views" when estimating the
   effect of a checkout redesign on conversion?

**Answers**

1. e^-0.14 - 1 = -13%.
2. Loyalty confounds: it increases both coupon use and order value, so the
   naive coefficient mixes the loyalty effect into the coupon effect (omitted
   variable bias).
3. Constant error variance (homoskedasticity). Use robust SEs (HC3), transform
   the outcome (log), or model the variance.
4. Individual coefficients/SEs become unstable and hard to interpret;
   predictions and the joint effect are still fine.
5. Odds 0.111 x 1.5 = 0.167 -> p = 0.167 / 1.167 = 0.143.
6. Not for bias (randomization handles that) but for precision: it explains
   outcome variance unrelated to treatment, shrinking the SE.
7. No - it is a post-treatment mediator; conditioning on it removes part of the
   effect and can induce selection bias.

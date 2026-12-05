import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

"""
experiment_tools.py
Helper functions for analyzing randomized experiments.


Usage (put this file in the same folder as your notebook):

    from experiment_tools import balance_by_sample

    # treatment coded 1/0
    balance_by_sample(df, "T", ["age", "male", "region"])

    # treatment coded as text
    balance_by_sample(df, "Treatment", ["LocalService", "Desktop"],
                      treated="treatment", control="control")

    # several samples in one plot
    balance_by_sample({"Eligible": elig, "Ad shown": shown}, "Treatment",
                      ["LocalService", "Desktop"],
                      treated="treatment", control="control")
                      
"""
def balance_by_sample(samples, treatment_col, covariates, treated=1, control=0,
                      threshold=0.1, title="Covariate balance", name=None):
    """
    Love plot: standardized mean difference (treatment - control) for each covariate.

    samples       : a DataFrame, or a dict {"name": DataFrame} to compare several samples
    treatment_col : column that identifies the groups
    covariates    : list of columns to check (text/category columns become 0/1 dummies;
                    numbers stored as codes, e.g. region 1-5, should be converted first
                    with df["region"] = df["region"].astype("category"))
    treated, control : values of treatment_col for each group (default 1 and 0)
    threshold     : half-width of the "balanced" band (default 0.1)
    title         : plot title
    name          : label for the sample in the returned table (single DataFrame only)

    Returns a DataFrame with the SMD of every covariate in every sample.
    """
    # 0. Accept a single DataFrame as well as a dict of samples
    if isinstance(samples, pd.DataFrame):
        samples = {name or title: samples}

    # 1. Standardized mean difference (SMD) for every covariate, in every sample
    rows = []
    for sample_name, data in samples.items():
        X = pd.get_dummies(data[covariates], drop_first=True).astype(float)
        t1 = X[data[treatment_col] == treated]
        t0 = X[data[treatment_col] == control]
        if len(t1) == 0 or len(t0) == 0:
            raise ValueError(
                f"No rows for treated={treated!r} or control={control!r} in sample "
                f"'{sample_name}'. Values in '{treatment_col}': "
                f"{data[treatment_col].unique().tolist()}"
            )
        for col in X.columns:
            pooled_sd = np.sqrt((t1[col].var() + t0[col].var()) / 2)
            if pooled_sd == 0:          # variable is constant in this sample: nothing to compare
                continue
            smd = (t1[col].mean() - t0[col].mean()) / pooled_sd
            rows.append({"Sample": sample_name, "Variable": col, "SMD": smd})
    res = pd.DataFrame(rows)

    # 2. Plot: one row per covariate, one marker per sample
    fig, ax = plt.subplots(figsize=(8, 1 + 0.8 * res["Variable"].nunique()))
    variables = list(res["Variable"].unique())
    markers = ["o", "s", "^", "D", "v"]
    n = res["Sample"].nunique()
    for k, (sample_name, part) in enumerate(res.groupby("Sample", sort=False)):
        offset = (k - (n - 1) / 2) * 0.15        # small vertical shift so markers don't overlap
        y = [variables.index(v) + offset for v in part["Variable"]]
        ax.scatter(part["SMD"], y, s=70, marker=markers[k % len(markers)],
                   label=sample_name, zorder=3)
    ax.axvline(0, color="black", lw=1)
    ax.axvspan(-threshold, threshold, color="lightgray", alpha=0.3,
               label=f"±{threshold} (balanced)")
    ax.set_yticks(range(len(variables)), variables)
    limit = max(0.3, res["SMD"].abs().max() * 1.2)   # widen the axis if an SMD is large
    ax.set_xlim(-limit, limit)
    ax.set_title(title)
    if n > 1:                                   # several samples: legend identifies them
        ax.set_xlabel("Standardized mean difference (treatment  control)")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    else:                                       # one sample: no legend, explain the band in the label
        ax.set_xlabel(f"Standardized mean difference (treatment  control); "
                      f"gray band = ±{threshold}")
    plt.tight_layout()
    plt.show()
    return res

                     
                      

# ---------------------------------------------------------------------------
# Policy evaluation with AIPW (doubly robust) scores
#
#     from experiment_tools import policy_scores, policy_value, compare_policies
#
#     policy_value(rule, pred_0, pred_1, Y, T, p)            # one rule
#     rules.apply(policy_value, args=(pred_0, pred_1, Y, T, p)).T   # many rules
#     compare_policies(rule_A, rule_B, pred_0, pred_1, Y, T, p)    # A vs. B
#
#     rule   : 1 = treat, 0 = do not treat (one value per customer)
#     pred_0 : predicted outcome if NOT treated (model trained on another sample)
#     pred_1 : predicted outcome if treated     (model trained on another sample)
#     Y, T   : observed outcome and treatment (1/0) in the evaluation sample
#     p      : probability of treatment in the evaluation sample. Either
#              - one number, the same for everyone, e.g. T.mean()
#              - one value per customer, e.g. a propensity model's
#                predict_proba(X_test)[:, 1]
#     clip   : probabilities are kept inside [clip, 1 - clip] so that a few
#              customers with tiny probabilities cannot dominate the value
#
# For more than two actions (control, treat1, treat2, ...) use the *_multi
# versions at the end of this file.
# ---------------------------------------------------------------------------


def policy_scores(treat, pred_0, pred_1, Y, T, p, clip=0.01):
    """AIPW score for each customer: the term inside the brackets."""
    # Plain arrays, so inputs with different row labels (or lists) still work
    treat, pred_0, pred_1, Y, T = (np.asarray(v, dtype=float)
                                   for v in (treat, pred_0, pred_1, Y, T))
    p = np.asarray(p, dtype=float)                      # one number or one per customer
    if p.ndim > 0 and p.shape != T.shape:
        raise ValueError(f"p must be one number or one value per customer: "
                         f"got {p.size} values for {T.size} customers")
    p = np.clip(p, clip, 1 - clip)                      # avoid huge weights
    prediction = np.where(treat == 1, pred_1, pred_0)   # mu-hat of the action the rule recommends
    match      = (treat == T)                           # 1[T = pi(X)]: does the rule match what was received?
    prob       = np.where(T == 1, p, 1 - p)             # P(T | X): probability of what was received
    error      = Y - np.where(T == 1, pred_1, pred_0)   # Y - mu-hat of what was received
    return prediction + match * error / prob


def policy_value(treat, pred_0, pred_1, Y, T, p, clip=0.01):
    """AIPW value of a treatment rule, with standard error and 95% interval."""
    score = policy_scores(treat, pred_0, pred_1, Y, T, p, clip)
    value = score.mean()                                # (1/n) sum
    se    = score.std(ddof=1) / np.sqrt(len(score))     # sd / sqrt(n)
    return pd.Series({
        "% treated": np.mean(np.asarray(treat, dtype=float)),
        "value": value,
        "se": se,
        "CI 2.5%": value - 1.96 * se,
        "CI 97.5%": value + 1.96 * se,
    })


def compare_policies(rule_A, rule_B, pred_0, pred_1, Y, T, p, clip=0.01):
    """Difference in value A - B with paired standard error (same customers)."""
    d  = (policy_scores(rule_A, pred_0, pred_1, Y, T, p, clip)
          - policy_scores(rule_B, pred_0, pred_1, Y, T, p, clip))
    se = d.std(ddof=1) / np.sqrt(len(d))
    return pd.Series({
        "difference": d.mean(),
        "se": se,
        "t": d.mean() / se,
        "% disagree": np.mean(np.asarray(rule_A) != np.asarray(rule_B)),
    })


# ---------------------------------------------------------------------------
# Several actions: 0 = control, 1 = treatment 1, 2 = treatment 2, ...
#
#     policy_value_multi(rule, preds, Y, T, p)                       # one rule
#     rules.apply(policy_value_multi, args=(preds, Y, T, p)).T      # many rules
#     compare_policies_multi(rule_A, rule_B, preds, Y, T, p)        # A vs. B
#
#     rule  : action the rule recommends for each customer (0, 1, 2, ...)
#     preds : n x K table, column k = predicted outcome under action k
#             (models trained on another sample), e.g.
#             np.column_stack([m0.predict(X), m1.predict(X), m2.predict(X)])
#     Y, T  : observed outcome and action received (0, 1, 2, ...)
#     p     : probability of each action in the evaluation sample. Either
#             - K numbers, the same for everyone, e.g. [0.5, 0.25, 0.25]
#             - n x K table, one row per customer, e.g. a propensity
#               model's predict_proba(X_test)
#
# With two actions these give exactly the same results as the functions above
# (preds = [pred_0, pred_1] as columns, p = [1 - p, p]).
# ---------------------------------------------------------------------------


def policy_scores_multi(treat, preds, Y, T, p, clip=0.01):
    """AIPW score for each customer, any number of actions."""
    treat = np.asarray(treat, dtype=int)
    T     = np.asarray(T, dtype=int)
    Y     = np.asarray(Y, dtype=float)
    preds = np.asarray(preds, dtype=float)
    n, K  = preds.shape
    if max(treat.max(), T.max()) >= K or min(treat.min(), T.min()) < 0:
        raise ValueError(f"preds has {K} columns, so actions must be 0 to {K - 1}")
    p = np.asarray(p, dtype=float)
    if p.shape not in [(K,), (n, K)]:
        raise ValueError(f"p must be {K} probabilities or a table of {n} x {K}: "
                         f"got shape {p.shape}")
    p = np.clip(np.broadcast_to(p, (n, K)), clip, 1)   # avoid huge weights
    rows = np.arange(n)
    prediction = preds[rows, treat]     # mu-hat of the action the rule recommends
    match      = (treat == T)           # 1[T = pi(X)]: does the rule match what was received?
    prob       = p[rows, T]             # P(T | X): probability of what was received
    error      = Y - preds[rows, T]     # Y - mu-hat of what was received
    return prediction + match * error / prob


def policy_value_multi(treat, preds, Y, T, p, clip=0.01):
    """AIPW value of a rule with several actions, with standard error and 95% interval."""
    score = policy_scores_multi(treat, preds, Y, T, p, clip)
    value = score.mean()                                # (1/n) sum
    se    = score.std(ddof=1) / np.sqrt(len(score))     # sd / sqrt(n)
    treat = np.asarray(treat, dtype=int)
    K     = np.asarray(preds).shape[1]
    shares = {f"% action {k}": np.mean(treat == k) for k in range(K)}
    return pd.Series({
        **shares,
        "value": value,
        "se": se,
        "CI 2.5%": value - 1.96 * se,
        "CI 97.5%": value + 1.96 * se,
    })


def compare_policies_multi(rule_A, rule_B, preds, Y, T, p, clip=0.01):
    """Difference in value A - B with paired standard error (same customers)."""
    d  = (policy_scores_multi(rule_A, preds, Y, T, p, clip)
          - policy_scores_multi(rule_B, preds, Y, T, p, clip))
    se = d.std(ddof=1) / np.sqrt(len(d))
    return pd.Series({
        "difference": d.mean(),
        "se": se,
        "t": d.mean() / se,
        "% disagree": np.mean(np.asarray(rule_A) != np.asarray(rule_B)),
    })

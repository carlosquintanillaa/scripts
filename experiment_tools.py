import numpy as np
import pandas as pd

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

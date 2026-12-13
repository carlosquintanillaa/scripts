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
               label=f"+/-{threshold} (balanced)")
    ax.set_yticks(range(len(variables)), variables)
    limit = max(0.3, res["SMD"].abs().max() * 1.2)   # widen the axis if an SMD is large
    ax.set_xlim(-limit, limit)
    ax.set_title(title)
    if n > 1:                                   # several samples: legend identifies them
        ax.set_xlabel("Standardized mean difference (treatment - control)")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    else:                                       # one sample: no legend, explain the band in the label
        ax.set_xlabel(f"Standardized mean difference (treatment - control); "
                      f"gray band = +/-{threshold}")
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




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier


# ---------------------------------------------------------------------------
# Does the CATE model find real heterogeneity?  TOC curve and AUTOC (RATE)
#
#     from experiment_tools import toc_curve
#
#     toc_curve(model, X_train, T_train, Y_train, X_test, T_test, Y_test)     # one model
#     toc_curve({"LinearDML": m1, "CausalForest": m2},
#               X_train, T_train, Y_train, X_test, T_test, Y_test)           # several models
#     toc_curve(..., show_table=True)                                         # plot + table
#     toc_curve(..., propensity_score=LogisticRegression(max_iter=1000))      # observational data
#
#     models : fitted EconML model(s), trained on (Y_train, T_train, X_train)
#     X, T, Y: train = sample the models were fitted on; test = evaluation sample
#
# Requires econml (pip install econml).
# Default assumes a randomized experiment; pass propensity_score otherwise.
# ---------------------------------------------------------------------------


def toc_curve(models, X_train, T_train, Y_train, X_test, T_test, Y_test,
              n_boot=200, treatment=1, outcome_model=None,
              propensity_score=DummyClassifier(),
              seed=42, title="TOC curve in the test sample", name=None,
              show_table=False):
    """
    TOC curve and AUTOC (RATE) for one or several fitted CATE models.

    Each model ranks the test customers from highest to lowest predicted effect.
    For each share q, the TOC curve shows how much larger the effect is among
    the top q% of customers than among all customers:
        TOC(q) = average effect in the top q%  -  average effect of everyone.
      - High at the start and falling toward 0: the model's ranking works.
      - Flat near 0: the ranking is no better than random; targeting adds nothing.
    AUTOC is the area under the curve. AUTOC > 0 with p-value < 0.05 means
    there is real heterogeneity and the model captures it.

    Effects in the test sample are estimated with doubly robust (AIPW) scores,
    so the true effect of each customer is not needed. The TOC checks whether
    the ORDER is right, not whether the predicted effect SIZES are right, nor
    how many customers it pays to treat (that is the policy value).

    models        : a fitted EconML model, or a dict {"name": model} to compare several
    X_train, T_train, Y_train : data the models were fitted on. Used to set the
                    ranking cut-offs and to fit the nuisance models.
    X_test, T_test, Y_test    : evaluation sample (same X columns, same order)
    n_boot        : bootstrap repetitions for the confidence band
                    (default 200; use 1000 for final results)
    treatment     : value of T compared against control (default 1)
    outcome_model : sklearn regressor that predicts Y from X and T
                    (default GradientBoostingRegressor)
    propensity_score : sklearn classifier with predict_proba that predicts T from X
                    (default DummyClassifier() = the share treated,
                    the same for everyone, which is right for a randomized
                    experiment). For observational data or stratified
                    randomization, pass e.g. LogisticRegression(max_iter=1000)
                    or GradientBoostingClassifier().
    seed          : for reproducible results
    title         : plot title
    name          : label for the model in the table and legend (single model only)
    show_table    : False (default) = only the plot.
                    True = also show and return a table with AUTOC, standard error
                    and p-value for each model.

    With an estimated propensity score the results are valid only if X contains
    every variable that affects both treatment and outcome (no hidden
    confounders), and every customer had a real chance of either treatment
    (overlap). Propensities near 0 or 1 make the AIPW scores, and so the
    curve and its bands, very noisy.
    """
    from econml.validate import DRTester
    from sklearn.ensemble import GradientBoostingRegressor

    # 0. Accept a single model as well as a dict of models
    if not isinstance(models, dict):
        models = {name or "Model": models}
    if outcome_model is None:
        outcome_model = GradientBoostingRegressor(random_state=seed)

    # Plain arrays, so DataFrames, Series or lists all work
    X_tr, X_te = np.asarray(X_train, dtype=float), np.asarray(X_test, dtype=float)
    T_tr, T_te = np.ravel(T_train), np.ravel(T_test)
    Y_tr, Y_te = (np.ravel(np.asarray(v, dtype=float)) for v in (Y_train, Y_test))

    # 1. Doubly robust scores in the test sample. Fitted once and shared by
    #    all models, so every model is judged against the same benchmark.
    tester = DRTester(
        model_regression=outcome_model,
        model_propensity=propensity_score,          # DummyClassifier = randomized experiment
        cate=next(iter(models.values())),
    ).fit_nuisance(X_te, T_te, Y_te, X_tr, T_tr, Y_tr)       # test sample goes first

    # 2. TOC curve and AUTOC for each model
    curves, rows = {}, {}
    for model_name, model in models.items():
        np.random.seed(seed)
        tester.cate = model
        tester.get_cate_preds(X_te, X_tr)                     # this model's predicted effects
        res = tester.evaluate_uplift(metric="toc", n_bootstrap=n_boot)
        treated_levels = np.asarray(res.treatments[1:]).tolist()
        if treatment not in treated_levels:
            raise ValueError(f"treatment={treatment!r} not found. "
                             f"Treated values in T: {treated_levels}")
        k = treated_levels.index(treatment)
        curves[model_name] = res.curves[treatment]
        rows[model_name] = {"AUTOC": res.params[k], "se": res.errs[k], "p-value": res.pvals[k]}

    table = pd.DataFrame(rows).T.round(4)

    # 3. Plot with 95% confidence bands
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, curve in curves.items():
        x, y, err = curve["Percentage treated"], curve["value"], 1.96 * curve["err"]
        ax.plot(x, y, label=f"{model_name} (AUTOC = {rows[model_name]['AUTOC']:.1f})")
        ax.fill_between(x, y - err, y + err, alpha=0.15)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)   # random ranking
    ax.set_xlabel("% of customers treated (highest predicted effect first)")
    ax.set_ylabel("Effect in selected group - average effect")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()

    # 4. Table only if asked for
    if show_table:
        if len(models) > 1:
            print("Note: all models are evaluated on the same customers, so a gap of "
                  "1-2 standard errors between models does not show that one is better.")
        return table


# ---------------------------------------------------------------------------
# Are the predicted effects the right SIZE?  GATE calibration plot
#
#     from experiment_tools import gate_plot
#
#     gate_plot(model, X_train, T_train, Y_train, X_test, T_test, Y_test)      # one model
#     gate_plot({"LinearDML": m1, "CausalForest": m2},
#               X_train, T_train, Y_train, X_test, T_test, Y_test, n_groups=5) # several models
#     gate_plot(..., show_table=True)                                         # plot + table
#     gate_plot(..., propensity_score=LogisticRegression(max_iter=1000))      # observational data
#
# Requires econml (pip install econml).
# Default assumes a randomized experiment; pass propensity_score otherwise.
# ---------------------------------------------------------------------------


def gate_plot(models, X_train, T_train, Y_train, X_test, T_test, Y_test,
              n_groups=4, treatment=1, outcome_model=None,
              propensity_score=DummyClassifier(),
              seed=42, title="GATE calibration in the test sample", name=None,
              show_table=False):
    """
    Group average treatment effects (GATE) for one or several fitted CATE models.

    Each model ranks the customers by predicted effect and splits them into
    n_groups groups of equal size (e.g. 4 = quartiles). For each group the plot shows:
        x = average PREDICTED effect in the group (what the model says)
        y = average OBSERVED effect in the group (estimated in the test sample),
            with its 95% confidence interval
      - Points on the dashed 45-degree line: the predicted effect sizes are right.
      - Points rising from left to right: the model separates low- and high-effect customers.
      - Points flat at the same height: the groups have the same effect; the model
        found no real differences between customers.

    Observed effects are estimated with doubly robust (AIPW) scores, so the true
    effect of each customer is not needed.

    models        : a fitted EconML model, or a dict {"name": model} to compare several
    X_train, T_train, Y_train : data the models were fitted on. Used to set the
                    group cut-offs and to fit the nuisance models.
    X_test, T_test, Y_test    : evaluation sample (same X columns, same order)
    n_groups      : number of groups (default 4 = quartiles; 5 = quintiles)
    treatment     : value of T compared against control (default 1)
    outcome_model : sklearn regressor that predicts Y from X and T
                    (default GradientBoostingRegressor)
    propensity_score : sklearn classifier with predict_proba that predicts T from X
                    (default DummyClassifier() = the share treated,
                    the same for everyone, which is right for a randomized
                    experiment). For observational data or stratified
                    randomization, pass e.g. LogisticRegression(max_iter=1000)
                    or GradientBoostingClassifier().
    seed          : for reproducible results
    title         : plot title
    name          : label for the model in the table and plot (single model only)
    show_table    : False (default) = only the plot.
                    True = also show and return a table with the predicted and
                    observed effect of every group.

    With an estimated propensity score the results are valid only if X contains
    every variable that affects both treatment and outcome (no hidden
    confounders), and every customer had a real chance of either treatment
    (overlap). Propensities near 0 or 1 make the AIPW scores, and so the
    GATEs and their intervals, very noisy.
    """
    from econml.validate import DRTester
    from sklearn.ensemble import GradientBoostingRegressor

    # 0. Accept a single model as well as a dict of models
    if not isinstance(models, dict):
        models = {name or "Model": models}
    if outcome_model is None:
        outcome_model = GradientBoostingRegressor(random_state=seed)

    # Plain arrays, so DataFrames, Series or lists all work
    X_tr, X_te = np.asarray(X_train, dtype=float), np.asarray(X_test, dtype=float)
    T_tr, T_te = np.ravel(T_train), np.ravel(T_test)
    Y_tr, Y_te = (np.ravel(np.asarray(v, dtype=float)) for v in (Y_train, Y_test))

    # 1. Doubly robust scores in the test sample. Fitted once and shared by
    #    all models, so every model is judged against the same benchmark.
    tester = DRTester(
        model_regression=outcome_model,
        model_propensity=propensity_score,          # DummyClassifier = randomized experiment
        cate=next(iter(models.values())),
    ).fit_nuisance(X_te, T_te, Y_te, X_tr, T_tr, Y_tr)       # test sample goes first

    # 2. Predicted and observed effect of every group, for each model
    treated_levels = np.asarray(tester.treatments[1:]).tolist()
    if treatment not in treated_levels:
        raise ValueError(f"treatment={treatment!r} not found. "
                         f"Treated values in T: {treated_levels}")
    tables = []
    for model_name, model in models.items():
        tester.cate = model
        tester.get_cate_preds(X_te, X_tr)                     # this model's predicted effects
        res = tester.evaluate_cal(n_groups=n_groups)
        g = res.plot_data_dict[treatment]
        tables.append(pd.DataFrame({
            "Model": model_name,
            "Group": g["ind"] + 1,                            # 1 = lowest predicted effect
            "Predicted": g["g_cate"],
            "GATE": g["gate"],
            "se": g["se_gate"],
            "CI 2.5%": g["gate"] - 1.96 * g["se_gate"],
            "CI 97.5%": g["gate"] + 1.96 * g["se_gate"],
        }))
    table = pd.concat(tables, ignore_index=True)

    # 3. Plot: one panel per model, same scale in all panels
    lo = min(table["Predicted"].min(), table["CI 2.5%"].min())
    hi = max(table["Predicted"].max(), table["CI 97.5%"].max())
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (model_name, part) in zip(axes[0], table.groupby("Model", sort=False)):
        ax.errorbar(part["Predicted"], part["GATE"], yerr=1.96 * part["se"],
                    fmt="o", capsize=4)
        ax.plot([lo, hi], [lo, hi], "--", color="gray")       # 45-degree line: prediction = observed
        ax.axhline(0, color="black", linewidth=0.5)           # no effect
        ax.set_title(model_name)
        ax.set_xlabel("Predicted effect (group average)")
    axes[0][0].set_ylabel("Observed effect (GATE, 95% CI)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

    # 4. Table only if asked for
    if show_table:
        return table.round(4)
        
        
        
        
def cate_summary(model, feature_names=None, decimals=3):
    """
    Display a formatted summary of a fitted EconML estimator.

    LinearDML, SparseLinearDML:
        Coefficients, statistical inference and CATE equation.

    CausalForestDML, NonParamDML:
        Variable importance.

    Usage:
        cate_summary(est1)
        cate_summary(est2)
        cate_summary(est3)
        cate_summary(est4)
        cate_summary(est1, X_train.columns)
    """

    import pandas as pd
    from IPython.display import display, Math
    from econml.dml import (
        LinearDML, SparseLinearDML,
        CausalForestDML, NonParamDML
    )

    # Identify estimator
    nombre = type(model).__name__

    if not isinstance(model, (
        LinearDML, SparseLinearDML,
        CausalForestDML, NonParamDML
    )):
        raise TypeError(
            f"El modelo {nombre} no es compatible con cate_summary(). "
            "Utilice LinearDML, SparseLinearDML, "
            "CausalForestDML o NonParamDML."
        )

    # Variable names
    if feature_names is None:
        feature_names = model.cate_feature_names()

    # Common formatting
    estilos = [
        {
            "selector": "caption",
            "props": "font-size:18px; font-weight:bold; padding:12px"
        },
        {
            "selector": "thead th",
            "props": "background-color:#17365D; color:white; padding:8px"
        },
        {
            "selector": "tbody th",
            "props": "text-align:left; padding:8px"
        },
        {
            "selector": "td",
            "props": "text-align:right; padding:8px 14px"
        }
    ]

    # ============================================================
    # 1. LINEAR MODELS
    # ============================================================

    if isinstance(model, (LinearDML, SparseLinearDML)):

        # Extract coefficients and statistical inference
        coef = model.coef__inference().summary_frame(decimals=10)
        intercept = model.intercept__inference().summary_frame(decimals=10)

        if feature_names is not None:
            coef.index = feature_names

        intercept.index = ["Intercepto"]

        tabla = pd.concat([intercept, coef])

        tabla.columns = [
            "Coeficiente", "Error Est.", "Z", "P-valor",
            "IC 95% Inf.", "IC 95% Sup."
        ]

        # Display coefficient table
        display(
            tabla.style
            .format(f"{{:.{decimals}f}}")
            .format({
                "P-valor": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
            }, subset=["P-valor"])
            .set_caption(f"Estimaci\u00f3n del CATE - {nombre}")
            .set_table_styles(estilos)
            .apply(
                lambda col: [
                    "background-color: #FCE0E0; color: #922020" if v < 0 else
                    "background-color: #E2EFDA; color: #1B4332" if v > 0 else
                    "background-color: #EEEEEE; color: #333333"
                    for v in col
                ],
                subset=["Coeficiente"]
            )
            .set_properties(subset=["Coeficiente"], **{"font-weight": "bold"})
        )

        # Display estimated CATE equation
        b = tabla["Coeficiente"]

        ecuacion = rf"\hat{{\tau}}(X) = {b.iloc[0]:.{decimals}f}"

        for variable, valor in b.iloc[1:].items():
            variable = str(variable).replace("_", r"\_")
            ecuacion += rf" {valor:+.{decimals}f}\,\text{{{variable}}}"

        display(Math(ecuacion))

    # ============================================================
    # 2. NONLINEAR MODELS
    # ============================================================

    elif isinstance(model, (CausalForestDML, NonParamDML)):

        # Extract feature importance
        if isinstance(model, CausalForestDML):
            importancia = model.feature_importances_

        else:
            if not hasattr(model.model_final_, "feature_importances_"):
                raise AttributeError(
                    "El modelo final de NonParamDML no proporciona "
                    "importancia de variables."
                )

            importancia = model.model_final_.feature_importances_

        # Create and sort table
        tabla = pd.DataFrame(
            {"Importancia": importancia},
            index=feature_names
        ).sort_values("Importancia", ascending=False)

        tabla.index.name = "Variable"

        # Display variable importance table
        display(
            tabla.style
            .format("{:.2%}")
            .set_caption(f"Importancia de las variables - {nombre}")
            .set_table_styles(estilos)
            .bar(
                subset=["Importancia"],
                color="#9DC3E6",
                vmin=0
            )
            .set_properties(
                **{
                    "min-width": "200px",
                    "font-weight": "bold",
                    "color": "#17365D"
                }
            )
        )        
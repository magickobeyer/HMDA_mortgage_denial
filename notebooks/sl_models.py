"""Feature transformer, model pipelines, loss metrics and cluster bootstrap."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from sl_data import CATEGORIES, SEED

EPS = 1e-6
COST_FN, COST_FP = 4.0, 1.0   # a missed denial costs 4x a false alarm -> Bayes threshold 0.2

# Each candidate variable -> the model columns it produces
VARIABLES = {
    "dti": ["dti_cat"], "loan_type": ["loan_type"], "age": ["age"], "sex": ["sex"], "race": ["race"],
    "ethnicity": ["eth"], "conforming": ["conforming"], "preapproval": ["preapproval"],
    "income": ["z_log_income", "miss_income", "income_nonpos"], "loan_amount": ["z_log_loan"],
    "ltv": ["z_ltv", "miss_ltv"], "property_value": ["z_log_prop", "miss_prop"],
    "loan_term": ["z_loan_term", "miss_term"], "tract_minority": ["z_tract_min"],
    "tract_income": ["z_tract_inc"], "county": ["county_logfreq"],
}
CAT_MODEL_COLS = list(CATEGORIES)
NUM_RAW = {"log_income": "income", "ltv": "ltv", "log_loan": "loan_amount", "log_prop": "property_value",
           "loan_term": "loan_term", "tract_min": "tract_min", "tract_inc": "tract_inc"}
MISS_FLAGS = {"miss_income": "log_income", "miss_ltv": "ltv", "miss_prop": "log_prop", "miss_term": "loan_term"}
CONTINUOUS_Z = ["z_log_income", "z_ltv", "z_log_loan", "z_log_prop", "z_loan_term", "z_tract_min", "z_tract_inc"]


class Features(BaseEstimator, TransformerMixin):
    """Log/standardize numerics and frequency-encode county, all fit on the training rows only.

    impute=True : median-impute numerics and add a missing indicator (nonpositive income gets its own flag).
    impute=False: leave NaN in place (for tree models with native missing-value handling).
    """

    def __init__(self, impute=True):
        self.impute = impute

    @staticmethod
    def _numeric(X):
        inc = X["income"].where(X["income"] > 0)
        out = pd.DataFrame({"log_income": np.log(inc), "ltv": X["ltv"],
                            "log_loan": np.log(X["loan_amount"].where(X["loan_amount"] > 0)),
                            "log_prop": np.log(X["property_value"].where(X["property_value"] > 0)),
                            "loan_term": X["loan_term"], "tract_min": X["tract_min"],
                            "tract_inc": X["tract_inc"]}, index=X.index)
        return out

    def fit(self, X, y=None):
        num = self._numeric(X)
        self.median_, self.mean_, self.sd_ = num.median(), num.mean(), num.std()
        share = X["county"].value_counts(normalize=True)
        self.county_share_ = share.to_dict()
        self.county_floor_ = share.min()
        return self

    def transform(self, X):
        num = self._numeric(X)
        out = pd.DataFrame(index=X.index)
        for c in num:
            z = (num[c] - self.mean_[c]) / self.sd_[c]
            out["z_" + c] = z.fillna((self.median_[c] - self.mean_[c]) / self.sd_[c]) if self.impute else z
        if self.impute:
            for flag, c in MISS_FLAGS.items():
                out[flag] = ((X["income"].isna() if c == "log_income" else num[c].isna())).astype(float)
        out["income_nonpos"] = (X["income"] <= 0).astype(float)
        out["county_logfreq"] = np.log(X["county"].map(self.county_share_).fillna(self.county_floor_).astype(float))
        for c in CAT_MODEL_COLS:
            out[c] = pd.Categorical(X[c], categories=CATEGORIES[c])
        out["dti_x_type"] = pd.Categorical(X["dti_cat"].astype(str) + "|" + X["loan_type"].astype(str))
        return out


class KeepColumns(BaseEstimator, TransformerMixin):
    """Select the model columns that belong to a list of retained variables."""

    def __init__(self, variables=None, interaction=False):
        self.variables = variables
        self.interaction = interaction

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cols = [c for v in (self.variables or VARIABLES) for c in VARIABLES[v] if c in X.columns]
        if self.interaction:
            cols.append("dti_x_type")
        return X[cols]


def glm_formula(variables, interaction=False, dti_only=False, extra=""):
    """Patsy formula for the statsmodels logit on Features output."""
    if dti_only:
        return "y__ ~ C(dti_cat)"
    terms = []
    for v in variables:
        for c in VARIABLES[v]:
            if c in CAT_MODEL_COLS:
                if interaction and c in ("dti_cat", "loan_type"):
                    continue
                terms.append(f"C({c})")
            else:
                terms.append(c)
    if interaction:
        terms.append("C(dti_cat) * C(loan_type)")
    return "y__ ~ " + " + ".join(terms) + extra


class SMLogit(BaseEstimator, ClassifierMixin):
    """scikit-learn wrapper around a statsmodels binomial GLM (formula interface)."""

    def __init__(self, formula="y__ ~ 1"):
        self.formula = formula

    def fit(self, X, y):
        data = X.assign(y__=np.asarray(y, dtype=float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res_ = smf.glm(self.formula, data=data, family=sm.families.Binomial()).fit(maxiter=100)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.asarray(self.res_.predict(X))
        return np.column_stack([1 - p, p])


def _linear_design():
    cat_sel = make_column_selector(dtype_include=["category", "object"])
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_sel),
                              ("num", "passthrough", make_column_selector(dtype_exclude=["category", "object"]))],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def _tree_design():
    cat_sel = make_column_selector(dtype_include=["category", "object"])
    return ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_sel),
                              ("num", "passthrough", make_column_selector(dtype_exclude=["category", "object"]))],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def linear_pipe(clf, variables, interaction=False, impute=True):
    return Pipeline([("feat", Features(impute=impute)), ("keep", KeepColumns(variables, interaction)),
                     ("design", _linear_design()), ("clf", clf)])


def tree_pipe(clf, variables):
    return Pipeline([("feat", Features(impute=False)), ("keep", KeepColumns(variables)),
                     ("design", _tree_design()), ("clf", clf)])


def knn_pipe(clf):
    """Continuous features only (imputed, standardized)."""
    keep = ColumnTransformer([("num", "passthrough", CONTINUOUS_Z)], verbose_feature_names_out=False)
    return Pipeline([("feat", Features(impute=True)), ("keep", keep), ("clf", clf)])


def model_specs(variables, n_jobs=2):
    """name -> (pipeline, param_grid, family). Grids are deliberately small for a 2-core machine."""
    C_GRID = [1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    lin = lambda clf: linear_pipe(clf, variables, interaction=True)
    specs = {
        "Majority baseline": (Pipeline([("feat", Features()), ("keep", KeepColumns(["income"])),
                                        ("clf", DummyClassifier(strategy="prior"))]), None, "baseline"),
        "Logistic: DTI only": (Pipeline([("feat", Features()), ("clf", SMLogit(glm_formula(variables, dti_only=True)))]),
                               None, "glm"),
        "Logistic: full": (Pipeline([("feat", Features()), ("clf", SMLogit(glm_formula(variables)))]), None, "glm"),
        "Logistic: full + DTI x type": (Pipeline([("feat", Features()),
                                                  ("clf", SMLogit(glm_formula(variables, interaction=True)))]),
                                        None, "glm"),
        "Lasso logistic": (lin(LogisticRegression(penalty="l1", solver="liblinear", max_iter=500)),
                           {"clf__C": C_GRID}, "penalized"),
        "Ridge logistic": (lin(LogisticRegression(penalty="l2", solver="lbfgs", max_iter=500)),
                           {"clf__C": C_GRID}, "penalized"),
        "Elastic-net logistic": (lin(LogisticRegression(penalty="elasticnet", solver="saga", max_iter=300, tol=1e-3,
                                                        random_state=SEED)),
                                 {"clf__C": [0.1, 1.0, 10.0], "clf__l1_ratio": [0.25, 0.75]}, "penalized"),
        "Decision tree": (tree_pipe(DecisionTreeClassifier(random_state=SEED), variables),
                          {"clf__max_depth": [3, 5, 8, 12], "clf__min_samples_leaf": [20, 100, 300]}, "tree"),
        "Random forest": (tree_pipe(RandomForestClassifier(n_estimators=200, n_jobs=n_jobs, random_state=SEED),
                                    variables),
                          {"clf__min_samples_leaf": [2, 5, 15], "clf__max_features": [0.4, 0.7]}, "forest"),
        "Gradient boosting": (tree_pipe(HistGradientBoostingClassifier(max_iter=500, early_stopping=True,
                                                                       validation_fraction=0.15, n_iter_no_change=20,
                                                                       random_state=SEED), variables),
                              {"clf__learning_rate": [0.03, 0.08], "clf__max_leaf_nodes": [15, 31],
                               "clf__l2_regularization": [0.0, 10.0]}, "boosting"),
        "kNN (continuous features)": (knn_pipe(KNeighborsClassifier(n_jobs=n_jobs)),
                                    {"clf__n_neighbors": [50, 100, 200, 400]}, "knn"),
        "LDA": (linear_pipe(LinearDiscriminantAnalysis(solver="svd"), variables), None, "discriminant"),
        "Gaussian naive Bayes": (linear_pipe(GaussianNB(), variables), None, "discriminant"),
    }
    return specs


# ---------- loss values ----------
def best_threshold(y, p, cost_fn=COST_FN, cost_fp=COST_FP):
    """Threshold on a grid that minimizes the average misclassification cost."""
    grid = np.linspace(0.02, 0.9, 89)
    cost = [(cost_fn * ((p < t) & (y == 1)).sum() + cost_fp * ((p >= t) & (y == 0)).sum()) / len(y) for t in grid]
    return float(grid[int(np.argmin(cost))])


def calibration(y, p, w=None):
    """Calibration slope (y ~ logit p) and calibration-in-the-large intercept (slope fixed at 1, offset)."""
    lp = logit(np.clip(p, EPS, 1 - EPS))
    w = np.ones_like(lp) if w is None else w
    slope = wlogit(np.column_stack([np.ones_like(lp), lp]), y, w)[1]
    b0 = 0.0
    for _ in range(25):                                   # Newton on the intercept only, offset = logit p
        q = expit(b0 + lp)
        b0 += (w * (y - q)).sum() / max((w * q * (1 - q)).sum(), 1e-12)
    return slope, b0


def wlogit(X, y, w=None, beta0=None, ridge=1e-8, iters=30):
    """Weighted logistic regression by Newton's method (fast refits for bootstrap and permutation work)."""
    w = np.ones(len(y)) if w is None else w
    beta = np.zeros(X.shape[1]) if beta0 is None else beta0.copy()
    for _ in range(iters):
        q = expit(X @ beta)
        H = (X * (w * q * (1 - q))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - q)) - ridge * beta)
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return beta


def metric_row(y, p, t_star, w=None, with_cal=True):
    """All point metrics for one set of predictions (optionally with bootstrap row weights)."""
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    row = {"log_loss": log_loss(y, p, sample_weight=w, labels=[0, 1]),
           "brier": brier_score_loss(y, p, sample_weight=w),
           "zero_one_0.5": np.average(((p >= 0.5) != (y == 1)), weights=w),
           "zero_one_tstar": np.average(((p >= t_star) != (y == 1)), weights=w),
           "auc": roc_auc_score(y, p, sample_weight=w) if len(np.unique(p)) > 1 else 0.5,
           "pr_auc": average_precision_score(y, p, sample_weight=w)}
    if with_cal:
        row["cal_slope"], row["cal_intercept"] = calibration(y, p, w)
    return row


def cluster_bootstrap(y, preds, groups, t_stars, B=500, seed=SEED):
    """Resample lenders (clusters) with replacement and score every model on the same resamples.

    preds: dict model -> probabilities. Returns dict model -> DataFrame of B metric rows.
    Raise B (e.g. to 1000) for tighter Monte Carlo error; the cost grows linearly.
    """
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    k = len(uniq)
    out = {m: [] for m in preds}
    for _ in range(B):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[codes].astype(float)
        keep = w > 0
        for m, p in preds.items():
            out[m].append(metric_row(y[keep], p[keep], t_stars[m], w[keep]))
    return {m: pd.DataFrame(v) for m, v in out.items()}


def hoeffding_halfwidth(n, alpha=0.05):
    """Hoeffding: P(|L_hat - L| > eps) <= 2 exp(-2 n eps^2)  ->  eps = sqrt(log(2/alpha) / (2 n))."""
    return float(np.sqrt(np.log(2 / alpha) / (2 * n)))


# ---------- residuals ----------
def residuals(y, p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    dev = np.sqrt(-2 * (y * np.log(p) + (1 - y) * np.log(1 - p)))
    return pd.DataFrame({"raw": y - p, "pearson": (y - p) / np.sqrt(p * (1 - p)), "deviance": np.sign(y - p) * dev})

"""Inference tools: standardized probabilities, nested demographic gaps, permutation and influence."""
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from scipy import stats
from scipy.special import expit

from sl_data import CATEGORIES, DTI_ORDER, MODEL_TYPES, SEED
from sl_models import VARIABLES, glm_formula, wlogit

RIDGE = 1e-4   # tiny penalty so cells with no denials (DTI 'Exempt') give finite coefficients


def design(rhs, frame):
    """Patsy design matrix (with intercept) and its design info."""
    X = patsy.dmatrix(rhs, frame, return_type="dataframe")
    return X, X.design_info


def drop_exempt(F, groups):
    """Remove DTI 'Exempt' rows (7 applications, none denied): their interaction cells are empty, so a
    clustered covariance would be singular. Returns the reduced frame and matching group labels."""
    keep = (F["dti_cat"] != "Exempt").values
    F = F[keep].copy()
    F["dti_cat"] = F["dti_cat"].cat.remove_unused_categories()
    return F, np.asarray(groups)[keep]


def cluster_weights(groups, rng):
    """Row weights for one resample of lenders (clusters) with replacement."""
    codes, uniq = pd.factorize(groups)
    return np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)


class Standardizer:
    """G-computation: average predicted denial if every row were assigned a loan type / DTI category / cell.

    The model is a logit with C(dti_cat) * C(loan_type) plus the other retained variables, so the
    DTI x type block can be swapped out while the rest of each row's linear predictor stays fixed.
    """

    def __init__(self, F, variables):
        self.F = F
        self.y = F["y__"].values
        rest_terms = [c for v in variables for c in VARIABLES[v] if c not in ("dti_cat", "loan_type")]
        rest = " + ".join(f"C({c})" if c in CATEGORIES else c for c in rest_terms)
        self.X_rest, _ = design(rest if rest else "1", F)
        blk = "C(dti_cat) * C(loan_type)"
        B, self.blk_info = design(blk, F)
        self.block_cols = [c for c in B.columns if c != "Intercept"]
        self.X = np.column_stack([self.X_rest.values, B[self.block_cols].values])
        self.n_rest = self.X_rest.shape[1]
        self.scen = {}
        for t in MODEL_TYPES:
            self.scen[("type", t)] = self._block(loan_type=t)
        for d in DTI_ORDER:
            self.scen[("dti", d)] = self._block(dti_cat=d)
        self.cells = [(d, t) for t in MODEL_TYPES for d in DTI_ORDER]
        for d, t in self.cells:
            self.scen[("cell", d, t)] = self._block(dti_cat=d, loan_type=t)[:1]   # constant row is enough

    def _block(self, **over):
        G = self.F.copy()
        for k, v in over.items():
            G[k] = pd.Categorical([v] * len(G), categories=CATEGORIES[k])
        B = patsy.build_design_matrices([self.blk_info], G, return_type="dataframe")[0]
        return B[self.block_cols].values

    def fit(self, w=None, beta0=None):
        return wlogit(self.X, self.y, w, beta0, ridge=RIDGE)

    def predict(self, beta):
        """Dict scenario -> average predicted probability (as a percentage)."""
        return _scenario_means(beta, self.X_rest.values, self.scen, self.n_rest)


def _scenario_means(beta, X_rest, scen, n_rest):
    eta_rest = X_rest @ beta[:n_rest]
    b = beta[n_rest:]
    out = {}
    for k, B in scen.items():
        out[k] = 100 * expit(eta_rest + ((B @ b)[0] if k[0] == "cell" else B @ b)).mean()
    return out


def _boot_scenarios(w, X, y, X_rest, scen, n_rest, beta0):
    """One bootstrap refit and its scenario means; takes plain arrays so worker processes can receive it."""
    return _scenario_means(wlogit(X, y, w, beta0, ridge=RIDGE), X_rest, scen, n_rest)


def standardized_probs(F, variables, groups, B=500, seed=SEED, n_jobs=2):
    """Point estimates and lender-cluster-bootstrap percentile CIs for every scenario."""
    S = Standardizer(F, variables)
    beta = S.fit()
    point = S.predict(beta)
    rng = np.random.default_rng(seed)
    W = [cluster_weights(groups, rng) for _ in range(B)]
    boots = Parallel(n_jobs=n_jobs)(delayed(_boot_scenarios)(w, S.X, S.y, S.X_rest.values, S.scen, S.n_rest, beta) for w in W)
    boot = pd.DataFrame(boots)
    rows = []
    for k in point:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append({"scenario": k[0], "dti": k[1] if k[0] != "type" else "All", "loan_type": k[-1] if k[0] != "dti" else "All",
                     "avg_pred_denial_pct": point[k], "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out.loc[out.scenario == "type", "dti"] = "All"
    out.loc[out.scenario == "dti", "loan_type"] = "All"
    n_cell = pd.crosstab(F["dti_cat"], F["loan_type"])
    out["n_cell"] = [n_cell.loc[r.dti, r.loan_type] if r.scenario == "cell" else np.nan for r in out.itertuples()]
    return out, boot, S, beta


# ---------- nested demographic models ----------
NESTED_TERMS = {
    "loan_type": "C(loan_type)", "dti_x": "C(dti_cat) * C(loan_type)", "income": "z_log_income",
    "loan_amount": "z_log_loan", "ltv": "z_ltv", "property_value": "z_log_prop", "loan_term": "z_loan_term",
    "age": "C(age)", "sex": "C(sex)", "county": "county_te", "tract_minority": "z_tract_min",
    "tract_income": "z_tract_inc", "conforming": "C(conforming)", "preapproval": "C(preapproval)",
}
NESTED_STEPS = [
    ("M0 race + ethnicity", []),
    ("M1 + loan type", ["loan_type"]),
    ("M2 + DTI x loan type", ["dti_x"]),
    ("M3 + income, loan amount, LTV, value, term", ["income", "loan_amount", "ltv", "property_value", "loan_term"]),
    ("M4 + age, sex", ["age", "sex"]),
    ("M5 + geography, conforming, preapproval", ["county", "tract_minority", "tract_income", "conforming", "preapproval"]),
]


def _gap_scenarios(F, rest_rhs):
    """Design pieces for a nested model: rest-of-model matrix and demographic block scenarios."""
    X_rest, _ = design(rest_rhs, F)
    B, info = design("C(race) + C(eth)", F)
    cols = [c for c in B.columns if c != "Intercept"]
    scen = {}
    for g in CATEGORIES["race"]:
        G = F.copy()
        G["race"] = pd.Categorical([g] * len(G), categories=CATEGORIES["race"])
        scen[("race", g)] = patsy.build_design_matrices([info], G, return_type="dataframe")[0][cols].values
    for g in ["Not Hispanic or Latino", "Hispanic or Latino"]:
        G = F.copy()
        G["eth"] = pd.Categorical([g] * len(G), categories=CATEGORIES["eth"])
        scen[("eth", g)] = patsy.build_design_matrices([info], G, return_type="dataframe")[0][cols].values
    X = np.column_stack([X_rest.values, B[cols].values])
    return X, X_rest.values, scen


def _gaps(beta, X_rest, scen, n_rest):
    eta = X_rest @ beta[:n_rest]
    b = beta[n_rest:]
    m = {k: expit(eta + B @ b).mean() for k, B in scen.items()}
    ref = m[("race", "White")]
    gaps = {("race", g): 100 * (m[("race", g)] - ref) for g in CATEGORIES["race"][1:]}
    gaps[("eth", "Hispanic or Latino")] = 100 * (m[("eth", "Hispanic or Latino")] - m[("eth", "Not Hispanic or Latino")])
    return gaps


def nested_gaps(F, groups, variables, B=500, seed=SEED, n_jobs=2):
    """Percentage-point denial gaps vs White (race) and vs Not Hispanic (ethnicity) across nested models.

    F must be a common complete-case sample (no NaN in any column used). Gaps are average
    predicted probabilities with the demographic variable set to each level, other covariates as observed.
    """
    y = F["y__"].values
    rng = np.random.default_rng(seed)
    W = [cluster_weights(groups, rng) for _ in range(B)]
    rows, terms = [], []
    for name, add in NESTED_STEPS:
        for a in add:
            if a not in ("loan_type", "dti_x") and a not in variables:
                continue                                   # variable dropped by screening
            if a == "dti_x" and "C(loan_type)" in terms:
                terms.remove("C(loan_type)")          # the interaction term carries its own main effects
            terms.append(NESTED_TERMS[a])
        X, X_rest, scen = _gap_scenarios(F, " + ".join(terms) if terms else "1")
        n_rest = X_rest.shape[1]
        beta = wlogit(X, y, None, None, ridge=RIDGE)
        point = _gaps(beta, X_rest, scen, n_rest)
        boots = Parallel(n_jobs=n_jobs)(delayed(lambda w: _gaps(wlogit(X, y, w, beta, ridge=RIDGE), X_rest, scen,
                                                               n_rest))(w) for w in W)
        boots = pd.DataFrame(boots)
        for k, v in point.items():
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            rows.append({"model": name, "group": k[1], "gap_pp": v, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# ---------- tests for the DTI x loan_type interaction ----------
def interaction_tests(F, variables, groups, B=1000, seed=SEED):
    """LR test, lender-clustered Wald test, and a Freedman-Lane style residual permutation score test."""
    f_full = glm_formula(variables, interaction=True)
    f_red = glm_formula(variables)
    F, groups = drop_exempt(F, groups)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = smf.glm(f_full, F, family=sm.families.Binomial()).fit(maxiter=100)
        red = smf.glm(f_red, F, family=sm.families.Binomial()).fit(maxiter=100)
    Xf, Xr = full.model.exog, red.model.exog
    df = np.linalg.matrix_rank(Xf) - np.linalg.matrix_rank(Xr)
    lr = 2 * (full.llf - red.llf)
    out = {"df": int(df), "LR_stat": lr, "LR_p": stats.chi2.sf(lr, df)}

    # Wald test on the interaction coefficients with lender-clustered covariance
    cl = smf.glm(f_full, F, family=sm.families.Binomial()).fit(
        maxiter=100, cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    idx = [i for i, n in enumerate(cl.model.exog_names) if ":" in n]
    b, V = cl.params.values[idx], cl.cov_params().values[np.ix_(idx, idx)]
    ok = np.diag(V) > 1e-10
    b, V = b[ok], V[np.ix_(ok, ok)]
    wald = float(b @ np.linalg.solve(V, b))
    out.update({"cluster_Wald_stat": wald, "cluster_Wald_df": int(ok.sum()), "cluster_Wald_p": stats.chi2.sf(wald, ok.sum())})

    # Permutation score test: residualize the interaction columns on the reduced design, permute residuals
    y = F["y__"].values
    p = red.fittedvalues.values
    w = p * (1 - p)
    Z = Xf[:, [i for i, n in enumerate(full.model.exog_names) if ":" in n]]
    Zt = Z - Xr @ np.linalg.lstsq(Xr * np.sqrt(w)[:, None], Z * np.sqrt(w)[:, None], rcond=None)[0]
    U, sv, _ = np.linalg.svd(Zt * np.sqrt(w)[:, None], full_matrices=False)
    U = U[:, sv > 1e-8 * sv[0]]            # orthonormal basis of the weighted, residualized interaction columns
    e = (y - p) / np.sqrt(w)               # Pearson residuals under the reduced model

    def stat(resid):                       # score statistic = squared norm of U' e
        return float(((U.T @ resid) ** 2).sum())

    rng = np.random.default_rng(seed)
    obs = stat(e)
    perm = np.array([stat(rng.permutation(e)) for _ in range(B)])
    out.update({"perm_score_stat": obs, "perm_score_asym_p": stats.chi2.sf(obs, U.shape[1]),
                "perm_p": (1 + (perm >= obs).sum()) / (B + 1), "perm_B": B})
    return out, perm, full, red, cl


# ---------- influence for the GLM ----------
def leverage_cooks(res):
    """Hat-matrix diagonal and Cook's distance for a fitted statsmodels binomial GLM."""
    X = res.model.exog
    p = res.fittedvalues.values
    w = p * (1 - p)
    Xw = X * np.sqrt(w)[:, None]
    A = Xw.T @ Xw + 1e-8 * np.eye(X.shape[1])
    h = np.einsum("ij,ij->i", Xw @ np.linalg.inv(A), Xw)
    pear = (res.model.endog - p) / np.sqrt(w)
    k = np.linalg.matrix_rank(X)
    return h, pear**2 * h / (k * (1 - h) ** 2)

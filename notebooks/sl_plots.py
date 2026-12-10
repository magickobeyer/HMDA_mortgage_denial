"""Figure and table helpers. Every figure is saved as a 300-dpi PNG with a numbered caption."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from sl_data import DTI_ORDER, FIG_DIR, MODEL_TYPES, OUT_DIR

COLORS = {"Conventional": "#0072B2", "FHA": "#D55E00", "VA": "#009E73", "USDA": "#7f7f7f"}
SPARSE_N = 50
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 12,
                     "axes.labelsize": 10.5, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
_count = {"fig": 0, "tab": 0}
CAPTIONS = []


def savefig(fig, name, caption):
    """Save to figures/stat_learning/<name>.png and print 'Figure N' with the caption."""
    _count["fig"] += 1
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    CAPTIONS.append({"item": f"Figure {_count['fig']}", "file": f"figures/stat_learning/{name}.png", "caption": caption})
    plt.show()
    display(Markdown(f"**Figure {_count['fig']}.** {caption}"))


def show_table(df, caption, name=None, index=True, digits=4, save=True):
    """Display a numbered table; optionally write it to outputs/stat_learning/table_NN_<name>.csv."""
    _count["tab"] += 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    file = ""
    if save and name:
        file = f"outputs/stat_learning/table_{_count['tab']:02d}_{name}.csv"
        df.to_csv(OUT_DIR.parent.parent / file, index=index)
    CAPTIONS.append({"item": f"Table {_count['tab']}", "file": file, "caption": caption})
    display(Markdown(f"**Table {_count['tab']}.** {caption}"))
    display(df.round(digits) if digits is not None else df)


def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    n_safe = np.where(n == 0, 1, n)
    p = k / n_safe
    den = 1 + z**2 / n_safe
    mid = (p + z**2 / (2 * n_safe)) / den
    half = z * np.sqrt(p * (1 - p) / n_safe + z**2 / (4 * n_safe**2)) / den
    return np.where(n == 0, np.nan, mid - half), np.where(n == 0, np.nan, mid + half)


def rate_table(m, by):
    """n, denials, rate and Wilson CI (percent) for each level of `by` (a column or list of columns)."""
    g = m.groupby(by, observed=True).denied.agg(n="size", denials="sum").reset_index()
    g["rate"] = 100 * g.denials / g.n
    lo, hi = wilson(g.denials, g.n)
    g["lo"], g["hi"] = 100 * lo, 100 * hi
    g["is_sparse"] = g.n < SPARSE_N
    return g


# ---------- missingness / EDA ----------
def plot_missingness(miss_by_type, informative):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    miss_by_type.plot.barh(ax=a, color=[COLORS[c] for c in miss_by_type.columns], width=0.8)
    a.set(xlabel="Share of rows missing / unusable (%)", ylabel="", title="Missing or unusable values by loan type")
    a.invert_yaxis()
    y = np.arange(len(informative))
    b.barh(y + 0.2, informative["rate_flagged"], 0.4, color="#CC79A7", label="Missing / unusable")
    b.barh(y - 0.2, informative["rate_observed"], 0.4, color="#56B4E9", label="Observed")
    b.set_yticks(y, informative.index)
    b.invert_yaxis()
    b.set(xlabel="Denial rate (%)", title="Denial rate: missing vs observed")
    b.legend()
    fig.tight_layout()
    return fig


def plot_dti_by_type(m):
    t = rate_table(m, ["dti_cat", "loan_type"])
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(DTI_ORDER))
    w = 0.27
    for i, lt in enumerate(MODEL_TYPES):
        d = t[t.loan_type == lt].set_index("dti_cat").reindex(DTI_ORDER)
        sparse = d["is_sparse"].fillna(True).astype(bool).values
        bars = ax.bar(x + (i - 1) * w, d.rate.fillna(0), w, color=COLORS[lt], label=lt,
                      yerr=[(d.rate - d.lo).fillna(0), (d.hi - d.rate).fillna(0)], capsize=2, error_kw={"lw": 0.8})
        for j, (bar, s) in enumerate(zip(bars, sparse)):
            if s:
                bar.set_hatch("///")
                bar.set_alpha(0.45)
            n = d.n.iloc[j]
            ax.text(bar.get_x() + bar.get_width() / 2, (d.hi.fillna(0).iloc[j]) + 1, "" if np.isnan(n) else f"{int(n):,}",
                    ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x, DTI_ORDER)
    ax.set(xlabel="Debt-to-income category (%)", ylabel="Denial rate (%)",
           title="Denial rate by DTI category and loan type (95% Wilson CI; n above bars; hatched = n < 50)")
    ax.set_ylim(0, max(t.hi) * 1.25)
    ax.legend(title="Loan type")
    fig.tight_layout()
    return fig


def plot_deciles(m, cols_labels):
    fig, axes = plt.subplots(1, len(cols_labels), figsize=(6.2 * len(cols_labels), 4.6))
    for ax, (col, label) in zip(np.atleast_1d(axes), cols_labels):
        d = m[m[col].notna()].copy()
        d["dec"] = pd.qcut(d[col].rank(method="first"), 10, labels=False) + 1
        med = d.groupby("dec")[col].median()
        for lt in MODEL_TYPES:
            t = rate_table(d[d.loan_type == lt], "dec")
            ax.errorbar(t.dec + {"Conventional": -0.12, "FHA": 0, "VA": 0.12}[lt], t.rate,
                        yerr=[t.rate - t.lo, t.hi - t.rate], marker="o", ms=4, capsize=2, lw=1.2, label=lt,
                        color=COLORS[lt])
        t = rate_table(d, "dec")
        for _, r in t.iterrows():
            ax.annotate(f"n={int(r.n):,}", (r.dec, 0), xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=6, rotation=90, color="gray")
        ax.set_xticks(range(1, 11), [f"{v:,.0f}" for v in med], rotation=45)
        ax.set(xlabel=f"{label} decile (median value shown)", ylabel="Denial rate (%)",
               title=f"Denial rate by {label} decile")
        ax.legend(title="Loan type")
    fig.tight_layout()
    return fig


def plot_group_rates(m, col, title, order=None):
    """Horizontal bars of the denial rate (Wilson CI) per level of `col`, n on each bar."""
    t = rate_table(m, col)
    t = t.set_index(col).loc[order] if order else t.sort_values("n", ascending=False).set_index(col)
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(t) + 1.6))
    y = np.arange(len(t))
    bars = ax.barh(y, t.rate, color=np.where(t.is_sparse, "#bbbbbb", "#0072B2"),
                   xerr=[t.rate - t.lo, t.hi - t.rate], capsize=2, error_kw={"lw": 0.8})
    for bar, s in zip(bars, t.is_sparse):
        if s:
            bar.set_hatch("///")
    for yi, (_, r) in zip(y, t.iterrows()):
        ax.text(r.hi + 0.3, yi, f"n={int(r.n):,}" + ("  (sparse)" if r.is_sparse else ""), va="center", fontsize=8)
    ax.set_yticks(y, t.index)
    ax.invert_yaxis()
    ax.axvline(100 * m.denied.mean(), color="k", ls=":", lw=1)
    ax.set(xlabel="Unadjusted denial rate (%)  [dotted = overall]", title=title)
    ax.set_xlim(0, t.hi.max() * 1.3)
    fig.tight_layout()
    return fig, t


# ---------- screening ----------
def heatmap(mat, title, vmin=0, vmax=1, fmt=".2f", figsize=(8, 6.5), cmap="viridis"):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(mat.values, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(mat)), mat.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(mat)), mat.index)
    for i in range(len(mat)):
        for j in range(len(mat)):
            v = mat.values[i, j]
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=7,
                    color="white" if (v - vmin) / (vmax - vmin) < 0.6 else "black")
    ax.grid(False)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_lasso_path(Cs, coefs, names, groups, cv_mean, cv_se, c_best, c_1se):
    """Coefficient paths (colored by variable) over C, and CV log loss with the 1-SE choice."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
    pal = plt.cm.tab20(np.linspace(0, 1, len(set(groups))))
    cmap = dict(zip(dict.fromkeys(groups), pal))
    for j, nm in enumerate(names):
        a.plot(Cs, coefs[:, j], color=cmap[groups[j]], lw=1)
    a.set_xscale("log")
    for c, ls, lab in [(c_best, "--", "min CV loss"), (c_1se, ":", "1-SE rule")]:
        a.axvline(c, color="k", ls=ls, lw=1, label=lab)
    handles = [plt.Line2D([], [], color=c, label=g) for g, c in cmap.items()]
    a.legend(handles=handles + a.get_legend_handles_labels()[0][-2:], fontsize=6.5, ncol=2, loc="upper left")
    a.set(xlabel="C (inverse penalty strength, log scale)", ylabel="Coefficient (standardized scale)",
          title="Lasso logistic coefficient paths")
    b.errorbar(Cs, cv_mean, yerr=cv_se, marker="o", ms=3, capsize=2)
    for c, ls in [(c_best, "--"), (c_1se, ":")]:
        b.axvline(c, color="k", ls=ls, lw=1)
    b.set_xscale("log")
    b.set(xlabel="C (log scale)", ylabel="5-fold CV log loss (mean ± SE)", title="Lasso CV log loss")
    fig.tight_layout()
    return fig


# ---------- loss curves ----------
def plot_complexity(panels):
    """panels: list of dicts(title, xlabel, xscale, curves={label: (x, y, linestyle)})."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.4))
    for ax, p in zip(np.atleast_1d(axes), panels):
        for lab, (x, y, ls) in p["curves"].items():
            ax.plot(x, y, marker="o", ms=3, ls=ls, label=lab)
        ax.set(xlabel=p["xlabel"], ylabel="Log loss", title=p["title"])
        if p.get("xscale"):
            ax.set_xscale(p["xscale"])
        ax.legend()
    fig.tight_layout()
    return fig


# ---------- calibration & residuals ----------
def calibration_bins(y, p, n_bins=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), n_bins, labels=False)
    g = d.groupby("bin").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"), k=("y", "sum"))
    g["lo"], g["hi"] = wilson(g.k, g.n)
    return g


def plot_calibration(y, preds, n_bins=10):
    """Calibration (decile bins) with 95% Wilson bands for several models, plus a log-scale zoom."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    for k, (name, p) in enumerate(preds.items()):
        g = calibration_bins(y, p, n_bins)
        for ax in (a, b):
            ax.errorbar(g.pred, g.obs, yerr=[g.obs - g.lo, g.hi - g.obs], marker="o", ms=4, capsize=2, lw=1,
                        label=name, color=f"C{k}")
    a.plot([0, 1], [0, 1], "k--", lw=1)
    lim = max(g.hi.max(), 0.05)
    a.set(xlim=(0, lim * 1.05), ylim=(0, lim * 1.05), xlabel="Mean predicted probability", ylabel="Observed denial rate",
          title="Calibration by predicted-probability decile (95% Wilson CI)")
    b.plot([1e-3, 1], [1e-3, 1], "k--", lw=1)
    b.set(xscale="log", yscale="log", xlabel="Mean predicted probability (log)", ylabel="Observed denial rate (log)",
          title="Same, log scale")
    a.legend()
    fig.tight_layout()
    return fig


def binned_resid(x, r, var, n_bins=20):
    """Average raw residual within equal-count bins of x, with +/- 2 SE bands from the binomial variance."""
    d = pd.DataFrame({"x": np.asarray(x, float), "r": np.asarray(r, float), "v": np.asarray(var, float)}).dropna()
    d["bin"] = pd.qcut(d.x.rank(method="first"), n_bins, labels=False)
    g = d.groupby("bin").agg(x=("x", "mean"), n=("r", "size"), r=("r", "mean"), v=("v", "sum"))
    g["se"] = np.sqrt(g.v) / g.n
    return g


def plot_binned_residuals(items, ncols=3, n_bins=20):
    """items: list of (label, x, raw residual, p(1-p)) -> grid of binned residual plots."""
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows))
    for ax, (label, x, r, v) in zip(np.atleast_1d(axes).ravel(), items):
        g = binned_resid(x, r, v, n_bins)
        ax.fill_between(g.x, -2 * g.se, 2 * g.se, color="gray", alpha=0.2, label="±2 SE")
        ax.plot(g.x, g.r, "o-", ms=3, lw=1)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel=label, ylabel="Mean raw residual", title=f"Binned residuals: {label}")
    for ax in np.atleast_1d(axes).ravel()[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_cell_residuals(t):
    """Mean raw residual by DTI x loan type with 95% CI (t has dti, loan_type, mean, lo, hi, n)."""
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = np.arange(len(DTI_ORDER))
    for i, lt in enumerate(MODEL_TYPES):
        d = t[t.loan_type == lt].set_index("dti_cat").reindex(DTI_ORDER)
        ax.errorbar(x + (i - 1) * 0.2, 100 * d["mean"], yerr=[100 * (d["mean"] - d.lo), 100 * (d.hi - d["mean"])],
                    fmt="o", ms=4, capsize=2, color=COLORS[lt], label=lt)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, DTI_ORDER)
    ax.set(xlabel="Debt-to-income category (%)", ylabel="Mean residual (percentage points)",
           title="Mean raw residual (observed - predicted) by DTI x loan type, test set, 95% CI")
    ax.legend(title="Loan type")
    fig.tight_layout()
    return fig


def plot_influence(h, cooks, y, p):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    a.scatter(p, h, s=3, alpha=0.3, c=np.where(y == 1, "#D55E00", "#0072B2"))
    a.axhline(2 * np.mean(h), color="k", ls=":", lw=1)
    a.set(xlabel="Fitted probability", ylabel="Leverage (hat value)", title="Leverage vs fitted value (orange = denied)",
          yscale="log")
    b.semilogy(np.sort(cooks)[::-1][:2000], lw=1.2)
    b.axhline(4 / len(cooks), color="k", ls=":", lw=1, label="4/n")
    b.set(xlabel="Rank of observation", ylabel="Cook's distance", title="Largest 2,000 Cook's distances")
    b.legend()
    fig.tight_layout()
    return fig


# ---------- inference ----------
def plot_std_probs(S):
    """Standardized denial probability by DTI category for each loan type (cluster-bootstrap CI)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 3]})
    t = S[S.scenario == "type"]
    a.bar(t.loan_type, t.avg_pred_denial_pct, yerr=[t.avg_pred_denial_pct - t.ci_low, t.ci_high - t.avg_pred_denial_pct],
          color=[COLORS[x] for x in t.loan_type], capsize=4)
    a.set(ylabel="Average predicted denial (%)", title="If everyone were assigned loan type...")
    c = S[S.scenario == "cell"]
    x = np.arange(len(DTI_ORDER))
    for i, lt in enumerate(MODEL_TYPES):
        d = c[c.loan_type == lt].set_index("dti").reindex(DTI_ORDER)
        thin = (d.n_cell < SPARSE_N).values
        b.errorbar(x[~thin] + (i - 1) * 0.1, d.avg_pred_denial_pct[~thin],
                   yerr=[(d.avg_pred_denial_pct - d.ci_low)[~thin], (d.ci_high - d.avg_pred_denial_pct)[~thin]],
                   marker="o", ms=4, capsize=2, color=COLORS[lt], label=lt)
        b.scatter(x[thin] + (i - 1) * 0.1, d.avg_pred_denial_pct[thin], marker="x", color=COLORS[lt], s=30)
    b.set_xticks(x, DTI_ORDER)
    b.set(xlabel="Debt-to-income category (%)", ylabel="Average predicted denial (%)",
          title="If everyone had DTI category d and loan type t (x = observed cell n < 50)")
    b.legend(title="Loan type")
    fig.tight_layout()
    return fig


def plot_residual_scatter(items):
    """items: list of (title, p, y, residual frame) -> raw / Pearson / deviance residuals against predicted log-odds."""
    from scipy.special import logit
    fig, axes = plt.subplots(len(items), 3, figsize=(15, 3.9 * len(items)), squeeze=False)
    for row, (title, p, y, r) in zip(axes, items):
        x = logit(np.clip(p, 1e-4, 1 - 1e-4))
        for ax, kind in zip(row, ["raw", "pearson", "deviance"]):
            ax.scatter(x, r[kind], s=2, alpha=0.25, c=np.where(y == 1, "#D55E00", "#0072B2"))
            ax.axhline(0, color="k", lw=0.8)
            ax.set(xlabel="Predicted log-odds", ylabel=f"{kind.capitalize()} residual", title=f"{title}: {kind} residuals")
    fig.tight_layout()
    return fig


def plot_gap_progression(gaps, groups, models):
    """Percentage-point gap (95% CI) for each group as controls are added (x = nested model)."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(models))
    for k, g in enumerate(groups):
        d = gaps[gaps.group == g].set_index("model").loc[models]
        ax.errorbar(x + (k - (len(groups) - 1) / 2) * 0.09, d.gap_pp, yerr=[d.gap_pp - d.ci_low, d.ci_high - d.gap_pp],
                    marker="o", ms=4, capsize=2, lw=1.2, label=g)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [m.split(" ", 1)[0] for m in models])
    ax.set(xlabel="Nested model (controls added left to right; see table)", ylabel="Denial gap vs reference (percentage points)",
           title="Demographic denial gaps as controls are added (lender-cluster bootstrap 95% CI)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_partial_dependence(pd_tab, models):
    """Average predicted denial by DTI category, one line per loan type; dashed = baseline, solid = ML model."""
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for lt in MODEL_TYPES:
        for name, ls in models.items():
            d = pd_tab[(pd_tab.loan_type == lt) & (pd_tab.model == name)].set_index("dti_cat").reindex(DTI_ORDER)
            ax.plot(DTI_ORDER, 100 * d.avg_pred, ls=ls, marker="o", ms=4, color=COLORS[lt], label=f"{lt}, {name}")
    ax.set(xlabel="Debt-to-income category (%)", ylabel="Average predicted denial (%)",
           title="Partial dependence on DTI category x loan type (test set; dashed = baseline logistic)")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    return fig


def plot_permutation(perm, obs, df):
    """Null distribution of the permutation score statistic with the observed value."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(perm, bins=40, color="#56B4E9", edgecolor="white")
    if obs > 3 * perm.max():
        ax.annotate(f"observed = {obs:,.0f}\n(far to the right, off scale)", xy=(perm.max(), ax.get_ylim()[1] * 0.6),
                    xytext=(perm.min(), ax.get_ylim()[1] * 0.8), arrowprops={"arrowstyle": "->"})
    else:
        ax.axvline(obs, color="#D55E00", lw=2, label=f"observed = {obs:,.1f}")
        ax.legend()
    ax.set(xlabel="Score statistic for the DTI x loan-type interaction", ylabel="Permutations",
           title=f"Permutation null distribution (asymptotic chi-square df = {df})")
    fig.tight_layout()
    return fig


def plot_importance(imp):
    """Grouped bars of the log-loss increase when a variable is shuffled; imp = {model: DataFrame}."""
    names = list(imp)
    order = imp[names[0]].index
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.8))
    y = np.arange(len(order))
    for k, n in enumerate(names):
        d = imp[n].reindex(order)
        ax.barh(y + (k - 0.5) * 0.38, d.logloss_increase, 0.38, xerr=d.logloss_increase_sd, label=n, capsize=2)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set(xlabel="Increase in test log loss when the variable is shuffled", title="Permutation importance (test set, 5 shuffles)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_roc_pr(y, preds):
    """ROC and precision-recall curves for the compared models."""
    from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, (name, p) in enumerate(preds.items()):
        f, t, _ = roc_curve(y, p)
        a.plot(f, t, color=f"C{k}", label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        b.plot(rc, pr, color=f"C{k}", label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
    a.plot([0, 1], [0, 1], "k:", lw=1)
    b.axhline(np.mean(y), color="k", ls=":", lw=1, label="no skill")
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)")
    a.legend(loc="lower right")
    b.legend()
    fig.tight_layout()
    return fig


def plot_loss_by_cell(tab):
    """Mean log loss and share of total loss by DTI category, for each model (tab: model, dti_cat, mean_loss, share)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.6))
    x = np.arange(len(DTI_ORDER))
    models = list(dict.fromkeys(tab.model))
    for k, mdl in enumerate(models):
        d = tab[tab.model == mdl].set_index("dti_cat").reindex(DTI_ORDER)
        a.bar(x + (k - 0.5) * 0.38, d.mean_loss, 0.38, label=mdl)
        b.bar(x + (k - 0.5) * 0.38, 100 * d.share, 0.38, label=mdl)
    for ax in (a, b):
        ax.set_xticks(x, DTI_ORDER)
        ax.set_xlabel("Debt-to-income category (%)")
        ax.legend()
    a.set(ylabel="Mean log loss per application", title="Where the loss is large: mean log loss by DTI")
    b.set(ylabel="Share of total test log loss (%)", title="Where the loss comes from: share of total by DTI")
    fig.tight_layout()
    return fig


def plot_paired_diffs(row, ml, base):
    """row: Series with <metric>_diff, _diff_ci_low, _diff_ci_high -> four small interval plots."""
    metrics = [("log_loss", "Log loss"), ("brier", "Brier score"), ("auc", "AUC"), ("pr_auc", "PR-AUC")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 2.8))
    for ax, (k, lab) in zip(axes, metrics):
        d, lo, hi = row[f"{k}_diff"], row[f"{k}_diff_ci_low"], row[f"{k}_diff_ci_high"]
        ax.errorbar([d], [0], xerr=[[d - lo], [hi - d]], fmt="o", capsize=4, color="#0072B2")
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.set_yticks([])
        ax.set(xlabel=f"{ml} - {base}", title=lab)
    fig.tight_layout()
    return fig

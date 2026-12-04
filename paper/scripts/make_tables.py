"""Generate the manuscript's LaTeX tables from the notebook's CSV outputs.

    python paper/scripts/make_tables.py

Reads reports/tables/*.csv and writes booktabs `tabular` fragments to paper/tables/, which the
sections \\input. Nothing is typed by hand, so re-running the notebook and then this script keeps the
paper in step with the results.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "reports" / "tables"
OUT = REPO / "paper" / "tables"

MODEL_NAMES = {
    "hist_gradient_boosting": "Hist.\\ gradient boosting",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "logistic_regression": "Logistic regression",
    "mlp": "Multilayer perceptron",
    "k_nearest_neighbours": "$k$-nearest neighbours",
    "gaussian_naive_bayes": "Gaussian naive Bayes",
    "decision_tree": "Decision tree",
    "red_flag_rule": "Red-flag rule (baseline)",
    "majority_baseline": "Majority class (baseline)",
}


def tex(s) -> str:
    """Escape text for LaTeX."""
    s = str(s)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\^{}")]:
        s = s.replace(a, b)
    return s


def code(s) -> str:
    return f"\\texttt{{{tex(s)}}}"


def f3(x) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}"


def pct(x, d=1) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}\\%"


def write(name: str, colspec: str, header: list[str], rows: list[list[str]], midrules: tuple[int, ...] = ()):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", f"paper/tables/{name}.tex")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(SRC / f"{name}.csv")


# ---------------------------------------------------------------------------------------------------
def data_sources():
    t = read("t01_data_provenance")
    roles = {"labelled corpus": "Training + evaluation", "out-of-source phishing probe": "Evaluation only (recall)",
             "out-of-source legitimate probe": "Evaluation only (FPR)"}
    rows = [[code(r.file), tex(r.source.split(" (")[0]), tex(r.licence.split(" (")[0]), roles[r.role],
             f"{r.size_kb:,.0f}", "yes" if r.matches_study_snapshot else "no"] for r in t.itertuples()]
    write("tab_data_sources", "llllrc", ["File", "Source", "Licence", "Role", "KB", "SHA-256 match"], rows)


def cleaning_and_balance():
    flow = read("t02_cleaning_flow")
    rows = [[tex(r.step), f"{r.records:,}", f"{r.removed:,}"] for r in flow.itertuples()]
    write("tab_cleaning", "lrr", ["Step", "Records", "Removed"], rows)

    bal = read("t03_class_balance").set_index("class")
    conc = read("t05_domain_concentration").set_index("class")
    scheme = read("t04_scheme_by_class").set_index("scheme")
    www = read("t22_www_prefix_by_class").set_index("class")
    rows = []
    for c in ("legitimate", "phishing"):
        rows.append([c.capitalize(), f"{bal.loc[c, 'urls']:,}", pct(bal.loc[c, "share"]),
                     f"{bal.loc[c, 'unique_domains']:,}", f"{conc.loc[c, 'urls_per_domain_mean']:.2f}",
                     f"{conc.loc[c, 'largest_domain_urls']:,}", pct(scheme.loc["https", c]),
                     pct(www.loc[c, "starts_with_www"])])
    write("tab_class_balance", "lrrrrrrr",
          ["Class", "URLs", "Share", "Domains", "URLs/domain", "Largest domain", "HTTPS", "Starts \\texttt{www.}"],
          rows)


def feature_groups():
    tax = read("t06_feature_taxonomy")
    imp = read("t26_feature_importance").set_index("feature")
    abl = read("t28_feature_group_ablation").set_index("group")
    rows = []
    for g, part in tax.groupby("group", sort=False):
        top = imp.loc[part["feature"]].sort_values("perm_importance_mean", ascending=False).index[:3]
        rows.append([tex(g.capitalize()), str(len(part)), ", ".join(code(f) for f in top),
                     f3(abl.loc[g, "pr_auc_group_only"]), f"{abl.loc[g, 'drop_when_removed']:.4f}"])
    write("tab_feature_groups", "lrp{6.2cm}rr",
          ["Family", "$n$", "Most important members (permutation)", "Alone", "Drop if removed"], rows)


def univariate_top():
    u = read("t07_univariate_feature_analysis")
    u = u.reindex(u["cliffs_delta"].abs().sort_values(ascending=False).index).head(12)
    rows = [[code(r.feature), tex(r.group), f"{r.mean_phishing:.2f}", f"{r.mean_legitimate:.2f}",
             f"{r.cliffs_delta:+.3f}", tex(r.effect), f"{r.mutual_info:.3f}"] for r in u.itertuples()]
    write("tab_univariate", "llrrrlr",
          ["Feature", "Family", "Mean (phish.)", "Mean (legit.)", "Cliff's $\\delta$", "Effect", "MI"], rows)


def default_models():
    t = read("t11_default_models_cv_summary")
    rows = [[MODEL_NAMES[r.model], "\\checkmark" if r.explainable else "",
             f"{r.pr_auc_mean:.3f} $\\pm$ {r.pr_auc_std:.3f}", f3(r.roc_auc_mean), f3(r.f1_mean),
             f3(r.accuracy_mean), f3(r.brier_mean), f"{r.fit_seconds_mean:.2f}"] for r in t.itertuples()]
    write("tab_default_models", "lcrrrrrr",
          ["Model", "Exact expl.", "PR-AUC", "ROC-AUC", "F1", "Acc.", "Brier", "Fit (s)"], rows)


def tuning_and_selection():
    tun = read("t13_tuning_summary").set_index("model")
    rep = read("t14_repeated_cv_tuned_models")
    tt = read("t15_corrected_ttests")
    pvals = {c.split(" vs ")[1]: r for c, r in zip(tt["comparison"], tt.itertuples())}
    rows = []
    for r in rep.itertuples():
        p = pvals.get(r.model)
        rows.append([MODEL_NAMES[r.model], str(tun.loc[r.model, "configurations_tried"]),
                     f3(tun.loc[r.model, "default_pr_auc"]), f3(tun.loc[r.model, "tuned_pr_auc"]),
                     f"{r.pr_auc_mean:.3f} $\\pm$ {r.pr_auc_std:.3f}",
                     "--" if p is None else f"{p.mean_pr_auc_difference:+.4f}",
                     "--" if p is None else f"{p.t:.2f}",
                     "\\emph{selected}" if p is None else f"{p.p_corrected:.3f}"])
    write("tab_selection", "lrrrrrrr",
          ["Model", "Configs", "Default", "Tuned", "3$\\times$5 CV PR-AUC", "Best $-$ model", "$t$",
           "$p_{\\text{corr}}$"], rows)

    best = json.loads(tun.loc["hist_gradient_boosting", "best_params"])
    rows = [[code(k), f"{v:.4g}" if isinstance(v, float) else tex(v)] for k, v in sorted(best.items())]
    write("tab_hyperparameters", "lr", ["Hyperparameter", "Value"], rows)


def test_results():
    t = read("t16_test_metrics_with_ci")
    names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall (sensitivity)",
             "specificity": "Specificity", "f1": "F1", "mcc": "MCC", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
             "brier": "Brier score (lower is better)"}
    rows = [[names[r.metric], f3(r.estimate), f"{r.ci95_low:.3f}--{r.ci95_high:.3f}"] for r in t.itertuples()]
    write("tab_test_metrics", "lrr", ["Metric", "Estimate", "95\\% cluster-bootstrap CI"], rows)

    a = read("t17_all_models_on_test")
    order = ["hist_gradient_boosting", "random_forest", "extra_trees", "logistic_regression", "red_flag_rule"]
    a = a.set_index("model").loc[order]
    rows = [[MODEL_NAMES[m] + (" $^\\star$" if r.selected else ""), f3(r.pr_auc), f3(r.roc_auc), f3(r.accuracy),
             f3(r.precision), f3(r.recall), f3(r.specificity), f3(r.mcc), f"{int(r.fp)}", f"{int(r.fn)}"]
            for m, r in a.iterrows()]
    write("tab_all_models_test", "lrrrrrrrrr",
          ["Model", "PR-AUC", "ROC-AUC", "Acc.", "Prec.", "Rec.", "Spec.", "MCC", "FP", "FN"], rows)


def bands_and_calibration():
    b = read("t19_risk_band_validation")
    names = {"likely_benign": "Likely benign ($p<0.5$)", "suspicious": "Suspicious ($0.5 \\le p < 0.8$)",
             "high_risk": "High risk ($p \\ge 0.8$)"}
    rows = [[names[r.band], f"{r.urls:,}", pct(r.share_of_test), f3(r.mean_predicted), pct(r.observed_phishing_rate)]
            for r in b.itertuples()]
    write("tab_risk_bands", "lrrrr", ["Band", "URLs", "Share", "Mean $p$", "Observed phishing"], rows)

    c = read("t20_calibration")
    rows = [[tex(r.model), f"{r.brier:.4f}", f"{r.ece:.4f}", f3(r.pr_auc)] for r in c.itertuples()]
    write("tab_calibration", "lrrr", ["Model", "Brier", "ECE", "PR-AUC"], rows)


def leakage():
    t = read("t21_leakage_study")
    rows = [[MODEL_NAMES[r.model], tex(r.protocol), f3(r.pr_auc),
             "--" if r.pr_auc_inflation_vs_grouped == 0 else f"{r.pr_auc_inflation_vs_grouped:+.3f}",
             f3(r.f1), "--" if r.f1_inflation_vs_grouped == 0 else f"{r.f1_inflation_vs_grouped:+.3f}",
             f3(r.accuracy)] for r in t.itertuples()]
    write("tab_leakage", "llrrrrr",
          ["Model", "Protocol", "PR-AUC", "Inflation", "F1", "Inflation", "Acc."], rows, midrules=(3,))


def robustness():
    t = read("t23_robustness_meaning_preserving_edits")
    rows = [[tex(r["feature set"]), f"{r['cv_pr_auc']:.3f} $\\pm$ {r['cv_pr_auc_std']:.3f}",
             pct(r["flip rate: toggle www."]), pct(r["flip rate: upper-case host"]),
             pct(r["flip rate: toggle trailing slash (home pages)"])] for _, r in t.iterrows()]
    write("tab_robustness", "lrrrr",
          ["Feature set", "Grouped-CV PR-AUC", "Toggle \\texttt{www.}", "Upper-case host", "Trailing slash"], rows)


def out_of_source():
    t = read("t24_out_of_source_probes")
    rows = [[tex(r.probe), tex(r.subset), tex(r.metric), f"{r.urls:,}", f"{r.flagged:,}", pct(r.rate),
             f"{100 * r.wilson95_low:.1f}--{100 * r.wilson95_high:.1f}\\%"] for r in t.itertuples()]
    write("tab_out_of_source", "lllrrrr", ["Probe", "Subset", "Proxy for", "URLs", "Flagged", "Rate", "Wilson 95\\% CI"],
          rows)


def importance():
    t = read("t26_feature_importance").head(10)
    rows = [[str(i + 1), code(r.feature), tex(r.group), f"{r.perm_importance_mean:.4f} $\\pm$ {r.perm_importance_std:.4f}"]
            for i, r in enumerate(t.itertuples())]
    write("tab_importance", "rllr", ["", "Feature", "Family", "PR-AUC drop when permuted"], rows)


def ablation_and_learning():
    t = read("t28_feature_group_ablation")
    rows = [[tex(r.group.capitalize()), str(r.n_features), f3(r.pr_auc_without_group), f"{r.drop_when_removed:.4f}",
             f3(r.pr_auc_group_only)] for r in t.itertuples()]
    write("tab_ablation", "lrrrr", ["Family removed", "$n$", "PR-AUC without", "Drop", "PR-AUC alone"], rows)

    lc = read("t29_learning_curve")
    rows = [[f"{r.training_urls:,}", f3(r.train_pr_auc), f"{r.cv_pr_auc:.3f} $\\pm$ {r.cv_pr_auc_std:.3f}"]
            for r in lc.itertuples()]
    write("tab_learning_curve", "rrr", ["Training URLs", "Training PR-AUC", "Validation PR-AUC"], rows)


def errors():
    t = read("t30_error_rates_by_segment")
    keep = t[t["segment"].isin(["HTTPS", "URL length", "brand outside domain"])].copy()
    label = {("HTTPS", "0.0"): "HTTP", ("HTTPS", "1.0"): "HTTPS",
             ("brand outside domain", "0.0"): "no", ("brand outside domain", "1.0"): "yes"}
    rows = [[tex(r.segment), tex(label.get((r.segment, str(r.value)), r.value)), f"{int(r.legit_urls):,}", pct(r.fpr),
             f"{int(r.phish_urls):,}", pct(r.fnr)] for r in keep.itertuples()]
    write("tab_errors", "llrrrr", ["Segment", "Value", "Legit.\\ URLs", "FPR", "Phish.\\ URLs", "FNR"], rows,
          midrules=(2, 6))


def cost():
    t = read("t33_computational_cost")
    rows = [[tex(r.quantity), f"{r.value:.2f}"] for r in t.itertuples()]
    write("tab_cost", "lr", ["Quantity", "Value"], rows)


def feature_list():
    """All 57 features (appendix), as a longtable that can break across pages."""
    tax = read("t06_feature_taxonomy")
    uni = read("t07_univariate_feature_analysis").set_index("feature")
    lines = ["\\begin{longtable}{@{}rp{4.1cm}p{8.3cm}r@{}}",
             "\\caption{The 57 lexical features of schema 2.0.0, computed on the canonical URL, with their univariate "
             "effect size (Cliff's $\\delta$; positive: more typical of phishing).}\\label{tab:feature-list}\\\\",
             "\\toprule", "\\# & Feature & Description & $\\delta$ \\\\", "\\midrule", "\\endfirsthead",
             "\\toprule", "\\# & Feature & Description & $\\delta$ \\\\", "\\midrule", "\\endhead",
             "\\bottomrule", "\\endfoot"]
    group = None
    for i, r in enumerate(tax.itertuples(), 1):
        if r.group != group:
            group = r.group
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{tex(group.capitalize())}}}}} \\\\")
        lines.append(f"{i} & {code(r.feature)} & {tex(r.description)} & {uni.loc[r.feature, 'cliffs_delta']:+.2f} \\\\")
    lines += ["\\end{longtable}", ""]
    (OUT / "tab_feature_list.tex").write_text("\n".join(lines), encoding="utf-8")
    print("wrote paper/tables/tab_feature_list.tex")


if __name__ == "__main__":
    feature_list()
    data_sources()
    cleaning_and_balance()
    feature_groups()
    univariate_top()
    default_models()
    tuning_and_selection()
    test_results()
    bands_and_calibration()
    leakage()
    robustness()
    out_of_source()
    importance()
    ablation_and_learning()
    errors()
    cost()

"""The committed results (reports/) must be internally consistent: the paper quotes them."""
import json

import pandas as pd
import pytest

from conftest import REPO

TABLES = REPO / "reports" / "tables"
SUMMARY = json.loads((REPO / "reports" / "results_summary.json").read_text(encoding="utf-8"))


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def test_test_set_is_domain_disjoint():
    audit = table("t09_split_audit")
    assert (audit["domains_shared_with_other_set"] == 0).all()


def test_cleaning_flow_adds_up():
    flow = table("t02_cleaning_flow")
    assert (flow["records"].shift(1).fillna(flow["records"].iloc[0]) - flow["removed"] == flow["records"]).all()
    split = table("t09_split_audit")
    assert split["urls"].sum() == flow["records"].iloc[-1] == table("t03_class_balance")["urls"].sum()


def test_confusion_matrix_matches_test_set_and_metrics():
    cm = SUMMARY["test_metrics"]["confusion_matrix"]
    n_test = int(table("t09_split_audit").set_index("set").loc["test (held out)", "urls"])
    assert sum(cm.values()) == n_test
    m = SUMMARY["test_metrics"]
    assert m["precision"] == pytest.approx(cm["tp"] / (cm["tp"] + cm["fp"]))
    assert m["recall"] == pytest.approx(cm["tp"] / (cm["tp"] + cm["fn"]))
    assert m["specificity"] == pytest.approx(cm["tn"] / (cm["tn"] + cm["fp"]))
    assert m["accuracy"] == pytest.approx((cm["tp"] + cm["tn"]) / n_test)


def test_summary_agrees_with_test_metrics_table():
    t16 = table("t16_test_metrics_with_ci").set_index("metric")
    for metric, row in t16.iterrows():
        assert SUMMARY["test_metrics"][metric] == pytest.approx(row["estimate"])
        assert SUMMARY["test_metrics_ci95"][metric] == pytest.approx([row["ci95_low"], row["ci95_high"]])
        assert row["ci95_low"] <= row["estimate"] <= row["ci95_high"]


def test_selected_model_is_best_explainable_in_repeated_cv():
    rep = table("t14_repeated_cv_tuned_models")
    eligible = rep[rep["explainable"]]
    assert eligible.loc[eligible["pr_auc_mean"].idxmax(), "model"] == SUMMARY["selected_model"]
    ttests = table("t15_corrected_ttests")
    assert ttests["significant_at_0.05"].all() and (ttests["p_corrected"] < 0.05).all()


def test_leakage_inflation_is_relative_to_grouped_protocol():
    leak = table("t21_leakage_study")
    for model, rows in leak.groupby("model"):
        grouped = rows.set_index("protocol").loc["domain-grouped 5-fold", "pr_auc"]
        for _, r in rows.iterrows():
            assert r["pr_auc_inflation_vs_grouped"] == pytest.approx(r["pr_auc"] - grouped)
            assert r["pr_auc_inflation_vs_grouped"] >= 0


def test_deployed_feature_set_never_flips():
    rob = table("t23_robustness_meaning_preserving_edits").set_index("feature set")
    deployed = rob.loc["57 features, canonical URL (deployed)"]
    assert all(deployed[c] == 0 for c in rob.columns if c.startswith("flip rate"))


def test_every_figure_referenced_by_number_exists():
    figures = sorted(p.name for p in (REPO / "reports" / "figures").glob("fig*.png"))
    assert [f[:5] for f in figures] == [f"fig{i:02d}" for i in range(1, 18)]

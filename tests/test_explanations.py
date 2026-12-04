"""Exactness of the per-URL explanations for every deployable model family (RQ2, notebook section 15)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from threatlens_features.explanation_service import compute_model_evidence
from threatlens_features.feature_extractor import FEATURE_NAMES, extract_features

MODELS = {
    "coefficient_log_odds": lambda: Pipeline([("scaler", StandardScaler()),
                                              ("clf", LogisticRegression(max_iter=2000))]),
    "tree_path/random_forest": lambda: Pipeline([("clf", RandomForestClassifier(n_estimators=25, random_state=0))]),
    "tree_path/extra_trees": lambda: Pipeline([("clf", ExtraTreesClassifier(n_estimators=25, random_state=0))]),
    "tree_path_log_odds": lambda: Pipeline([("clf", HistGradientBoostingClassifier(
        max_iter=40, max_leaf_nodes=15, min_samples_leaf=5, random_state=0))]),
}


@pytest.fixture(scope="module")
def data(synthetic_corpus):
    urls, y = synthetic_corpus
    X = pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES).astype(float)
    return urls, X, np.asarray(y)


@pytest.mark.parametrize("name", MODELS)
def test_contributions_reproduce_predict_proba(name, data):
    urls, X, y = data
    model = MODELS[name]().fit(X.values, y)
    expected_method = name.split("/")[0]
    for url in urls[::7]:
        evidence = compute_model_evidence(model, extract_features(url))
        assert evidence["method"] == expected_method
        check = evidence["probability_check"]
        assert check["exact"], (url, check)
        assert set(evidence["contributions"]) <= set(FEATURE_NAMES)  # trees report only features they split on


def test_boosting_contributions_average_to_zero_over_training_data(data):
    """With expected (not Newton-step) node values the bias is the mean log-odds,
    so each feature's contribution averages to ~0 over the data the trees were fit on."""
    urls, X, y = data
    model = MODELS["tree_path_log_odds"]().fit(X.values, y)
    contribs = pd.DataFrame([compute_model_evidence(model, extract_features(u))["contributions"] for u in urls]).fillna(0.0)
    assert np.abs(contribs.mean()).max() < 1e-6


def test_unsupported_model_falls_back_without_fabricating_numbers(data):
    urls, X, y = data
    model = Pipeline([("clf", GaussianNB())]).fit(X.values, y)
    evidence = compute_model_evidence(model, extract_features(urls[0]))
    assert evidence["method"] == "rule_based_fallback"
    assert evidence["contributions"] == {} and evidence["bias"] is None

# Lexical Phishing-URL Detection with Exact, Per-URL Explanations

[![tests](https://github.com/AbdouSalamSisawo/Phishing-url-detection-ML/actions/workflows/tests.yml/badge.svg)](https://github.com/AbdouSalamSisawo/Phishing-url-detection-ML/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](requirements.txt)
[![Jupyter](https://img.shields.io/badge/notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](notebooks/threatlens_phishing_url_detection.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbdouSalamSisawo/Phishing-url-detection-ML/blob/main/notebooks/threatlens_phishing_url_detection.ipynb)
[![Data: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-lightgrey)](data/README.md)
[![Test PR-AUC](https://img.shields.io/badge/test%20PR--AUC-0.945%20(0.924%E2%80%930.962)-2a78d6)](reports/tables/t16_test_metrics_with_ci.csv)
[![Explanations](https://img.shields.io/badge/explanations-exact%20per%20URL-1baf7a)](reports/tables/t27_explanation_exactness.csv)
[![Manuscript](https://img.shields.io/badge/manuscript-LaTeX-008080?logo=latex&logoColor=white)](paper/)

The research behind the **[ThreatLens AI](https://github.com/AbdouSalamSisawo/ThreatLens-AI)** phishing-URL classifier. It is a reproducible study that goes from raw public data to a deployed model that explains every prediction exactly. The classifier reads **only the URL string**: it never fetches the page and never queries a reputation service.

School of Computing & Informatics, Albukhary International University.

---

## Contents

- [Headline results](#headline-results)
- [Research questions](#research-questions)
- [Research workflow](#research-workflow)
- [Evaluation protocol](#evaluation-protocol)
- [Selected figures](#selected-figures)
- [Repository layout](#repository-layout)
- [Reproducing the study](#reproducing-the-study)
- [Relationship to ThreatLens AI](#relationship-to-threatlens-ai)
- [Design principles](#design-principles)
- [Manuscript](#manuscript)
- [Citation](#citation)

## Headline results

These are measured on **2,110 held-out URLs from 1,288 registrable domains that never appear in training**. Intervals are 95% CIs from a cluster bootstrap that resamples domains.

| PR-AUC | ROC-AUC | Accuracy | Precision | Recall | MCC | Brier · ECE |
|---|---|---|---|---|---|---|
| **0.945** (0.924–0.962) | 0.950 (0.934–0.964) | 0.887 | 0.882 | 0.861 | 0.770 | 0.084 · 0.025 |

| Finding | Evidence |
|---|---|
| Tuned **histogram gradient boosting** is significantly better than every other family (corrected *p* ≤ 0.047), and its per-URL explanations remain **exact**, so explainability costs **0.000 PR-AUC** | [t14](reports/tables/t14_repeated_cv_tuned_models.csv), [t15](reports/tables/t15_corrected_ttests.csv), [t27](reports/tables/t27_explanation_exactness.csv) |
| Random splits and the dataset's official split place about **49% of evaluation URLs on domains seen in training** and **inflate PR-AUC by about 0.03** | [t21](reports/tables/t21_leakage_study.csv) |
| A **`www.` crawl artefact** (67% of legitimate vs 21% of phishing URLs) lets raw-URL models flip **24–27%** of decisions when `www.` is toggled. Canonical features flip **0%** | [t22](reports/tables/t22_www_prefix_by_class.csv), [t23](reports/tables/t23_robustness_meaning_preserving_edits.csv) |
| Out of source: **90.7%** recall on fresh OpenPhish URLs and a **1.4%** false-positive rate on the Majestic top 1,000 domains | [t24](reports/tables/t24_out_of_source_probes.csv) |
| Main weakness: **short look-alike domains** with no suspicious vocabulary (FNR 41% in the shortest URL quartile vs 3% in the longest) | [t30](reports/tables/t30_error_rates_by_segment.csv) |
| 0.6 MB model; about 15 ms to score and 25 ms to explain one URL on one CPU core | [t33](reports/tables/t33_computational_cost.csv) |

## Research questions

| | Question |
|---|---|
| **RQ1** | How accurately can phishing URLs be detected from the URL string alone? |
| **RQ2** | Which model family performs best, and what does requiring *exact* per-URL explanations cost? |
| **RQ3** | How much do random train/test splits overestimate performance compared with domain-disjoint splits? |
| **RQ4** | Does the model generalise to phishing and legitimate URLs from sources it never saw? |
| **RQ5** | Which lexical signals drive the predictions, and where does the model fail? |
| **RQ6** | Are predictions stable under edits that do not change where a link leads (e.g. adding `www.`)? |

## Research workflow

![Research workflow](docs/images/workflow.png)

```mermaid
flowchart LR
    subgraph D[Data]
        A[Public sources<br/>SHA-256 verified] --> B[Clean + de-duplicate<br/>11,430 → 11,203 URLs]
    end
    subgraph F[Features]
        C[57 lexical features<br/>on canonical URLs]
    end
    subgraph M[Model selection: development set only]
        E[8 learners + 2 baselines<br/>grouped 5-fold CV] --> G[Randomised tuning] --> H[3×5 repeated CV<br/>corrected t-tests<br/>pre-registered rule]
    end
    subgraph V[Evaluation]
        I[Domain-disjoint test set<br/>used once] --> J[Calibration · leakage ·<br/>robustness · out-of-source]
    end
    subgraph X[Analysis + deployment]
        K[Importance · ablation ·<br/>error analysis · cost] --> L[Export artefacts<br/>+ backend validator]
    end
    B --> C --> E
    H --> I
    J --> K
```

| § | Stage | Output |
|---|---|---|
| 1 | Environment and reproducibility settings | package versions, seed |
| 2 | Data acquisition from the original sources + SHA-256 verification | `data/raw/`, [provenance table](reports/tables/t01_data_provenance.csv) |
| 3 | Cleaning: label normalisation, invalid URLs, label conflicts, de-duplication | `data/processed/`, [cleaning flow](reports/tables/t02_cleaning_flow.csv) |
| 4 | Exploratory data analysis | class balance, URL structure, TLDs, domain concentration |
| 5 | Feature extraction (57 features on canonical URLs) + univariate analysis | Cliff's δ, mutual information, correlation |
| 6 | Experimental protocol: domain-disjoint test split, grouped cross-validation | [split audit](reports/tables/t09_split_audit.csv) (zero domain overlap) |
| 7 | Baselines and model comparison | 8 learners + 2 baselines under grouped CV |
| 8 | Hyperparameter tuning | tuned configurations |
| 9 | Statistical comparison and pre-registered model selection | Nadeau–Bengio corrected resampled *t*-tests |
| 10 | Held-out test evaluation with cluster-bootstrap CIs | final metrics, ROC/PR curves |
| 11 | Threshold, risk-band and calibration analysis | reliability diagram, band validation |
| 12 | Leakage study: random vs domain-disjoint splits | inflation estimate |
| 13 | Robustness to meaning-preserving edits (`www.`, host case, trailing slash) | flip rates |
| 14 | Out-of-source generalisation (OpenPhish, Majestic) | recall / false-positive probes |
| 15 | Interpretability: permutation importance, partial dependence, exact local explanations | importance figures, exactness check |
| 16 | Ablation and learning curve | feature-group contributions |
| 17 | Error analysis | error rates by URL segment |
| 18 | Computational cost | training time, latency, model size |
| 19 | Export of the four artefacts (+ deployment and validation when a backend is configured) | `artifacts/` |
| 20 | Findings, limitations, threats to validity | — |

## Evaluation protocol

![Evaluation protocol](docs/images/evaluation_protocol.png)

No registrable domain is shared between training and evaluation data. All model selection uses grouped cross-validation on the development set, and **the test set is used once**.

## Selected figures

All 17 figures are in [`reports/figures/`](reports/figures/) and all 34 tables in [`reports/tables/`](reports/tables/).

| | |
|---|---|
| ![Tuned models under repeated grouped CV](reports/figures/fig07_tuned_models_repeated_cv.png) | ![ROC and PR curves on the test set](reports/figures/fig09_roc_pr_curves.png) |
| **Fig. 7** Tuned models under 3×5 repeated grouped CV | **Fig. 9** ROC and precision–recall curves on the held-out test set |
| ![Calibration](reports/figures/fig11_calibration.png) | ![Robustness versus accuracy](reports/figures/fig12_robustness_vs_accuracy.png) |
| **Fig. 11** Reliability diagram | **Fig. 12** Accuracy vs robustness to meaning-preserving edits |
| ![Permutation importance](reports/figures/fig13_permutation_importance.png) | ![Feature-group ablation](reports/figures/fig16_feature_group_ablation.png) |
| **Fig. 13** Permutation importance on the test set | **Fig. 16** Feature-group ablation |

<details>
<summary>More figures (EDA, features, thresholds, explanations, learning curve)</summary>

| | |
|---|---|
| ![](reports/figures/fig01_url_length_by_class.png) | ![](reports/figures/fig02_top_tlds_by_class.png) |
| **Fig. 1** URL length by class | **Fig. 2** Top TLDs by class |
| ![](reports/figures/fig03_domain_concentration.png) | ![](reports/figures/fig04_feature_effect_sizes.png) |
| **Fig. 3** Domain concentration | **Fig. 4** Feature effect sizes (Cliff's δ) |
| ![](reports/figures/fig06_default_model_comparison.png) | ![](reports/figures/fig08_confusion_matrix.png) |
| **Fig. 6** Default-configuration model comparison | **Fig. 8** Confusion matrix |
| ![](reports/figures/fig10_threshold_sweep.png) | ![](reports/figures/fig15_local_explanations.png) |
| **Fig. 10** Threshold sweep | **Fig. 15** Exact local explanations |
| ![](reports/figures/fig14_partial_dependence.png) | ![](reports/figures/fig17_learning_curve.png) |
| **Fig. 14** Partial dependence | **Fig. 17** Learning curve |

</details>

## Repository layout

```
.
├── notebooks/
│   └── threatlens_phishing_url_detection.ipynb   the full study (run top to bottom)
├── threatlens_features/   verbatim copy of the backend's feature extractor + explanation service
├── data/                  downloaded by the notebook; not committed (see data/README.md)
│   ├── raw/               original source files, checksum-verified
│   └── processed/         cleaned corpus produced by the notebook
├── reports/
│   ├── figures/           every figure in the notebook (PNG)
│   ├── tables/            every results table (CSV)
│   └── results_summary.json
├── artifacts/             exported model artefacts (git-ignored, written by §19)
├── paper/                 LaTeX manuscript built from reports/
├── docs/images/           workflow and protocol diagrams (scripts/make_diagrams.py)
├── tests/                 pytest: extractor contract, exact explanations, results consistency
├── requirements.txt       pinned research environment
└── requirements-dev.txt   + pytest
```

## Reproducing the study

### Locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/threatlens_phishing_url_detection.ipynb   # Run All
```

A full run takes about 40–50 minutes on an 8-core laptop, most of it hyperparameter search. On the first run the notebook downloads any missing data from the original sources (see [data/README.md](data/README.md)), so it needs internet access then.

### Google Colab

Use the *Open in Colab* badge and run all cells. The first code cell clones this repository and installs `requirements.txt`. If Colab asks you to restart after installation, restart and *Run all* again.

### Tests

```bash
pip install -r requirements-dev.txt
python -m pytest                      # 42 tests; the backend-sync tests skip without a backend
```

The tests check the feature extractor's contract (57 documented features, invariance under `www.`, host case and trailing slash, no network access), that explanations reproduce `predict_proba` exactly for every deployable model family, and that the committed results are internally consistent.

## Relationship to ThreatLens AI

![System context](docs/images/system_context.png)

The **[ThreatLens AI](https://github.com/AbdouSalamSisawo/ThreatLens-AI)** web application serves the model, and this repository trains it. Both compute features with **the same code**: `threatlens_features/` is a verbatim copy of the backend's `app/services/feature_extractor.py` and `explanation_service.py`, with only their imports made package-relative.

To train and deploy into a checkout of the application:

```bash
THREATLENS_BACKEND=/path/to/ThreatLens-AI/backend jupyter lab notebooks/threatlens_phishing_url_detection.ipynb
```

With `THREATLENS_BACKEND` set, the notebook **refuses to train if the vendored modules differ from the backend**. §19 then copies the four artefacts (`phishing_model.joblib`, `model_metadata.json`, `metrics.json`, `feature_schema.json`) into `backend/artifacts/` and runs the backend's `scripts/validate_model.py`. Without it, the artefacts stay in `artifacts/`.

## Design principles

- **One feature extractor.** Training and serving use identical feature code, so train/serve skew is impossible by construction.
- **Domain-disjoint evaluation.** No registrable domain appears in both training and test data. Random splits leak domains and inflate scores; §12 measures by how much.
- **The test set is used once.** All model selection happens with cross-validation on the development set.
- **Selection is pre-registered.** The rule for choosing the deployed model is stated before the results are seen (§9).
- **Explainability is a requirement.** The deployed model must support exact per-URL explanations (coefficient, tree-path, or log-odds tree-path decomposition for gradient boosting).
- **Robust to free edits.** Features are computed on a canonical URL, so adding `www.` or changing the host's case cannot change a verdict (§13).
- **Safe display.** Any phishing URL shown in the notebook is defanged (`hxxp://example[.]com`) and never visited.

## Manuscript

The study is written up as a research manuscript in [`paper/`](paper/). Its tables are generated from `reports/tables/` by `paper/scripts/make_tables.py`, so the numbers in the paper are the numbers the notebook produced.

## Citation

If you use this work, please cite it as described in [`CITATION.cff`](CITATION.cff), and cite the dataset authors:

> Hannousse, A., & Yahiouche, S. (2021). Towards benchmark datasets for machine learning based website phishing detection: An experimental study. *Engineering Applications of Artificial Intelligence*, 104, 104347. https://doi.org/10.1016/j.engappai.2021.104347

## Data and licences

The labelled corpus is CC-BY-4.0 (`pirocheto/phishing-url` on Hugging Face). The OpenPhish community feed and the Majestic Million are used for evaluation only, under their own terms. See [data/README.md](data/README.md). No licence file has been chosen for the code in this repository yet.

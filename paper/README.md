# Manuscript

The research manuscript for this study, written in LaTeX.

```
paper/
├── main.tex              preamble, title, and the order of sections
├── sections/             one file per section
├── tables/               GENERATED from ../reports/tables/*.csv (do not edit by hand)
├── scripts/make_tables.py
├── references.bib
└── latexmkrc
```

Figures are read directly from `../reports/figures/` (notebook output) and `../docs/images/` (diagrams from `scripts/make_diagrams.py`), so the paper always shows the current results.

## Building

```bash
cd paper
python scripts/make_tables.py      # only after re-running the notebook
latexmk -pdf main.tex              # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The GitHub Actions workflow `.github/workflows/paper.yml` builds `main.pdf` on every push that changes `paper/`, `reports/` or `docs/images/`. It uploads the PDF as the build artefact *manuscript*.

## After re-running the notebook

1. `python scripts/make_tables.py` regenerates every table.
2. The prose quotes some numbers in the text. Check them against `reports/tables/t34_key_results.csv` and `reports/results_summary.json`. The repository's `tests/test_reports.py` checks that those files agree with each other.

## Before submission

- [ ] Confirm the author list, affiliations and corresponding author in `main.tex`.
- [ ] **Verify every entry in `references.bib` against the publisher's record** (DOI, pages, volume). They were compiled from memory during drafting and only the dataset reference (Hannousse & Yahiouche, 2021) has been checked against arXiv metadata.
- [ ] Complete the AI-assistance and author-contribution statements (`sections/10_declarations.tex`).
- [ ] Choose a target venue and move the content into its template. The plain `article` class here is venue-neutral.
- [ ] Decide on a licence for the code before publishing the repository link in the paper.

# Report

LaTeX source of the final report (ACM `acmart`, `acmsmall` format), with the figures it uses.

- `main.tex` is the entry point. The sections are `abstract.tex` and `01-…08-*.tex`, the tables are in `tables/`, and the references are in `refs.bib`.
- `figures/*.pdf` are drawn by `python report/make_figures.py` from `results/final/`.
  `scripts/make_report_results.sh` runs this script as its last step.
- Each table's numbers come from the file named in the comment on its first line. The
  README's "Report tables and figures" section gives the command for each one.

To build the PDF, compile `main.tex` with the ACM `acmart` class, for example in Overleaf or with
`latexmk -pdf main.tex` in this folder.

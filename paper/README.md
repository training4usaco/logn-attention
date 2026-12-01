# Paper

- `main.tex` is the paper; `main.pdf` is the built copy.
- `data/` holds the evaluation outputs and routing diagnostics behind every number.
- `python3 stats.py` turns `data/` into `generated/results.tex` (accuracies, Wilson intervals, McNemar tests) and the figure data in `generated/*.dat`.
- `tectonic -X compile main.tex` builds the PDF.
- `./make_arxiv.sh` builds a self-contained `arxiv.tar.gz` and refuses if any number is missing.

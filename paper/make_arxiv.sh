#!/bin/bash
# Builds arxiv.tar.gz from main.tex plus the generated results, and refuses if any number is still TBD.
set -euo pipefail
cd "$(dirname "$0")"
FILES="generated/results.tex generated/depth_H32L6.dat generated/routing_depth.dat"
for f in $FILES; do
  [ -f "$f" ] || { echo "missing $f: run python3 stats.py first" >&2; exit 1; }
done
BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT
mkdir -p "$BUILD/generated"
cp main.tex "$BUILD/"
cp $FILES "$BUILD/generated/"
(cd "$BUILD" && tectonic -X compile main.tex >/dev/null 2>&1) || { echo "bundle does not compile on its own" >&2; exit 1; }
# Capture first: piping into grep -q under pipefail turns an early match into a failed pipeline.
text=$(pdftotext "$BUILD/main.pdf" -)
if grep -q "generated once evaluation results are available" <<< "$text"; then
  echo "a figure fell back to its placeholder; its data file is missing" >&2
  exit 1
fi
if grep -q "TBD" <<< "$text"; then
  echo "the bundle still prints TBD; some results are missing:" >&2
  grep -n "TBD" <<< "$text" >&2
  exit 1
fi
tar -czf arxiv.tar.gz -C "$BUILD" main.tex $FILES
cp "$BUILD/main.pdf" arxiv_preview.pdf
echo "wrote arxiv.tar.gz and arxiv_preview.pdf"

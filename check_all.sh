#!/bin/sh
# Every check of the repository, in order. The build comes first; the page
# checks follow; then the listings run, because the check of numbers compares
# the text with what the listings print; the tests of the tools and the offline
# part of the staleness detector come last.
# Usage: ./check_all.sh                  # the whole book
#        ./check_all.sh ch-N PAGE OUTDIR # one chapter, for authors working in parallel
set -e
cd "$(dirname "$0")"
ONLY=$1
PAGE=${2:-serving-advanced.html}
OUT=${3:-examples}
./build.sh "$PAGE"
python3 tools/check_isomorphism.py "$PAGE" ${ONLY:+--only="$ONLY"}
python3 tools/dia_lint.py "$PAGE"
python3 tools/style_lint.py
python3 tools/gloss_lines.py --check
python3 tools/check_terms.py "$PAGE" ${ONLY:+--only="$ONLY"}
python3 tools/check_contrast.py
python3 tools/check_fictional_data.py
python3 tools/check_configs.py "$PAGE"
python3 tools/check_flags.py "$PAGE"
./check_examples.sh "$PAGE" "$OUT"
python3 tools/check_numbers.py "$PAGE" "$OUT" ${ONLY:+--only="$ONLY"}
python3 tools/check_calculator.py "$OUT"
[ -n "$ONLY" ] || python3 -m pytest -q tests
python3 tools/check_drift.py --no-links

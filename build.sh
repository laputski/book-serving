#!/bin/sh
# Assemble the book: shell, Russian locale, English locale, page script.
# Each locale is the concatenation of parts/<locale>/*.html in file-name order.
# tools/assemble.py fills the placeholders: the sources check date, the numbers
# of diagrams (continuous per locale), the register of measurements, and the
# core and the model data of the memory calculator.
# Usage: ./build.sh [output file]   (default: serving-advanced.html)
# Authors who work in parallel build into different files.
set -e
cd "$(dirname "$0")"
OUT=${1:-serving-advanced.html}
{
  cat parts/00-head.html
  for loc in ru en; do
    printf '\n<div class="locale" data-locale="%s">\n' "$loc"
    for f in $(ls parts/"$loc"/*.html | LC_ALL=C sort); do cat "$f"; printf '\n'; done
    printf '\n</div>'
  done
  printf '\n'
  cat parts/99-tail.html
} | python3 tools/assemble.py > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
echo "built: $OUT, $(wc -c < "$OUT" | tr -d ' ') bytes"

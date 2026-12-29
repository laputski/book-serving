#!/bin/sh
# Extract the listings from an assembled book and verify them with tools:
# Python listings are parsed, linted with ruff, type-checked with mypy and
# executed; YAML and shell listings are extracted here and verified by
# tools/check_configs.py and tools/check_flags.py, which never run them.
# Usage: ./check_examples.sh [page] [output directory]
#        (default: serving-advanced.html examples)
set -e
cd "$(dirname "$0")"
SRC=${1:-serving-advanced.html}
OUT=${2:-examples}
# Two runs over one directory would overwrite each other's files: take the lock first.
if [ -z "$CHECK_EXAMPLES_LOCKED" ]; then
  mkdir -p "$(dirname "$OUT")"
  CHECK_EXAMPLES_LOCKED=1 exec sh tools/with_lock.sh "$OUT.lock" ./check_examples.sh "$SRC" "$OUT"
fi
python3 extract_examples.py "$SRC" "$OUT"
ruff check --select E9,F,B,SIM,RUF,PIE,C4,PERF \
  --ignore RUF001,RUF002,RUF003,SIM105,PERF203,PIE790,RUF005,RUF023,B905 \
  --output-format concise "$OUT"
python3 -m mypy --config-file mypy.ini "$OUT"
python3 run_examples.py "$OUT"

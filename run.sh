#!/usr/bin/env bash
# SentinelDL - run the whole pipeline end to end.
#
#   bash run.sh
#
# Steps: generate the corpus -> train -> evaluate -> detect on the sample
#        document -> build the HTML demo report.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}

echo "== 0/5 checking dependencies =="
$PY -c "import numpy, pandas" || {
  echo "missing dependencies; run: pip install -r requirements.txt"
  exit 1
}

echo
echo "== 1/5 generating the corpus =="
$PY generate_data.py

echo
echo "== 2/5 training =="
$PY train.py

echo
echo "== 3/5 evaluating on the held-out test split =="
$PY evaluate.py

echo
echo "== 4/5 detecting on samples/sample_document.txt =="
$PY detect.py --file samples/sample_document.txt \
              --json reports/sample_report.json \
              --redacted reports/sample_redacted.txt

echo
echo "== 5/5 building the HTML demo =="
$PY demo.py

echo
echo "done. open reports/demo.html in a browser."

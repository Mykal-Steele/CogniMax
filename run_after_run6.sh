#!/usr/bin/env bash
# Run this after Run 6 finishes.
# Verifies run6/summary.json exists, patches config for Run 7, runs Run 7, generates report.

set -euo pipefail
cd "$(dirname "$0")"
VENV="local_analysis/.venv-maia/bin/python"

if [[ ! -f cognimax_run/run6/summary.json ]]; then
    echo "ERROR: cognimax_run/run6/summary.json not found. Run 6 has not finished." >&2
    exit 1
fi

echo "=== Run 6 complete ==="
echo "Configuring Run 7..."
$VENV configure_run7.py

echo ""
echo "=== Starting Run 7 ==="
$VENV run_experiment.py 2>&1 | tee /tmp/run7.log

if [[ ! -f cognimax_run/run7/summary.json ]]; then
    echo "ERROR: cognimax_run/run7/summary.json not found after Run 7. Something went wrong." >&2
    exit 1
fi

echo ""
echo "=== Generating REPORT6.html ==="
$VENV gen_report6.py

echo ""
echo "Done. Open REPORT6.html in your browser."

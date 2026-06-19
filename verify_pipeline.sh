#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements_lock.txt
export PYTHONPATH="$(pwd)/src/python"
python tools/fetch_trace_corpus.py --demo
python tools/verify_audit.py
echo "=== EESM PIPELINE COMPLETE ==="

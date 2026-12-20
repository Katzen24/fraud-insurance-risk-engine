#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
export API_URL="${API_URL:-http://127.0.0.1:8000}"

PYTHON=python
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then PYTHON=.venv/Scripts/python.exe
fi

if [ ! -f data/risk_engine.db ] || [ ! -f models/metrics.json ]; then
  "$PYTHON" -m src.pipeline --source "${PIPELINE_SOURCE:-auto}"
fi

"$PYTHON" -m uvicorn api.main:app --port 8000 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

for _ in $(seq 1 30); do
  curl -fsS "$API_URL/health" >/dev/null 2>&1 && break
  sleep 1
done

"$PYTHON" -m streamlit run app/dashboard.py --server.port 8501

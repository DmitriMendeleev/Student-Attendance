#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="python3"
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
fi

if [ ! -f "config.yaml" ]; then
  cp config.example.yaml config.yaml
  echo "[*] Created config.yaml from config.example.yaml"
fi

echo "[*] Initializing database schema via migrations/runner.py..."
"$PYTHON_BIN" -m migrations.runner

echo "[*] Populating synthetic demo cohort and session..."
"$PYTHON_BIN" scripts/synthetic_data.py

echo "[✓] Demo setup complete! Launch the dashboard with: ./run_dashboard.sh"

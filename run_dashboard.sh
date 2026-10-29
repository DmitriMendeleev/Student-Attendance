#!/bin/bash
# run_dashboard.sh
# Face Attendance Review Dashboard Wrapper

# Navigate to the project directory
cd "$(dirname "$0")" || exit 1

echo "Starting Face Attendance Dashboard..."
# Run the flask dashboard
.venv/bin/python dashboard/app.py

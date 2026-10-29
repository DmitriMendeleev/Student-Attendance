#!/bin/bash
# run_batch.sh
# Automated Batch Face Attendance Processor Wrapper

# Navigate to the project directory
cd "$(dirname "$0")" || exit 1

# Check for input folder argument
if [ -z "$1" ]; then
    echo "Usage: ./run_batch.sh <path_to_session_folder>"
    echo "Example: ./run_batch.sh data/real_photos_session"
    exit 1
fi

echo "Starting Face Attendance Batch Processor..."
# Run the processor
.venv/bin/python process_batch.py "$1"

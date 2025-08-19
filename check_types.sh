#!/bin/bash

# Type checking script for the EEG Spark ETL project
# Run this script to check type annotations using mypy

set -e # Exit on any error

echo "🔍 Running mypy type checking..."
echo "   Project: EEG Spark ETL"
echo "   Config: mypy.ini"
echo ""

# Check if mypy is installed
if ! command -v mypy &>/dev/null; then
  echo "❌ mypy not found! Please install mypy:"
  echo "   pip install mypy"
  exit 1
fi

# Check if config file exists
if [ ! -f "mypy.ini" ]; then
  echo "❌ mypy.ini configuration file not found!"
  exit 1
fi

# Run mypy
if mypy main.py eeg_spark_etl/ --exclude 'eeg_spark_etl/tests/' --config-file mypy.ini; then
  echo ""
  echo "✅ Type checking passed! No issues found."
else
  echo ""
  echo "❌ Type checking failed!"
  exit 1
fi

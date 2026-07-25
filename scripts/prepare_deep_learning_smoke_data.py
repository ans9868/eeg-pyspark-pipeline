#!/usr/bin/env python3
"""CLI wrapper for the pipeline-owned deep-learning smoke data exporter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_spark_etl.utils.deep_learning_smoke_export import main


if __name__ == "__main__":
    main()

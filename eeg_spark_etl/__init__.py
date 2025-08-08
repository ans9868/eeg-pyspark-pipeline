"""
EEG Spark ETL Package

A distributed EEG data processing pipeline built with PySpark.
Transforms raw EEG data into ML-ready features.
"""

__version__ = "0.1.0"
__author__ = "EEG Spark ETL Team"

# Import main components for easy access
from .core.session_builder import get_spark_session
from .core.config_loader import ConfigManager, load_config
from .processing.process_subjects import process_subjects

# Package-level exports
__all__ = [
    "get_spark_session",
    "ConfigManager",
    "load_config", 
    "process_subjects",
] 